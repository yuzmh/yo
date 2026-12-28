/* pack.cc - Copies for products.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A product reads its operands many times.  So it pays to copy one that is
   not contiguous for vectors, or that is smaller than a byte.  */

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Return whether OP counts bits in long sums.  These are as fast along the
   operands, which then need no copy.  */
bool
is_long_count (linalg::GenericOp op)
{
    constexpr int64_t long_sum = 8;

    if (op.getBlock ()->getOps<math::CtPopOp> ().empty ())
        return false;

    SmallVector<unsigned> reduced = get_dims (op).reduced;
    SmallVector<int64_t> sizes = get_loop_sizes (op);

    return llvm::any_of (reduced,
                         [&] (unsigned dim) { return sizes[dim] > long_sum; });
}

/* Return the only kind of conversion that uses V, or null.  It has to make
   whole bytes at least.  */
Operation *
get_only_extension (Value v)
{
    if (v.use_empty ())
        return nullptr;

    Operation *first = *v.user_begin ();

    return isa<arith::ExtSIOp, arith::ExtUIOp> (first)
                   && llvm::all_of (
                       v.getUsers (),
                       [&] (Operation *user)
                       {
                           return user->getName () == first->getName ()
                                  && user->getResult (0)
                                             .getType ()
                                             .getIntOrFloatBitWidth ()
                                         >= 8;
                       })
               ? first
               : nullptr;
}

/* Let OP read a copy of its operand X, if that is faster.  The dimension
   WIDE is that of the vectors.  */
LogicalResult
prepare (linalg::GenericOp op, OpOperand *x, unsigned wide, PatternRewriter &b)
{
    /* Each element has to be read so many times.  */
    constexpr int64_t least = 8;

    AffineMap map = op.getMatchingIndexingMap (x);
    auto ty = cast<RankedTensorType> (x->get ().getType ());

    if (!map.isProjectedPermutation () || !map.getNumResults ()
        || get_num_iterations (op) / get_likely_elements (ty) < least)
        return failure ();

    bool turned = map.isFunctionOfDim (wide)
                  && map.getDimPosition (map.getNumResults () - 1) != wide;

    BlockArgument arg = op.getMatchingBlockArgument (x);
    Operation *extend = get_only_extension (arg);
    bool packed = ty.getElementTypeBitWidth () < 8 && extend;

    if (!turned && !packed)
        return failure ();

    if (ty.getElementTypeBitWidth () < 8 && !packed)
        return failure ();

    /* The dimensions of the new tensor, as numbers of the old ones.  */
    SmallVector<unsigned> order;

    for (unsigned i = 0; i < map.getNumResults (); i++)
    {
        if (!turned || map.getDimPosition (i) != wide)
            order.push_back (i);
    }

    if (turned)
        order.push_back (*map.getResultPosition (b.getAffineDimExpr (wide)));

    Type element = packed ? b.getI8Type () : ty.getElementType ();
    SmallVector<OpFoldResult> old = find_lengths (x->get ()), shape;

    if (old.empty ())
        return failure ();

    SmallVector<AffineExpr> from (order.size ()), exprs;

    for (auto [i, dim] : llvm::enumerate (order))
    {
        shape.push_back (old[dim]);
        from[dim] = b.getAffineDimExpr (unsigned (i));
        exprs.push_back (map.getResult (dim));
    }

    Location loc = op.getLoc ();
    Value copy = copy_elements (
        b, loc, x->get (),
        AffineMap::get (unsigned (order.size ()), 0, from, b.getContext ()),
        tensor::EmptyOp::create (b, loc, shape, element),
        [&] (OpBuilder &b, Value v) -> Value
        {
            if (!packed)
                return v;

            if (isa<arith::ExtSIOp> (extend))
                return arith::ExtSIOp::create (b, loc, element, v);

            return arith::ExtUIOp::create (b, loc, element, v);
        });

    unsigned number = x->getOperandNumber ();
    SmallVector<AffineMap> all = op.getIndexingMapsArray ();

    all[number] = AffineMap::get (map.getNumDims (), 0, exprs, b.getContext ());
    b.modifyOpInPlace (op,
                       [&]
                       {
                           x->set (copy);
                           arg.setType (element);
                           op.setIndexingMapsAttr (
                               b.getAffineMapArrayAttr (all));
                       });

    /* A number that has its size already needs no conversion.  */
    for (Operation *user : llvm::to_vector (arg.getUsers ()))
    {
        if (packed && user->getResult (0).getType () == element)
            b.replaceOp (user, arg);
    }

    return success ();
}

/* A product reads its operands many times.  So those that are packed get
   whole bytes first, and those that are not contiguous for vectors are
   turned.  */
LogicalResult
prepare_operand (linalg::GenericOp op, PatternRewriter &b)
{
    if (!op.getNumReductionLoops () || op.getNumDpsInits () != 1
        || !op.hasPureTensorSemantics () || !has_plain_body (op)
        || is_long_count (op))
        return failure ();

    AffineMap out = get_output_map (op);

    if (!out.getNumResults () || !out.isProjectedPermutation ())
        return failure ();

    unsigned wide = out.getDimPosition (out.getNumResults () - 1);

    if (get_loop_sizes (op)[wide] < 8)
        return failure ();

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        if (succeeded (prepare (op, x, wide, b)))
            return success ();
    }

    return failure ();
}

/* Large products read one operand again for each block of rows.  This one
   is copied once, to panels as wide as the registers: its first dimensions
   count them, and the last one is that of the vectors.  All threads share
   the copy.  */
struct make_panels : OpRewritePattern<linalg::GenericOp>
{
    const yo_target_t &target;

    make_panels (MLIRContext *c, const yo_target_t &target)
        : OpRewritePattern (c, /*benefit=*/3), target (target)
    {
    }

    LogicalResult matchAndRewrite (linalg::GenericOp op,
                                   PatternRewriter &b) const final;
};

LogicalResult
make_panels::matchAndRewrite (linalg::GenericOp op, PatternRewriter &b) const
{
    if (op.getNumReductionLoops () != 1 || op.getNumParallelLoops () < 2
        || op.getNumDpsInits () != 1 || op.getNumDpsInputs () != 2
        || !op.hasPureTensorSemantics () || !has_plain_body (op)
        || is_long_count (op) || !has_known_loops (op))
        return failure ();

    AffineMap out = get_output_map (op);

    if (!out.isProjectedPermutation ()
        || out.getNumResults () != op.getNumParallelLoops ())
        return failure ();

    /* The results have the rows first, and the vectors last.  */
    SmallVector<unsigned> reduced = get_dims (op).reduced;
    unsigned rank = out.getNumResults (), deep = reduced[0];
    unsigned tall = out.getDimPosition (0),
             wide = out.getDimPosition (rank - 1);

    SmallVector<int64_t> sizes = op.getStaticLoopRanges ();
    int64_t width = 2 * target.vectorbits
                    / getElementTypeOrSelf (op.getDpsInits ()[0])
                          .getIntOrFloatBitWidth ();

    if (!width || sizes[wide] % width || sizes[wide] < 2 * width)
        return failure ();

    /* One operand has the rows, and the other one all the rest.  */
    OpOperand *shared = nullptr;

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);
        bool has_rows = map.isFunctionOfDim (tall);

        if (!map.isProjectedPermutation () || !map.isFunctionOfDim (deep)
            || map.getNumResults () != (has_rows ? 2 : rank))
            return failure ();

        if (has_rows)
            continue;

        if (shared)
            return failure ();

        shared = x;
    }

    if (!shared)
        return failure ();

    auto ty = cast<RankedTensorType> (shared->get ().getType ());
    int64_t bits = ty.getElementTypeBitWidth ();

    if (bits < 8)
        return failure ();

    /* Rows and sums have to be long enough to pay for the copy.  This takes
       less if the operand does not fit into the second cache.  */
    int64_t bytes = ty.getNumElements () * bits / 8, l2 = int64_t (target.l2);
    int64_t least = bytes > l2 ? 96 : 192;

    if (bytes < l2 / 2 || sizes[tall] < least || sizes[deep] < least)
        return failure ();

    /* The new loops: rows, what counts panels, vectors, and the sum.  The
       last of the panels and the vectors were one dimension.  */
    Location loc = op.getLoc ();
    MLIRContext *c = b.getContext ();
    unsigned num_loops = rank + 2;
    AffineExpr panel = b.getAffineDimExpr (rank - 1);
    AffineExpr lane = b.getAffineDimExpr (rank),
               sum = b.getAffineDimExpr (rank + 1);

    SmallVector<AffineExpr> dims (rank + 1);

    for (unsigned i = 0; i + 1 < rank; ++i)
        dims[out.getDimPosition (i)] = b.getAffineDimExpr (i);

    dims[wide] = panel * width + lane;
    dims[deep] = sum;

    /* The copy has the same loops without the rows, and the sum before the
       vectors.  */
    SmallVector<int64_t> shape;
    SmallVector<AffineExpr> to;

    for (unsigned i = 1; i + 1 < rank; ++i)
    {
        shape.push_back (sizes[out.getDimPosition (i)]);
        to.push_back (b.getAffineDimExpr (i));
    }

    shape.append ({ sizes[wide] / width, sizes[deep], width });

    to.append ({ panel, sum, lane });

    auto get_place = [&] (AffineExpr loop)
    {
        return b.getAffineDimExpr (
            unsigned (llvm::find (to, loop) - to.begin ()));
    };

    AffineMap old = op.getMatchingIndexingMap (shared);
    SmallVector<int64_t> cut;
    SmallVector<ReassociationIndices> groups;
    SmallVector<AffineExpr> from;

    for (unsigned i = 0; i < rank; ++i)
    {
        unsigned dim = old.getDimPosition (i);

        groups.push_back ({ int64_t (cut.size ()) });

        if (dim == wide)
        {
            groups.back ().push_back (int64_t (cut.size ()) + 1);
            cut.append ({ sizes[wide] / width, width });

            from.append ({ get_place (panel), get_place (lane) });

            continue;
        }

        cut.push_back (sizes[dim]);
        from.push_back (get_place (dims[dim]));
    }

    Type element = ty.getElementType ();
    Value parts = tensor::ExpandShapeOp::create (
        b, loc, RankedTensorType::get (cut, element), shared->get (), groups);

    Value empty = tensor::EmptyOp::create (b, loc, shape, element);
    Value panels = copy_elements (b, loc, parts,
                                  AffineMap::get (rank + 1, 0, from, c), empty);

    SmallVector<Value> inputs (op.getDpsInputs ());
    SmallVector<AffineMap> maps;

    for (AffineMap map : op.getIndexingMapsArray ())
        maps.push_back (map.replaceDimsAndSymbols (dims, {}, num_loops, 0));

    inputs[shared->getOperandNumber ()] = panels;
    maps[shared->getOperandNumber ()] = AffineMap::get (num_loops, 0, to, c);
    SmallVector<utils::IteratorType> loops (num_loops,
                                            utils::IteratorType::parallel);

    loops.back () = utils::IteratorType::reduction;
    auto fresh = linalg::GenericOp::create (
        b, loc, op->getResultTypes (), inputs, op.getDpsInits (), maps, loops);

    b.inlineRegionBefore (op.getRegion (), fresh.getRegion (),
                          fresh.getRegion ().begin ());

    b.replaceOp (op, fresh);

    return success ();
}

}

LogicalResult
pack_operands (func::FuncOp func, const yo_target_t &target)
{
    RewritePatternSet set (func.getContext ());
    set.add (prepare_operand);

    if (!target.isgpu)
        set.add<make_panels> (func.getContext (), target);

    return applyPatternsGreedily (func, std::move (set));
}

}
