/* pack.cc - Copies for products.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A product reads its operands many times.  So it pays to copy one that is
   not contiguous for vectors, or that is smaller than a byte.  */

#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

using namespace mlir;
using namespace yo;

/* Return whether OP counts bits in long sums.  These are as fast along the
   operands, which then need no copy.  */
static bool
is_long_count (linalg::GenericOp op)
{
    constexpr int64_t long_sum = 8;

    SmallVector<int64_t> sizes = get_loop_sizes (op);

    return !op.getBlock ()->getOps<math::CtPopOp> ().empty ()
           && llvm::any_of (get_dims (op).reduced, [&] (unsigned dim)
                            { return sizes[dim] > long_sum; });
}

/* Return the only kind of conversion that uses V, or null.  It has to make
   whole bytes at least.  */
static Operation *
get_only_extension (Value v)
{
    Operation *first = v.use_empty () ? nullptr : *v.user_begin ();

    if (!isa_and_nonnull<arith::ExtSIOp, arith::ExtUIOp> (first))
        return nullptr;

    for (Operation *user : v.getUsers ())
    {
        if (user->getName () != first->getName ()
            || get_bit_width (user->getResult (0)) < 8)
            return nullptr;
    }

    return first;
}

/* Let OP read a copy of its operand X, if that is faster.  The dimension
   WIDE is that of the vectors.  Elements that are smaller get whole bytes,
   and those that are not contiguous for vectors are turned.  */
static bool
prepare (IRRewriter &b, linalg::GenericOp op, OpOperand *x, unsigned wide)
{
    /* Each element has to be read so many times.  */
    constexpr int64_t least = 8;

    AffineMap map = op.getMatchingIndexingMap (x);
    auto ty = cast<RankedTensorType> (x->get ().getType ());
    unsigned rank = map.getNumResults ();

    if (!map.isProjectedPermutation () || !rank
        || get_num_iterations (op) / get_likely_elements (ty) < least)
        return false;

    BlockArgument arg = op.getMatchingBlockArgument (x);
    Operation *extend = get_only_extension (arg);
    Type element = ty.getElementType ();

    bool turned
        = map.isFunctionOfDim (wide) && map.getDimPosition (rank - 1) != wide;

    bool packed = get_bit_width (arg) < 8;

    if (packed ? !extend : !turned)
        return false;

    SmallVector<OpFoldResult> old = find_lengths (x->get ()), shape;

    if (old.empty ())
        return false;

    if (packed)
        element = b.getI8Type ();

    /* The dimensions of the new tensor, as numbers of the old ones.  */
    auto order = llvm::to_vector (llvm::seq (rank));

    if (turned)
    {
        unsigned at = *map.getResultPosition (b.getAffineDimExpr (wide));

        llvm::erase (order, at);
        order.push_back (at);
    }

    SmallVector<AffineExpr> from (rank), to;

    for (auto [i, dim] : llvm::enumerate (order))
    {
        shape.push_back (old[dim]);
        from[dim] = b.getAffineDimExpr (i);
        to.push_back (map.getResult (dim));
    }

    Location loc = op.getLoc ();

    b.setInsertionPoint (op);
    Value copy = copy_elements (
        b, loc, x->get (), AffineMap::get (rank, 0, from, b.getContext ()),
        tensor::EmptyOp::create (b, loc, shape, element),
        [&] (OpBuilder &b, Value v)
        {
            return packed ? convertScalarToDtype (b, loc, v, element,
                                                  isa<arith::ExtUIOp> (extend))
                          : v;
        });

    SmallVector<AffineMap> maps = op.getIndexingMapsArray ();

    maps[x->getOperandNumber ()]
        = AffineMap::get (map.getNumDims (), 0, to, b.getContext ());

    x->set (copy);
    arg.setType (element);
    op.setIndexingMapsAttr (b.getAffineMapArrayAttr (maps));

    /* A number that has its size already needs no conversion.  */
    for (Operation *user : llvm::to_vector (arg.getUsers ()))
    {
        if (packed && user->getResult (0).getType () == element)
            b.replaceOp (user, arg);
    }

    return true;
}

/* Prepare all operands of the product OP.  On a GPU, which starts each copy as
   a step of its own, only large products are worth this.  */
static void
prepare_all (IRRewriter &b, linalg::GenericOp op, bool is_gpu)
{
    constexpr int64_t least_terms = 1 << 22;

    AffineMap out = get_output_map (op);

    if (is_gpu && has_known_loops (op) && get_num_iterations (op) < least_terms)
        return;

    if (!out.getNumResults () || !out.isProjectedPermutation ())
        return;

    unsigned wide = out.getDimPosition (out.getNumResults () - 1);

    if (get_loop_sizes (op)[wide] < 8)
        return;

    for (OpOperand *x : op.getDpsInputOperands ())
        prepare (b, op, x, wide);
}

/* Large products read one operand again for each block of rows.  Copy this
   one once, to panels as wide as the registers: its first dimensions count
   them, and the last one is that of the vectors.  All threads share the
   copy.  Return whether this replaces OP.  */
static bool
make_panels (IRRewriter &b, linalg::GenericOp op, const yo_target_t &target)
{
    AffineMap out = get_output_map (op);
    unsigned rank = out.getNumResults ();

    if (rank < 2 || op.getNumReductionLoops () != 1
        || op.getNumParallelLoops () != rank || op.getNumDpsInputs () != 2
        || !out.isProjectedPermutation () || !has_known_loops (op))
        return false;

    /* The results have the rows first, and the vectors last.  */
    unsigned tall = out.getDimPosition (0);
    unsigned wide = out.getDimPosition (rank - 1);
    unsigned deep = get_dims (op).reduced[0];

    SmallVector<int64_t> sizes = op.getStaticLoopRanges ();

    int64_t width
        = 2 * target.vectorbits / get_bit_width (op.getDpsInits ()[0]);

    if (!width || sizes[wide] % width || sizes[wide] < 2 * width)
        return false;

    /* One operand has the rows, and the other one all the rest.  */
    OpOperand *shared = nullptr;

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);
        bool has_rows = map.isFunctionOfDim (tall);

        if (!map.isProjectedPermutation () || !map.isFunctionOfDim (deep)
            || map.getNumResults () != (has_rows ? 2 : rank))
            return false;

        if (!has_rows)
            shared = x;
    }

    if (!shared)
        return false;

    /* Rows and sums have to be long enough to pay for the copy.  This takes
       less if the operand does not fit into the second cache.  */
    auto ty = cast<RankedTensorType> (shared->get ().getType ());
    int64_t bits = ty.getElementTypeBitWidth (), l2 = target.l2;
    int64_t bytes = ty.getNumElements () * bits / 8;
    int64_t least = bytes > l2 ? 96 : 192;

    if (bits < 8 || bytes < l2 / 2 || sizes[tall] < least
        || sizes[deep] < least)
        return false;

    /* The new loops are the rows, what counts panels, the vectors, and the
       sum.  The last of the panels and the vectors were one dimension.  The
       copy has them without the rows, and the sum before the vectors.  */
    SmallVector<AffineExpr> dims (rank + 1), from (rank + 1), to;
    SmallVector<int64_t> shape;

    for (unsigned i = 1; i + 1 < rank; i++)
    {
        unsigned dim = out.getDimPosition (i);

        dims[dim] = b.getAffineDimExpr (i);
        from[dim] = b.getAffineDimExpr (i - 1);
        to.push_back (dims[dim]);
        shape.push_back (sizes[dim]);
    }

    AffineExpr panel = b.getAffineDimExpr (rank - 1);
    AffineExpr lane = b.getAffineDimExpr (rank);
    AffineExpr sum = b.getAffineDimExpr (rank + 1);

    dims[tall] = from[tall] = b.getAffineDimExpr (0);
    dims[wide] = panel * width + lane;
    dims[deep] = sum;
    from[wide] = b.getAffineDimExpr (rank - 2) * width + lane;
    from[deep] = b.getAffineDimExpr (rank - 1);
    to.append ({ panel, sum, lane });

    shape.append ({ sizes[wide] / width, sizes[deep], width });

    Location loc = op.getLoc ();

    b.setInsertionPoint (op);
    Value panels = copy_elements (
        b, loc, shared->get (),
        op.getMatchingIndexingMap (shared).replaceDimsAndSymbols (from, {},
                                                                  rank + 1, 0),
        tensor::EmptyOp::create (b, loc, shape, ty.getElementType ()));

    SmallVector<Value> inputs (op.getDpsInputs ());
    SmallVector<AffineMap> maps;

    for (AffineMap map : op.getIndexingMapsArray ())
        maps.push_back (map.replaceDimsAndSymbols (dims, {}, rank + 2, 0));

    inputs[shared->getOperandNumber ()] = panels;
    maps[shared->getOperandNumber ()]
        = AffineMap::get (rank + 2, 0, to, b.getContext ());

    SmallVector<utils::IteratorType> loops (rank + 2,
                                            utils::IteratorType::parallel);

    loops.back () = utils::IteratorType::reduction;
    auto fresh = linalg::GenericOp::create (
        b, loc, op->getResultTypes (), inputs, op.getDpsInits (), maps, loops);

    fresh.getRegion ().takeBody (op.getRegion ());
    b.replaceOp (op, fresh);

    return true;
}

LogicalResult
yo::pack_operands (func::FuncOp func, const yo_target_t &target)
{
    IRRewriter b (func.getContext ());
    auto all = collect<linalg::GenericOp> (
        func,
        [] (linalg::GenericOp op)
        {
            return op.getNumReductionLoops () && op.getNumDpsInits () == 1
                   && op.hasPureTensorSemantics () && has_plain_body (op)
                   && !is_long_count (op);
        });

    for (linalg::GenericOp op : all)
    {
        if (target.isgpu || !make_panels (b, op, target))
            prepare_all (b, op, target.isgpu);
    }

    return success ();
}
