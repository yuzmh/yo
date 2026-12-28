/* open.cc - Products with dynamic lengths.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The blocks of results are those of TileProducts.cpp, but nobody knows how
   many of them are whole.  So there is one block of a fixed size for all: at
   the ends of the rows and columns, it computes more than is needed, in
   memory of its own.  Whether the operands are copied is decided while the
   step runs.  */

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "pass/num.h"
#include "pass/tiler.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/* Copy V, which has the lengths SIZES, to the start of new memory of the
   type ROOM, and return this.  */
static Value
copy_to (OpBuilder &b, Location loc, Value v, ArrayRef<OpFoldResult> sizes,
         RankedTensorType room)
{
    SmallVector<OpFoldResult> zeros (sizes.size (), b.getIndexAttr (0));
    Value all = bufferization::AllocTensorOp::create (b, loc, room,
                                                      ValueRange (), Value ());

    Value to = get_part (b, loc, all, zeros, sizes);
    Value copy = linalg::CopyOp::create (b, loc, v, to).getResult (0);

    return set_part (b, loc, copy, all, zeros, sizes);
}

/* Return whether nobody knows if the blocks of K are whole, or if the last
   ones are not and the operands are large enough for copies.  Each operand
   must have either the rows, the columns, or none of both.  */
bool
tiler::is_open (const micro_kernel &k)
{
    if (k.tall < 0 || core != root || !k.panels.empty ()
        || !isa<linalg::GenericOp> (core.getOperation ())
        || !get_output_map (core).isProjectedPermutation ())
        return false;

    int64_t bytes = 1;
    bool is_large = false;

    for (OpOperand *x : core.getDpsInputOperands ())
    {
        AffineMap map = core.getMatchingIndexingMap (x);

        if (!map.isProjectedPermutation ()
            || x->get () == core.getDpsInits ()[0]
            || (has_dim (map, k.tall) && has_dim (map, k.wide)))
            return false;

        int64_t size = get_bit_width (x->get ()) / 8;

        bytes = std::max (bytes, size);
        is_large
            |= has_dim (map, k.wide) && has_dim (map, k.deep)
               && get_likely_elements (cast<ShapedType> (x->get ().getType ()))
                          * size
                      >= int64_t (target.l1) * 2;
    }

    if (std::max (k.most, k.width) * k.depth * bytes > max_stack_bytes)
        return false;

    if (is_dynamic (core, k.tall) || is_dynamic (core, k.wide)
        || is_dynamic (core, k.deep))
        return true;

    return is_large && loop_nest (core).sizes[size_t (k.wide)] % k.width;
}

/* Return the operand X of the core with whole blocks of rows and columns.
   It is a copy if a block is not whole, or if X is too large for the first
   cache, where its rows are far from each other.  */
Value
tiler::pack_open (OpOperand *x, const micro_kernel &k)
{
    AffineMap map = core.getMatchingIndexingMap (x);
    const bool is_wide = has_dim (map, k.wide);
    Value v = x->get ();

    if (!is_wide && !has_dim (map, k.tall))
        return v;

    Location loc = core.getLoc ();
    const unsigned dim = unsigned (is_wide ? k.wide : k.tall);
    const unsigned at = *map.getResultPosition (b.getAffineDimExpr (dim));
    const int64_t block = is_wide ? k.width : k.height;

    b.setInsertionPointAfterValue (v);
    SmallVector<OpFoldResult> sizes = find_lengths (v), whole = sizes;
    Type element = getElementTypeOrSelf (v.getType ());
    RankedTensorType room = find_room (sizes, element);

    SmallVector<int64_t> shape (room.getShape ());
    shape[at] = int64_t (llvm::alignTo (shape[at], block));
    room = RankedTensorType::get (shape, element);

    AffineExpr n = b.getAffineDimExpr (0);

    whole[at] = is_wide ? OpFoldResult (b.getIndexAttr (block))
                        : affine::makeComposedFoldedAffineApply (
                              b, loc, n.ceilDiv (block) * block, sizes[at]);

    Num is_whole = Num (b, loc, sizes[at]) == Num (b, loc, whole[at]);

    /* Only a sum reads the same elements again.  */
    Value is_large = arith::ConstantIntOp::create (b, loc, 0, 1);

    if (has_dim (map, k.deep))
    {
        Value all = v;

        if (auto part = v.getDefiningOp<tensor::ExtractSliceOp> ())
            all = part.getSource ();

        Num count = 1;

        for (OpFoldResult size : find_lengths (all))
            count = count * Num (b, loc, size);

        is_large = count >= int64_t (target.l1) * 2 * 8 / get_bit_width (v);
    }

    /* Copy the lengths Size of From to new memory, and give out whole
       blocks.  This is no operation on tensors, for which MLIR would have to
       prove that nothing writes to the operand, and would forget that rows
       have no gaps.  */
    auto blocks = cast<RankedTensorType> (
        tensor::ExtractSliceOp::inferResultType (room, whole));

    SmallVector<int64_t> strides (sizes.size (), ShapedType::kDynamic);
    strides.back () = 1;
    auto ty
        = MemRefType::get (blocks.getShape (), element,
                           StridedLayoutAttr::get (
                               b.getContext (), ShapedType::kDynamic, strides));

    SmallVector<OpFoldResult> zeros (sizes.size (), b.getIndexAttr (0));
    SmallVector<OpFoldResult> ones (sizes.size (), b.getIndexAttr (1));
    auto copy = [&] (OpBuilder &b, Value from, ArrayRef<OpFoldResult> size)
    {
        Value all = memref::AllocOp::create (
            b, loc, MemRefType::get (room.getShape (), element));

        Value to = memref::SubViewOp::create (b, loc, all, zeros, size, ones);

        bufferization::MaterializeInDestinationOp::create (b, loc, from, to)
            .setWritable (true);

        Value part
            = memref::SubViewOp::create (b, loc, all, zeros, whole, ones);

        scf::YieldOp::create (
            b, loc, memref::CastOp::create (b, loc, ty, part).getResult ());
    };

    auto branch
        = scf::IfOp::create (b, loc, ty, is_whole, /*withElseRegion=*/true);

    /* The lengths of whole blocks are known.  */
    OpBuilder then = branch.getThenBodyBuilder ();
    Value known = v;

    if (v.getType () != blocks)
        known = tensor::CastOp::create (then, loc, blocks, v);

    auto inner = scf::IfOp::create (then, loc, ty, is_large, true);

    scf::YieldOp::create (then, loc, inner.getResults ());
    OpBuilder large = inner.getThenBodyBuilder ();

    copy (large, known, whole);
    OpBuilder small = inner.getElseBodyBuilder ();

    scf::YieldOp::create (small, loc,
                          bufferization::ToBufferOp::create (small, loc, ty,
                                                             known,
                                                             /*read_only=*/true)
                              .getResult ());

    OpBuilder other = branch.getElseBodyBuilder ();

    copy (other, v, sizes);

    return bufferization::ToTensorOp::create (b, loc, blocks,
                                              branch.getResult (0),
                                              /*restrict=*/true);
}

/* Cut the core into blocks of rows, and let all of them have the same
   size.  */
void
tiler::cut_open (const micro_kernel &k)
{
    Location loc = core.getLoc ();
    SmallVector<OpFoldResult> lengths = find_loop_lengths (core);
    SmallVector<Value> inputs;

    for (OpOperand *x : core.getDpsInputOperands ())
        inputs.push_back (pack_open (x, k));

    b.setInsertionPoint (core);
    AffineMap out = get_output_map (core);
    Value old = core.getDpsInits ()[0];
    SmallVector<OpFoldResult> sizes = find_lengths (old), whole = sizes;

    SmallVector<OpFoldResult> zeros (sizes.size (), b.getIndexAttr (0));
    const unsigned row
        = *out.getResultPosition (b.getAffineDimExpr (unsigned (k.tall)));

    const unsigned column
        = *out.getResultPosition (b.getAffineDimExpr (unsigned (k.wide)));

    whole[row] = b.getIndexAttr (k.height);
    whole[column] = b.getIndexAttr (k.width);

    Num rows (b, loc, lengths[size_t (k.tall)]);
    Num is_wide = Num (b, loc, lengths[size_t (k.wide)]) == k.width;
    auto loop = scf::ForOp::create (b, loc, get_index (b, loc, 0), rows,
                                    get_index (b, loc, k.height), old);

    b.setInsertionPointToStart (loop.getBody ());
    Value i = loop.getInductionVar (), all = loop.getRegionIterArg (0);

    AffineExpr n, at;

    bindDims (b.getContext (), at);
    bindSymbols (b.getContext (), n);
    sizes[row] = affine::makeComposedFoldedAffineMin (
        b, loc,
        AffineMap::get (1, 1, { b.getAffineConstantExpr (k.height), n - at },
                        b.getContext ()),
        { i, Value (rows) });

    Num is_whole = (Num (b, loc, sizes[row]) == k.height) & is_wide;
    SmallVector<OpFoldResult> offsets = zeros;

    offsets[row] = i;

    /* Compute a whole block of results on top of Start.  */
    auto compute = [&] (OpBuilder &b, Value start)
    {
        SmallVector<Value> parts;

        for (auto [x, v] : llvm::zip (core.getDpsInputOperands (), inputs))
        {
            AffineMap map = core.getMatchingIndexingMap (x);
            auto place = map.getResultPosition (
                b.getAffineDimExpr (unsigned (k.tall)));

            if (!place)
            {
                parts.push_back (v);
                continue;
            }

            SmallVector<OpFoldResult> from (map.getNumResults (),
                                            b.getIndexAttr (0));

            SmallVector<OpFoldResult> size = find_lengths (x->get ());

            from[*place] = i;
            size[*place] = b.getIndexAttr (k.height);
            parts.push_back (get_part (b, loc, v, from, size));
        }

        parts.push_back (start);

        return clone (b, core, start.getType (), parts)->getResult (0);
    };

    auto branch = scf::IfOp::create (b, loc, all.getType (), is_whole, true);

    scf::YieldOp::create (b, loc, branch.getResults ());
    OpBuilder then = branch.getThenBodyBuilder ();
    Value block = compute (then, get_part (then, loc, all, offsets, whole));

    scf::YieldOp::create (then, loc,
                          set_part (then, loc, block, all, offsets, whole));

    OpBuilder other = branch.getElseBodyBuilder ();
    Value place = get_part (other, loc, all, offsets, sizes);
    SmallVector<int64_t> shape;

    for (OpFoldResult size : whole)
        shape.push_back (*getConstantIntValue (size));

    auto room
        = RankedTensorType::get (shape, getElementTypeOrSelf (old.getType ()));

    block = compute (other, copy_to (other, loc, place, sizes, room));
    Value used = get_part (other, loc, block, zeros, sizes);

    used = linalg::CopyOp::create (other, loc, used, place).getResult (0);
    scf::YieldOp::create (other, loc,
                          set_part (other, loc, used, all, offsets, sizes));

    b.replaceOp (core, loop.getResults ());
}

LogicalResult
tiler::run_open_kernel (const micro_kernel &k)
{
    loop_nest loops (root);
    const size_t rank = loops.sizes.size ();
    const size_t tall = size_t (k.tall), wide = size_t (k.wide),
                 deep = size_t (k.deep);

    const int64_t depth
        = is_dynamic (root, k.deep) || k.depth < loops.sizes[deep] ? k.depth
                                                                   : 0;

    /* Each unit makes copies of its own.  So a core only gets a few of them,
       which are as large as the caches allow.  */
    constexpr int64_t units_per_core = 3;

    SmallVector<int64_t> cut (rank, 0), order;

    for (unsigned dim : loops.parallel)
    {
        if (dim == tall || dim == wide)
            continue;

        cut[dim] = loops.sizes[dim] > 1;
        order.push_back (dim);
    }

    order.append ({ k.tall, k.wide });

    for (unsigned dim : loops.reduced)
        order.push_back (dim);

    /* The launch joins small units.  */
    cut[tall] = is_dynamic (root, k.tall) ? 2 * k.height : k.many;
    choose_spread (cut);
    func->setAttr (mark::most_units,
                   b.getI64IntegerAttr (units_per_core * target.cores));

    b.setInsertionPointToStart (&func.getBody ().front ());
    Location loc = func.getLoc ();

    SmallVector<OpFoldResult> sizes
        = getAsIndexOpFoldResult (b.getContext (), cut);

    if (together && spread == k.tall)
    {
        AffineExpr unit = b.getAffineDimExpr (0) * grain;

        sizes[tall] = affine::makeComposedFoldedAffineMin (
            b, loc,
            AffineMap::get (1, 0, { unit, b.getAffineConstantExpr (k.most) },
                            b.getContext ()),
            { together });
    }

    if (failed (tile (root, sizes, order, true)))
        return failure ();

    resolve_lengths (func);
    cut_spread ();
    spread = -1;

    if (failed (clean_tiles (func)))
        return failure ();

    llvm::fill (cut, 0);
    cut[deep] = depth;
    cut[wide] = k.width;
    order = { k.deep, k.wide };

    for (int64_t dim = 0; dim < int64_t (rank); ++dim)
    {
        if (dim != k.deep && dim != k.wide)
            order.push_back (dim);
    }

    if (failed (tile_all (is_core, cut, order, false)))
        return failure ();

    resolve_lengths (func);
    func.walk ([] (LoopLikeOpInterface loop) { moveLoopInvariantCode (loop); });

    func.walk (
        [&] (LinalgOp op)
        {
            if (op->hasAttr (is_core))
                core = op;
        });

    cut_open (k);

    if (failed (clean_tiles (func)))
        return failure ();

    SmallVector<int64_t> one (rank, 0);
    order.clear ();

    for (unsigned dim : loops.reduced)
    {
        one[dim] = 1;
        order.push_back (dim);
    }

    for (unsigned dim : loops.parallel)
        order.push_back (dim);

    if (failed (tile_all (is_core, one, order, false)))
        return failure ();

    resolve_lengths (func);
    mark_small (func);

    return success ();
}
