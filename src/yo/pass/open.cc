/* open.cc - Products with dynamic lengths.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The blocks of results are those of products.cc, but nobody knows how many
   of them are whole.  So there is one block of a fixed size for all: at the
   ends of the rows and columns, it computes more than is needed, in memory
   of its own.  Whether the operands are copied is decided while the step
   runs.  */

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "pass/num.h"
#include "pass/tiler.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

typedef SmallVector<OpFoldResult> lengths_t;

/* Return whether nobody knows if the blocks of K are whole, or if the last
   ones are not and the operands are large enough for copies.  Each operand
   must have either the rows, the columns, or none of both.  */
bool
yo::is_open (tiler_t &t, const kernel_t &k)
{
    LinalgOp op = t.core;

    if (k.tall < 0 || op != t.root || !k.panels.empty ()
        || !get_output_map (op).isProjectedPermutation ())
        return false;

    int64_t bytes = 1;
    bool is_large = false;

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);

        if (!map.isProjectedPermutation () || x->get () == op.getDpsInits ()[0]
            || (has_dim (map, k.tall) && has_dim (map, k.wide)))
            return false;

        int64_t size = get_bit_width (x->get ()) / 8;
        auto ty = cast<ShapedType> (x->get ().getType ());

        bytes = std::max (bytes, size);
        is_large
            |= has_dim (map, k.wide) && has_dim (map, k.deep)
               && get_likely_elements (ty) * size >= int64_t (t.target.l1) * 2;
    }

    if (std::max (k.most, k.width) * k.depth * bytes > max_stack_bytes)
        return false;

    return is_dynamic (op, k.tall) || is_dynamic (op, k.wide)
           || is_dynamic (op, k.deep)
           || (is_large && get_loop_sizes (op)[k.wide] % k.width);
}

/* Return the operand X of the core with whole blocks of rows and columns.
   It is a copy if a block is not whole, or if X is too large for the first
   cache, where its rows are far from each other.  */
static Value
pack_open (tiler_t &t, OpOperand *x, const kernel_t &k)
{
    IRRewriter &b = t.b;
    AffineMap map = t.core.getMatchingIndexingMap (x);
    const bool is_wide = has_dim (map, k.wide);
    Value v = x->get ();

    if (!is_wide && !has_dim (map, k.tall))
        return v;

    Location loc = t.core.getLoc ();
    const unsigned at = *map.getResultPosition (
        b.getAffineDimExpr (is_wide ? k.wide : k.tall));

    const int64_t block = is_wide ? k.width : k.height;

    b.setInsertionPointAfterValue (v);
    AffineExpr n = b.getAffineDimExpr (0);
    lengths_t sizes = find_lengths (v), whole = sizes;

    whole[at] = b.getIndexAttr (block);

    if (!is_wide)
        whole[at] = affine::makeComposedFoldedAffineApply (
            b, loc, n.ceilDiv (block) * block, sizes[at]);

    num_t is_whole = num_t (b, loc, sizes[at]) == num_t (b, loc, whole[at]);

    /* Only a sum reads the same elements again.  */
    Value is_large = arith::ConstantIntOp::create (b, loc, 0, 1);

    if (has_dim (map, k.deep))
    {
        auto part = v.getDefiningOp<tensor::ExtractSliceOp> ();
        num_t count = 1;

        for (OpFoldResult size : find_lengths (part ? part.getSource () : v))
            count = count * num_t (b, loc, size);

        is_large = count >= int64_t (t.target.l1) * 2 * 8 / get_bit_width (v);
    }

    /* The memory of the copy, and its whole blocks.  */
    Type element = getElementTypeOrSelf (v.getType ());

    SmallVector<int64_t> room (find_room (sizes, element).getShape ());

    room[at] = llvm::alignTo (room[at], block);

    auto known
        = RankedTensorType::get (decomposeMixedValues (whole).first, element);

    SmallVector<int64_t> strides (sizes.size (), ShapedType::kDynamic);

    strides.back () = 1;
    auto ty
        = MemRefType::get (known.getShape (), element,
                           StridedLayoutAttr::get (
                               b.getContext (), ShapedType::kDynamic, strides));

    const lengths_t zeros (sizes.size (), b.getIndexAttr (0));
    const lengths_t ones (sizes.size (), b.getIndexAttr (1));

    /* Copy the lengths SIZE of FROM to new memory, and give out whole
       blocks.  This is no operation on tensors, for which MLIR would have to
       prove that nothing writes to the operand, and would forget that rows
       have no gaps.  */
    auto copy = [&] (OpBuilder &b, Value from, ArrayRef<OpFoldResult> size)
    {
        Value all
            = memref::AllocOp::create (b, loc, MemRefType::get (room, element));

        Value to = memref::SubViewOp::create (b, loc, all, zeros, size, ones);
        Value out = memref::SubViewOp::create (b, loc, all, zeros, whole, ones);

        bufferization::MaterializeInDestinationOp::create (b, loc, from, to)
            .setWritable (true);

        out = memref::CastOp::create (b, loc, ty, out);
        scf::YieldOp::create (b, loc, out);
    };

    /* The lengths of whole blocks are known.  */
    auto keep = [&] (OpBuilder &b, Location loc)
    {
        Value same = b.createOrFold<tensor::CastOp> (loc, known, v);
        auto inner = scf::IfOp::create (
            b, loc, is_large,
            [&] (OpBuilder &b, Location) { copy (b, same, whole); },
            [&] (OpBuilder &b, Location)
            {
                Value old = bufferization::ToBufferOp::create (
                    b, loc, ty, same, /*read_only=*/true);

                scf::YieldOp::create (b, loc, old);
            });

        scf::YieldOp::create (b, loc, inner.getResults ());
    };

    auto packed = scf::IfOp::create (b, loc, is_whole, keep,
                                     [&] (OpBuilder &b, Location)
                                     { copy (b, v, sizes); });

    return bufferization::ToTensorOp::create (b, loc, known,
                                              packed.getResult (0),
                                              /*restrict=*/true);
}

/* Cut the core into blocks of rows, and let all of them have the same
   size.  */
static void
cut_open (tiler_t &t, const kernel_t &k)
{
    IRRewriter &b = t.b;
    LinalgOp core = t.core;
    Location loc = core.getLoc ();
    lengths_t lengths = find_loop_lengths (core);
    AffineExpr tall = b.getAffineDimExpr (k.tall);
    SmallVector<Value> inputs;

    for (OpOperand *x : core.getDpsInputOperands ())
        inputs.push_back (pack_open (t, x, k));

    b.setInsertionPoint (core);
    Value old = core.getDpsInits ()[0];
    AffineMap map = get_output_map (core);
    const unsigned row = *map.getResultPosition (tall);
    const unsigned column = map.getNumResults () - 1;
    lengths_t sizes = find_lengths (old), whole = sizes;

    whole[row] = b.getIndexAttr (k.height);
    whole[column] = b.getIndexAttr (k.width);

    num_t rows (b, loc, lengths[k.tall]);
    num_t is_wide = num_t (b, loc, lengths[k.wide]) == k.width;
    auto loop = scf::ForOp::create (b, loc, get_index (b, loc, 0), rows,
                                    get_index (b, loc, k.height), old);

    b.setInsertionPointToStart (loop.getBody ());
    Value i = loop.getInductionVar (), all = loop.getRegionIterArg (0);
    AffineExpr n = b.getAffineSymbolExpr (0) - b.getAffineDimExpr (0);

    sizes[row] = affine::makeComposedFoldedAffineMin (
        b, loc,
        AffineMap::get (1, 1, { b.getAffineConstantExpr (k.height), n },
                        b.getContext ()),
        { i, Value (rows) });

    num_t is_whole = (num_t (b, loc, sizes[row]) == k.height) & is_wide;

    const lengths_t zeros (sizes.size (), b.getIndexAttr (0));
    lengths_t offsets = zeros;

    offsets[row] = i;

    /* Compute a whole block of results on top of START.  */
    auto compute = [&] (OpBuilder &b, Value start)
    {
        SmallVector<Value> parts = inputs;

        for (auto [x, part] : llvm::zip (core.getDpsInputOperands (), parts))
        {
            lengths_t size = find_lengths (x->get ());

            lengths_t from (size.size (), b.getIndexAttr (0));
            auto at = core.getMatchingIndexingMap (x).getResultPosition (tall);

            if (at)
            {
                from[*at] = i;
                size[*at] = b.getIndexAttr (k.height);
                part = get_part (b, loc, part, from, size);
            }
        }

        parts.push_back (start);

        return clone (b, core, start.getType (), parts)->getResult (0);
    };

    auto direct = [&] (OpBuilder &b, Location loc)
    {
        Value v = compute (b, get_part (b, loc, all, offsets, whole));

        v = set_part (b, loc, v, all, offsets, whole);
        scf::YieldOp::create (b, loc, v);
    };

    /* Only a part of the block is needed, which goes through new memory.  */
    auto partial = [&] (OpBuilder &b, Location loc)
    {
        auto ty = RankedTensorType::get (decomposeMixedValues (whole).first,
                                         getElementTypeOrSelf (old.getType ()));

        Value block = bufferization::AllocTensorOp::create (
            b, loc, ty, ValueRange (), Value ());

        Value place = get_part (b, loc, all, offsets, sizes);
        Value v = get_part (b, loc, block, zeros, sizes);

        v = linalg::CopyOp::create (b, loc, place, v).getResult (0);
        v = compute (b, set_part (b, loc, v, block, zeros, sizes));
        v = get_part (b, loc, v, zeros, sizes);
        v = linalg::CopyOp::create (b, loc, v, place).getResult (0);
        v = set_part (b, loc, v, all, offsets, sizes);
        scf::YieldOp::create (b, loc, v);
    };

    auto done = scf::IfOp::create (b, loc, is_whole, direct, partial);

    scf::YieldOp::create (b, loc, done.getResults ());
    b.replaceOp (core, loop.getResults ());
}

LogicalResult
yo::run_open_kernel (tiler_t &t, const kernel_t &k)
{
    /* Each unit makes copies of its own.  So a core only gets a few of them,
       which are as large as the caches allow.  */
    constexpr int64_t units_per_core = 3;

    IRRewriter &b = t.b;
    cuts_t outer = cut_singles (t.root, { k.tall, k.wide }), inner;

    /* The launch joins small units.  */
    outer.push_back (
        { k.tall, is_dynamic (t.root, k.tall) ? 2 * k.height : k.many });

    choose_spread (t, outer);
    t.func->setAttr (mark::most_units,
                     b.getI64IntegerAttr (units_per_core * t.target.cores));

    if (t.together && t.spread == k.tall)
    {
        AffineExpr unit = b.getAffineDimExpr (0) * t.grain;

        b.setInsertionPointToStart (&t.func.getBody ().front ());
        t.stride = getValueOrCreateConstantIndexOp (
            b, t.func.getLoc (),
            affine::makeComposedFoldedAffineMin (
                b, t.func.getLoc (),
                AffineMap::get (1, 0,
                                { unit, b.getAffineConstantExpr (k.most) },
                                b.getContext ()),
                { t.together }));
    }

    if (k.pieces)
        inner.push_back ({ k.deep, k.depth });

    inner.push_back ({ k.wide, k.width });

    if (failed (cut_loops (t, is_root, outer, false))
        || failed (cut_loops (t, is_core, inner, false)))
        return failure ();

    t.func.walk ([] (LoopLikeOpInterface loop)
                 { moveLoopInvariantCode (loop); });

    t.func.walk (
        [&] (LinalgOp op)
        {
            if (op->hasAttr (is_core))
                t.core = op;
        });

    cut_open (t, k);

    if (failed (clean_tiles (t.func)))
        return failure ();

    return cut_blocks (t);
}
