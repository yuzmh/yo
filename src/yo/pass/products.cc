/* products.cc - Blocks of matrix products.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A sum of products like a matrix product computes a block of results at
   once that fills the registers, and copies what it reads most often to
   memory without gaps.  */

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "pass/tiler.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/* The results of a product with panels are at positions like 16 * d1 + d2.
   Give them these two dimensions too, so that each loop has its own.  */
void
yo::split_panels (tiler_t &t)
{
    auto op = dyn_cast<linalg::GenericOp> (t.core.getOperation ());

    if (!op || t.root != t.core || !has_known_loops (op))
        return;

    AffineMap map = get_output_map (op);
    unsigned loops = op.getNumLoops (), rank = map.getNumResults ();

    if (!rank || map.isProjectedPermutation () || rank + 2 != loops)
        return;

    IRRewriter &b = t.b;
    Location loc = op.getLoc ();
    Value out = op.getDpsInits ()[0];
    auto fill = out.getDefiningOp<linalg::FillOp> ();

    if (fill)
        out = fill.getOutputs ()[0];

    auto ty = cast<RankedTensorType> (out.getType ());
    SmallVector<int64_t> sizes = op.getStaticLoopRanges ();
    auto cut = ty.clone (ArrayRef (sizes).drop_back ());
    SmallVector<ReassociationIndices> groups;

    for (int64_t i = 0; i < rank; i++)
        groups.push_back ({ i });

    groups.back ().push_back (rank);

    b.setInsertionPoint (op);
    out = tensor::ExpandShapeOp::create (b, loc, cut, out, groups);

    if (fill)
        out = linalg::FillOp::create (b, loc, fill.getInputs (), out)
                  .getResult (0);

    SmallVector<AffineMap> maps = op.getIndexingMapsArray ();

    maps.back () = b.getMultiDimIdentityMap (loops).getMajorSubMap (rank + 1);
    auto fresh
        = linalg::GenericOp::create (b, loc, cut, op.getDpsInputs (), out, maps,
                                     op.getIteratorTypesArray ());

    fresh.getRegion ().takeBody (op.getRegion ());

    for (StringRef name : { is_root, is_core })
        fresh->setAttr (name, b.getUnitAttr ());

    b.replaceOpWithNewOp<tensor::CollapseShapeOp> (op, ty, fresh.getResult (0),
                                                   groups);

    if (fill && fill->use_empty ())
        b.eraseOp (fill);

    t.root = t.core = fresh;
}

/* Return the dimensions that all operands with the vectors of K have too,
   in front of the sum, and that no other operand has.  */
static SmallVector<int>
find_panels (LinalgOp op, const kernel_t &k)
{
    SmallVector<int> panels;

    for (int dim : get_dims (op).parallel)
    {
        if (dim == k.wide || dim == k.tall)
            continue;

        for (OpOperand *x : op.getDpsInputOperands ())
        {
            AffineMap map = op.getMatchingIndexingMap (x);
            auto at = map.getResultPosition (
                getAffineDimExpr (dim, op.getContext ()));

            auto sum = map.getResultPosition (
                getAffineDimExpr (k.deep, op.getContext ()));

            if (has_dim (map, k.wide) ? !at || !sum || *at > *sum
                                      : has_dim (map, dim))
                return {};
        }

        panels.push_back (dim);
    }

    return panels;
}

/* Return the longest dimension of OP for which an operand with the vectors
   WIDE is always the same, or -1.  */
static int
find_tall (LinalgOp op, int wide)
{
    SmallVector<int64_t> sizes = get_loop_sizes (op);
    int64_t most = 1;
    int best = -1;

    for (int dim : get_dims (op).parallel)
    {
        bool shares = llvm::any_of (
            op.getIndexingMapsArray (), [&] (AffineMap map)
            { return has_dim (map, wide) && !has_dim (map, dim); });

        if (dim != wide && shares && sizes[dim] > most)
        {
            most = sizes[dim];
            best = dim;
        }
    }

    return best;
}

/* Return whether OP walks down the long rows of a matrix, and reads each
   element once.  */
static bool
has_far_rows (LinalgOp op, const kernel_t &k)
{
    /* Closer rows are in the same lines, or found by the processor.  */
    constexpr int64_t far_bits = 2048;

    return llvm::any_of (
        op.getDpsInputOperands (),
        [&] (OpOperand *x)
        {
            AffineMap map = op.getMatchingIndexingMap (x);

            if (!has_dim (map, k.wide) || !has_dim (map, k.deep))
                return false;

            auto shape = cast<ShapedType> (x->get ().getType ()).getShape ();

            return !map.getResults ().back ().isFunctionOfDim (k.deep)
                   && get_likely_size (shape.back ())
                              * get_bit_width (x->get ())
                          >= far_bits;
        });
}

/* Choose how much of the reduction runs at once, so that the shared data
   stays in the first cache.  */
static void
set_depth (tiler_t &t, kernel_t &k)
{
    SmallVector<int64_t> sizes = get_loop_sizes (t.core);
    int64_t size = sizes[k.deep], l1 = t.target.l1, bytes = 1;

    k.depth = size;

    if (t.root != t.core)
        return;

    for (OpOperand *x : t.core.getDpsInputOperands ())
    {
        if (has_dim (t.core.getMatchingIndexingMap (x), k.wide))
            bytes = std::max<int64_t> (bytes, get_bit_width (x->get ()) / 8);
    }

    /* Without shared data, some rows at once keep the results in registers
       while the memory is read in its order.  */
    if (k.tall < 0)
    {
        int64_t rows = t.target.registers / 2;

        if (!has_far_rows (t.core, k) || size < 2 * rows)
            return;

        k.pieces = true;
        k.depth = rows;
        k.width = std::min (k.width, 2 * get_lanes (t.target, t.core));
        k.many = llvm::divideCeil (sizes[k.wide], t.target.cores);
        k.many = llvm::alignTo (std::min (k.many, l1 / 2 / bytes), k.width);

        return;
    }

    /* Panels are read in their order, so that a part may come from the
       second cache.  */
    int64_t room = k.panels.empty () ? l1 * 3 / 4 : l1;
    int64_t most = std::max<int64_t> (room / bytes / k.width, 32);

    k.pieces = size > most || is_dynamic (t.core, k.deep);

    /* Pieces of about the same length.  */
    if (is_dynamic (t.core, k.deep))
        k.depth = most;
    else if (k.pieces)
        k.depth = llvm::divideCeil (size, llvm::divideCeil (size, most));
}

/* Choose how many rows a unit of work has.  Their data fills half of the
   second cache at most, and each core gets the same number of units.  */
static void
set_many (tiler_t &t, kernel_t &k)
{
    int64_t rows = get_loop_sizes (t.core)[k.tall], cores = t.target.cores;
    int64_t bytes = 0;

    for (OpOperand *x : t.core.getDpsInputOperands ())
    {
        if (has_dim (t.core.getMatchingIndexingMap (x), k.tall))
            bytes += k.depth * get_bit_width (x->get ()) / 8;
    }

    int64_t fit = t.target.l2 / 2 / std::max<int64_t> (bytes, 1);

    k.most = std::max (fit - fit % k.height, k.height);
    int64_t units = llvm::divideCeil (rows, k.most);

    /* Without copies of their own, short units cost nothing.  */
    if (!k.panels.empty ())
        units = std::max (units, std::min (rows / 24, 3 * cores));

    units = llvm::alignTo (units, cores);
    k.many = llvm::alignTo (llvm::divideCeil (rows, units), k.height);

    /* The launch joins small units.  */
    if (is_dynamic (t.core, k.tall))
        k.many = std::min (k.many, 8 * k.height);
}

/* Return whether the terms of the sum OP need registers of their own.  A
   product does not, as it becomes one operation with the sum.  */
static bool
has_long_terms (LinalgOp op)
{
    int64_t count = llvm::count_if (
        op.getBlock ()->without_terminator (), [] (Operation &x)
        { return !isa<CastOpInterface, arith::ConstantOp> (x); });

    return count > 2;
}

bool
yo::find_kernel (tiler_t &t, kernel_t &k)
{
    LinalgOp op = t.core;

    k.wide = get_last_dim (get_output_map (op));

    if (k.wide < 0 || !is_plain (op) || op.getNumDpsInits () != 1)
        return false;

    SmallVector<int64_t> sizes = get_loop_sizes (op);
    SmallVector<unsigned> reduced = get_dims (op).reduced;
    SmallVector<AffineExpr> still;

    for (unsigned dim = 0; dim < sizes.size (); dim++)
        still.push_back (llvm::is_contained (reduced, dim)
                             ? t.b.getAffineConstantExpr (0)
                             : t.b.getAffineDimExpr (dim));

    /* While the reductions stand still, all operands are contiguous in the
       vector, or do not depend on it.  */
    bool some = false;

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);

        if (!has_dim (map, k.wide))
            continue;

        if (!is_dense_along (
                map.replaceDimsAndSymbols (still, {}, sizes.size (), 0),
                k.wide))
            return false;

        some = true;
    }

    int64_t lanes = get_lanes (t.target, op), size = sizes[k.wide];

    if (!some || size < lanes)
        return false;

    k.tall = find_tall (op, k.wide);
    k.deep = *llvm::max_element (reduced, [&] (unsigned x, unsigned y)
                                 { return sizes[x] < sizes[y]; });

    /* Results, a row of shared data for each vector, and one broadcast.
       Without shared data, eight sums keep two units busy that take four
       cycles.  LLVM only keeps vectors in registers whose length is a power
       of two.  */
    uint64_t most = size / lanes;
    int64_t vectors = llvm::bit_floor (std::min<uint64_t> (most, 2));

    if (k.tall < 0)
        vectors = llvm::bit_floor (std::min<uint64_t> (most, 8));

    k.width = vectors * lanes;

    if (k.tall >= 0)
    {
        /* Two rows of terms are computed at the same time.  */
        int64_t terms = has_long_terms (op) ? 2 * vectors : 0;
        int64_t room = (t.target.registers - vectors - 1 - terms) / vectors;

        k.height = std::min ({ room, int64_t (8), sizes[k.tall] });

        if (k.width == size && t.core == t.root && reduced.size () == 1)
            k.panels = find_panels (op, k);
    }

    set_depth (t, k);

    if (k.tall >= 0)
        set_many (t, k);

    return true;
}

/* Return whether a copy of the operand X of OP makes the tiles faster.  It
   does if X is read a few times, and if its rows are far from each
   other.  */
static bool
is_packed (tiler_t &t, LinalgOp op, OpOperand *x, const kernel_t &k)
{
    AffineMap map = op.getMatchingIndexingMap (x);
    auto part = x->get ().getDefiningOp<tensor::ExtractSliceOp> ();

    if (!part || !has_dim (map, k.deep) || map.getNumResults () < 2
        || !part.getType ().hasStaticShape ()
        || llvm::any_of (k.panels,
                         [&] (int dim) { return has_dim (map, dim); }))
        return false;

    /* The copy is on the stack.  */
    int64_t bits = get_bit_width (part);

    if (get_likely_elements (part.getSourceType ()) * bits / 8
            < int64_t (t.target.l1) * 2
        || part.getType ().getNumElements () * bits / 8 > max_stack_bytes)
        return false;

    /* Either all rows of the tile share it, or all vectors do.  */
    return has_dim (map, k.tall) ? !has_dim (map, k.wide)
                                 : get_last_dim (map) == k.wide;
}

/* Copy the shared data of each tile to memory without gaps.  */
static void
pack (tiler_t &t, const kernel_t &k)
{
    /* The parts leave the loops that they do not depend on, and their copies
       stay next to them.  */
    t.func.walk ([] (LoopLikeOpInterface loop)
                 { moveLoopInvariantCode (loop); });

    t.func.walk (
        [&] (LinalgOp op)
        {
            if (!op->hasAttr (is_core))
                return;

            for (OpOperand *x : op.getDpsInputOperands ())
            {
                if (!is_packed (t, op, x, k))
                    continue;

                Value part = x->get ();

                t.b.setInsertionPointAfterValue (part);
                x->set (bufferization::AllocTensorOp::create (
                    t.b, op.getLoc (), cast<RankedTensorType> (part.getType ()),
                    ValueRange (), part));
            }
        });
}

LogicalResult
yo::cut_blocks (tiler_t &t)
{
    cuts_t cuts;

    t.func.walk (
        [&] (LinalgOp op)
        {
            if (!op->hasAttr (is_core))
                return WalkResult::advance ();

            for (int dim : get_dims (op).reduced)
                cuts.push_back ({ dim, 1 });

            return WalkResult::interrupt ();
        });

    if (failed (cut_loops (t, is_core, cuts, false)))
        return failure ();

    mark_small (t.func);

    return success ();
}

LogicalResult
yo::run_kernel (tiler_t &t, const kernel_t &k)
{
    SmallVector<int> special = { k.wide, k.tall };

    llvm::append_range (special, k.panels);

    /* The dimensions of the core are those of the root, as the root reads it
       element by element.  Threads share the rows, and each goes through all
       panels.  */
    cuts_t outer = cut_singles (t.root, special), inner;

    if (k.tall >= 0)
        outer.push_back ({ k.tall, k.many });

    /* The loop over pieces surrounds that of the vectors.  Then only larger
       parts of the vectors are distributed, or rows.  */
    if (k.pieces)
        inner.push_back ({ k.deep, k.depth });

    if (k.pieces && k.tall < 0)
        outer.push_back ({ k.wide, k.many });

    for (int dim : k.panels)
        inner.push_back ({ dim, 1 });

    inner.push_back ({ k.wide, k.width });

    cuts_t shared = outer;

    if (!k.pieces)
        shared.push_back (inner.back ());

    StringRef mark = k.pieces ? is_core : is_root;

    choose_spread (t, shared);

    if (failed (cut_loops (t, is_root, outer))
        || failed (cut_loops (t, mark, inner)))
        return failure ();

    if (k.tall >= 0 && k.many >= 3 * k.height)
        pack (t, k);

    if (k.tall >= 0 && k.many > k.height
        && failed (cut_loops (t, mark, { { k.tall, k.height } })))
        return failure ();

    return cut_blocks (t);
}
