/* products.cc - Blocks of matrix products.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A sum of products like a matrix product computes a block of results at
   once that fills the registers, and copies what it reads most often to
   memory without gaps.  */

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "pass/tiler.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/* Return whether neighbors in the dimension DIM are neighbors in an
   operand of OP with MAP, at least while the reductions stand still.  */
static bool
is_dense (LinalgOp op, AffineMap map, int dim)
{
    SmallVector<unsigned> reduced = get_dims (op).reduced;
    AffineExpr zero = getAffineConstantExpr (0, map.getContext ());
    llvm::DenseMap<AffineExpr, AffineExpr> still;

    for (unsigned x : reduced)
        still[getAffineDimExpr (x, map.getContext ())] = zero;

    if (!map.getNumResults ()
        || get_dim_of (map.getResults ().back ().replace (still)) != dim)
        return false;

    return llvm::none_of (map.getResults ().drop_back (), [&] (AffineExpr x)
                          { return x.isFunctionOfDim (unsigned (dim)); });
}

/* The results of a product with panels are at positions like 16 * d1 + d2.
   Give them these two dimensions too, so that each loop has its own.  */
LogicalResult
tiler::split_panels ()
{
    auto op = dyn_cast_or_null<linalg::GenericOp> (core.getOperation ());

    if (!op || root != core || !has_known_loops (op))
        return success ();

    AffineMap map = get_output_map (op);
    unsigned loops = op.getNumLoops ();

    if (!map.getNumResults () || map.isProjectedPermutation ()
        || map.getNumResults () + 2 != loops)
        return success ();

    SmallVector<int64_t> sizes = op.getStaticLoopRanges ();
    Location loc = op.getLoc ();
    Value out = op.getDpsInits ()[0];
    auto fill = out.getDefiningOp<linalg::FillOp> ();

    if (fill)
        out = fill.getOutputs ()[0];

    auto ty = cast<RankedTensorType> (out.getType ());
    auto cut = RankedTensorType::get (ArrayRef (sizes).drop_back (),
                                      ty.getElementType ());

    SmallVector<ReassociationIndices> groups;

    for (int64_t i = 0; i < int64_t (loops) - 2; ++i)
        groups.push_back ({ i });

    groups.back ().push_back (int64_t (loops) - 2);
    b.setInsertionPoint (op);
    Value parts = tensor::ExpandShapeOp::create (b, loc, cut, out, groups);

    if (fill)
        parts = linalg::FillOp::create (b, loc, fill.getInputs (), parts)
                    .getResult (0);

    SmallVector<AffineMap> maps = op.getIndexingMapsArray ();

    maps.back () = b.getMultiDimIdentityMap (loops).getMajorSubMap (loops - 1);
    auto fresh
        = linalg::GenericOp::create (b, loc, cut, op.getDpsInputs (), parts,
                                     maps, op.getIteratorTypesArray ());

    fresh.getRegion ().takeBody (op.getRegion ());

    for (StringRef name : { is_root, is_core })
        fresh->setAttr (name, b.getUnitAttr ());

    b.replaceOpWithNewOp<tensor::CollapseShapeOp> (op, ty, fresh.getResult (0),
                                                   groups);

    if (fill && fill->use_empty ())
        b.eraseOp (fill);

    root = core = fresh;

    return success ();
}

/* Return the dimensions that all operands with vectors have too, in front
   of the sum, and that no other operand has.  */
SmallVector<int>
tiler::find_panels (const micro_kernel &k)
{
    loop_nest loops (core);
    SmallVector<int> out;

    if (core != root || loops.reduced.size () != 1)
        return out;

    AffineExpr deep = getAffineDimExpr (loops.reduced[0], b.getContext ());

    for (unsigned dim : loops.parallel)
    {
        if (int (dim) == k.wide || int (dim) == k.tall)
            continue;

        AffineExpr expr = getAffineDimExpr (dim, b.getContext ());

        if (!llvm::all_of (
                core.getDpsInputOperands (),
                [&] (OpOperand *x)
                {
                    AffineMap map = core.getMatchingIndexingMap (x);

                    if (has_dim (map, k.wide) != has_dim (map, int (dim)))
                        return false;

                    auto at = map.getResultPosition (expr),
                         sum = map.getResultPosition (deep);

                    return !has_dim (map, k.wide) || (at && sum && *at < *sum);
                }))
            return {};

        out.push_back (int (dim));
    }

    return out;
}

/* Return the dimension that profits most from sharing loads, or -1.  */
int
tiler::find_tall (int wide)
{
    loop_nest loops (core);
    int best = -1;

    for (unsigned dim : loops.parallel)
    {
        if (int (dim) == wide || loops.sizes[dim] < 2)
            continue;

        bool shares = llvm::any_of (
            core.getDpsInputOperands (),
            [&] (auto *x)
            {
                AffineMap map = core.getMatchingIndexingMap (x);

                return has_dim (map, wide) && !has_dim (map, int (dim));
            });

        if (shares && (best < 0 || loops.sizes[dim] > loops.sizes[best]))
            best = int (dim);
    }

    return best;
}

/* Return whether the core walks down the long rows of a matrix, and reads
   each element once.  */
bool
tiler::has_far_rows (const micro_kernel &k)
{
    /* Closer rows are in the same lines, or found by the processor.  */
    constexpr int64_t far_bytes = 256;

    return llvm::any_of (
        core.getDpsInputOperands (),
        [&] (OpOperand *x)
        {
            AffineMap map = core.getMatchingIndexingMap (x);
            auto shape = cast<ShapedType> (x->get ().getType ()).getShape ();

            return has_dim (map, k.wide) && has_dim (map, k.deep)
                   && !map.getResults ().back ().isFunctionOfDim (
                       unsigned (k.deep))
                   && get_likely_size (shape.back ())
                              * get_bit_width (x->get ()) / 8
                          >= far_bytes;
        });
}

/* Choose how much of the reduction runs at once, so that the shared data
   stays in the first cache.  */
void
tiler::set_depth (micro_kernel &k)
{
    loop_nest loops (core);
    int64_t lanes = target.vectorbits / get_bit_width (core.getDpsInits ()[0]);
    int64_t bytes = 1;

    for (OpOperand *x : core.getDpsInputOperands ())
    {
        if (has_dim (core.getMatchingIndexingMap (x), k.wide))
            bytes = std::max (bytes, int64_t (get_bit_width (x->get ()) / 8));
    }

    k.deep = int (
        *llvm::max_element (loops.reduced, [&] (unsigned x, unsigned y)
                            { return loops.sizes[x] < loops.sizes[y]; }));

    int64_t size = loops.sizes[size_t (k.deep)];

    k.depth = size;

    if (root != core)
        return;

    /* Without shared data, some rows at once keep the results in registers
       while the memory is read in its order.  */
    if (k.tall < 0)
    {
        int64_t rows = target.registers / 2;

        if (!has_far_rows (k) || size < 2 * rows)
            return;

        k.depth = rows;
        k.width = std::min (k.width, 2 * lanes);
        k.many = llvm::divideCeil (loops.sizes[size_t (k.wide)], target.cores);
        k.many = llvm::alignTo (
            std::min (k.many, int64_t (target.l1) / 2 / bytes), k.width);

        k.pieces = true;

        return;
    }

    /* Panels are read in their order, so that a part may come from the
       second cache.  */
    int64_t panel_bytes = !k.panels.empty () ? int64_t (target.l1)
                                             : int64_t (target.l1) * 3 / 4;

    int64_t most = std::max<int64_t> (panel_bytes / bytes / k.width, 32);

    if (is_dynamic (core, k.deep))
    {
        k.depth = most;
        k.pieces = true;

        return;
    }

    /* Pieces of about the same length.  */
    k.depth = size <= most
                  ? size
                  : llvm::divideCeil (size, llvm::divideCeil (size, most));

    k.pieces = k.depth < size;
}

/* Choose how many rows a unit of work has.  Their data fills half of the
   second cache at most, and each core gets the same number of units.  */
void
tiler::set_many (micro_kernel &k)
{
    if (k.tall < 0)
        return;

    int64_t rows = loop_nest (core).sizes[size_t (k.tall)], row = 0;

    for (OpOperand *x : core.getDpsInputOperands ())
    {
        if (has_dim (core.getMatchingIndexingMap (x), k.tall))
            row += k.depth * get_bit_width (x->get ()) / 8;
    }

    int64_t most = int64_t (target.l2) / 2 / std::max<int64_t> (row, 1);

    most = std::max (most - most % k.height, k.height);
    k.most = most;
    int64_t units = int64_t (llvm::divideCeil (rows, most));

    /* Without copies of their own, short units cost nothing.  */
    if (!k.panels.empty ())
        units
            = std::max (units, std::min<int64_t> (rows / 24, 3 * target.cores));

    units = llvm::alignTo (units, target.cores);

    k.many = llvm::alignTo (llvm::divideCeil (rows, units), k.height);

    /* The launch joins small units.  */
    if (is_dynamic (core, k.tall))
        k.many = std::min (k.many, 8 * k.height);
}

std::optional<micro_kernel>
tiler::find_kernel ()
{
    if (!core || !is_plain (core) || core.getNumDpsInits () != 1)
        return std::nullopt;

    loop_nest loops (core);
    micro_kernel k;

    k.wide = get_last_dim (get_output_map (core));

    if (k.wide < 0 || loops.reduced.empty ())
        return std::nullopt;

    /* All operands are contiguous in the vector, or do not depend on it.  */
    bool some = false;

    for (OpOperand *x : core.getDpsInputOperands ())
    {
        AffineMap map = core.getMatchingIndexingMap (x);

        if (has_dim (map, k.wide) && !is_dense (core, map, k.wide))
            return std::nullopt;

        some |= has_dim (map, k.wide);
    }

    int64_t lanes = target.vectorbits / get_bit_width (core.getDpsInits ()[0]);
    int64_t size = loops.sizes[size_t (k.wide)];

    if (!some || size < lanes)
        return std::nullopt;

    k.tall = find_tall (k.wide);

    /* Results, a row of shared data for each vector, and one broadcast.
       Without shared data, eight sums keep two units busy that take four
       cycles.  LLVM only keeps vectors in registers whose length is a power
       of two.  */
    int64_t vectors = k.tall < 0 ? 8 : 2;

    vectors = llvm::bit_floor (uint64_t (std::min (vectors, size / lanes)));
    k.width = vectors * lanes;

    if (k.tall >= 0)
    {
        int64_t rows = loops.sizes[size_t (k.tall)];
        int64_t room = (int64_t (target.registers) - vectors - 1) / vectors;

        k.height = std::min (std::min<int64_t> (room, 8), rows);
    }

    if (k.tall >= 0 && k.width == size)
        k.panels = find_panels (k);

    set_depth (k);
    set_many (k);

    return k;
}

/* Return whether a copy of the operand X of the core makes the tiles
   faster.  It does if X is read a few times, and if its rows are far from
   each other.  */
bool
tiler::is_packed (LinalgOp op, OpOperand *x, const micro_kernel &k)
{
    AffineMap map = op.getMatchingIndexingMap (x);
    auto part = x->get ().getDefiningOp<tensor::ExtractSliceOp> ();

    if (!part || !has_dim (map, k.deep) || map.getNumResults () < 2
        || llvm::any_of (k.panels,
                         [&] (int dim) { return has_dim (map, dim); }))
        return false;

    int64_t bytes = get_likely_elements (part.getSourceType ())
                    * get_bit_width (part) / 8;

    if (bytes < int64_t (target.l1) * 2)
        return false;

    /* The copy is on the stack.  */
    if (!part.getType ().hasStaticShape ()
        || part.getType ().getNumElements () * get_bit_width (part) / 8
               > max_stack_bytes)
        return false;

    /* Either all rows of the tile share it, or all vectors do.  */
    bool rows = !has_dim (map, k.tall) && get_last_dim (map) == k.wide;
    bool vectors = has_dim (map, k.tall) && !has_dim (map, k.wide);

    return rows || vectors;
}

/* Copy the shared data of each tile to memory without gaps.  */
void
tiler::pack (const micro_kernel &k)
{
    if (k.tall < 0 || k.many < 3 * k.height)
        return;

    /* The parts leave the loops that they do not depend on, and their copies
       stay next to them.  */
    func.walk ([] (LoopLikeOpInterface loop) { moveLoopInvariantCode (loop); });

    func.walk (
        [&] (LinalgOp op)
        {
            if (!op->hasAttr (is_core))
                return;

            for (OpOperand *x : op.getDpsInputOperands ())
            {
                if (!is_packed (op, x, k))
                    continue;

                Value part = x->get ();

                b.setInsertionPointAfterValue (part);
                x->set (bufferization::AllocTensorOp::create (
                    b, op.getLoc (), cast<RankedTensorType> (part.getType ()),
                    ValueRange (), part));
            }
        });
}

LogicalResult
tiler::run_kernel (micro_kernel k)
{
    loop_nest outer (root), inner (core);
    size_t rank = outer.sizes.size ();

    SmallVector<int64_t> sizes (rank, 0), order;

    /* The dimensions of the core are those of the root, as the root reads it
       element by element.  */
    for (unsigned dim : outer.parallel)
    {
        bool special = int (dim) == k.wide || int (dim) == k.tall
                       || llvm::is_contained (k.panels, int (dim));

        sizes[dim] = !special && outer.sizes[dim] > 1;

        if (!special)
            order.push_back (dim);
    }

    if (k.tall >= 0)
    {
        sizes[size_t (k.tall)] = k.many;
        order.push_back (k.tall);
    }

    llvm::append_range (order, k.panels);
    order.push_back (k.wide);

    for (unsigned dim : outer.reduced)
        order.push_back (dim);

    /* With pieces, the loop over them surrounds that of the vectors.  Then
       only larger parts of the vectors are distributed, or rows.  */
    if (!k.pieces)
        sizes[size_t (k.wide)] = k.width;
    else if (k.tall < 0)
        sizes[size_t (k.wide)] = k.many;

    choose_spread (sizes);

    /* Threads share the rows, and each goes through all panels.  */
    for (int dim : k.panels)
        sizes[size_t (dim)] = !k.pieces;

    if (failed (tile_all (is_root, sizes, order, true)) || failed (peel_all ()))
        return failure ();

    spread = -1;

    if (k.pieces)
    {
        SmallVector<int64_t> cut (rank, 0), first = { k.deep };

        for (int dim : k.panels)
        {
            cut[size_t (dim)] = 1;
            first.push_back (dim);
        }

        first.push_back (k.wide);
        cut[size_t (k.deep)] = k.depth;
        cut[size_t (k.wide)] = k.width;

        for (int64_t dim = 0; dim < int64_t (rank); dim++)
        {
            if (!llvm::is_contained (first, dim))
                first.push_back (dim);
        }

        if (failed (tile_all (is_core, cut, first, false))
            || failed (peel_all ()))
            return failure ();
    }

    pack (k);

    if (k.tall >= 0 && k.many > k.height)
    {
        SmallVector<int64_t> cut (rank, 0);
        cut[size_t (k.tall)] = k.height;

        if (failed (
                tile_all (k.pieces ? is_core : is_root, cut, order, !k.pieces))
            || failed (peel_all ()))
            return failure ();
    }

    SmallVector<int64_t> one (inner.sizes.size (), 0), last;

    for (unsigned dim : inner.reduced)
    {
        one[dim] = 1;
        last.push_back (dim);
    }

    for (unsigned dim : inner.parallel)
        last.push_back (dim);

    if (failed (tile_all (is_core, one, last, false)))
        return failure ();

    mark_small (func);

    return success ();
}
