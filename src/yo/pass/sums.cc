/* sums.cc - Sums that share what they read.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A few sums along the rows of a matrix run at once, so that what they all
   read is loaded once.  */

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "pass/tiler.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/* How many sums are computed at once.  */
static constexpr int64_t rows_at_once = 4;

/* Return the dimension of the results if each is a sum along contiguous
   operands, and some of these are the same for all results.  Return -1 for
   others.  */
int
tiler::find_shared_row ()
{
    constexpr int64_t least_length = 32;

    if (!core)
        return -1;

    loop_nest loops (core);

    /* The root may take each sum once.  */
    if ((core != root && root.getNumLoops () != loops.parallel.size ())
        || !isa<linalg::GenericOp> (core.getOperation ()) || !is_plain (core)
        || core.getNumDpsInits () != 1 || loops.parallel.empty ()
        || loops.reduced.size () != 1
        || loops.sizes[loops.reduced[0]] < least_length)
        return -1;

    int row = int (loops.parallel.back ()), along = int (loops.reduced[0]);

    if (core != root && along != int (loops.sizes.size ()) - 1)
        return -1;

    bool is_shared = false;

    for (OpOperand *x : core.getDpsInputOperands ())
    {
        AffineMap map = core.getMatchingIndexingMap (x);

        if (has_dim (map, along) && !is_dense_along (map, along))
            return -1;

        is_shared |= has_dim (map, along) && !has_dim (map, row);
    }

    return is_shared && loops.sizes[size_t (row)] >= rows_at_once ? row : -1;
}

/* Return how many results along ROW to compute before the next index of
   the other loops, so that what these read again is still in a cache.
   Return 0 if all of it fits, or if nothing is read again.  */
int64_t
tiler::get_rows_in_cache (unsigned row)
{
    loop_nest loops (core);
    int64_t bytes = 0, again = 1;

    for (unsigned dim : loops.parallel)
        again *= dim == row ? 1 : loops.sizes[dim];

    for (OpOperand *x : core.getDpsInputOperands ())
    {
        AffineMap map = core.getMatchingIndexingMap (x);

        if (!has_dim (map, int (row)))
            continue;

        if (llvm::any_of (loops.parallel, [&] (unsigned dim)
                          { return dim != row && has_dim (map, int (dim)); }))
            return 0;

        bytes += loops.sizes[loops.reduced[0]] * get_bit_width (x->get ()) / 8;
    }

    int64_t size = loops.sizes[row];

    if (!bytes || again < 8 || spread == int (row)
        || size * bytes <= int64_t (target.l1) / 2)
        return 0;

    /* Long rows only fit into the second cache.  */
    int64_t room = target.l1 / 2;

    if (room / bytes < 2 * rows_at_once)
        room = target.l2 / 2;

    int64_t block
        = std::max (room / bytes / rows_at_once, int64_t (1)) * rows_at_once;

    return block < size ? block : 0;
}

/* Compute a few sums at once, which share what they read.  The loop along
   the operands is the outer one, and LLVM makes vectors of it.  */
LogicalResult
tiler::run_sums (unsigned row)
{
    loop_nest loops (core);
    int64_t lanes = target.vectorbits / get_bit_width (core.getDpsInits ()[0]);
    size_t rank = root.getNumLoops ();

    SmallVector<int64_t> sizes (rank, 0), order;

    for (unsigned dim : loops.parallel)
    {
        sizes[dim] = dim == row ? rows_at_once : loops.sizes[dim] > 1;
        order.push_back (dim);
    }

    if (core == root)
        order.push_back (loops.reduced[0]);

    choose_spread (sizes);

    if (int64_t block = get_rows_in_cache (row))
    {
        SmallVector<int64_t> outer (rank, 0);
        outer[row] = block;
        int shared = std::exchange (spread, -1);

        if (failed (tile_all (is_root, outer, order, true))
            || failed (peel_all ()))
            return failure ();

        spread = shared;
    }

    if (failed (tile_all (is_root, sizes, order, true)) || failed (peel_all ()))
        return failure ();

    /* Each lane has a sum of its own, and these are added at the end.  */
    spread = -1;
    unsigned along = loops.reduced[0];

    SmallVector<int64_t> cut (loops.sizes.size (), 0);
    cut[along] = 2 * lanes;
    scf::SCFTilingOptions options;

    options.setTileSizes (getAsIndexOpFoldResult (b.getContext (), cut));
    options.setReductionTilingStrategy (
        ReductionTilingStrategy::PartialReductionOuterReduction);

    options.setReductionDims ({ along });

    for (LinalgOp op : collect<LinalgOp> (func, [] (LinalgOp op)
                                          { return op->hasAttr (is_core); }))
    {
        /* The sums of a part whose size is not known would have no place.  */
        if (llvm::any_of (loops.parallel, [&] (unsigned dim)
                          { return is_dynamic (op, int (dim)); }))
            continue;

        b.setInsertionPoint (op);
        auto done = scf::tileUsingSCF (
            b, cast<TilingInterface> (op.getOperation ()), options);

        if (failed (done))
            return failure ();

        b.replaceOp (op, done->replacements);
    }

    if (failed (peel_all ()))
        return failure ();

    mark_small (func);

    return success ();
}
