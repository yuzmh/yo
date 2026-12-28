/* sums.cc - Sums that share what they read.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A few sums along the rows of a matrix run at once, so that what they all
   read is loaded once.  */

#include "pass/tiler.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/* How many sums are computed at once.  */
static constexpr int64_t rows_at_once = 4;

int
yo::find_shared_row (tiler_t &t)
{
    constexpr int64_t least_length = 32;

    LinalgOp op = t.core;
    SmallVector<int64_t> sizes = get_loop_sizes (op);

    auto [parallel, reduced] = get_dims (op);

    if (!is_plain (op) || op.getNumDpsInits () != 1 || parallel.empty ()
        || reduced.size () != 1 || sizes[reduced[0]] < least_length)
        return -1;

    int row = parallel.back (), along = reduced[0];

    /* The root may take each sum once.  */
    if (op != t.root
        && (t.root.getNumLoops () != parallel.size () || along < row))
        return -1;

    bool is_shared = false;

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);

        if (!has_dim (map, along))
            continue;

        if (!is_dense_along (map, along))
            return -1;

        is_shared |= !has_dim (map, row);
    }

    return is_shared && sizes[row] >= rows_at_once ? row : -1;
}

/* Return how many results along ROW to compute before the next index of
   the other loops, so that what these read again is still in a cache.
   Return 0 if all of it fits, or if nothing is read again.  */
static int64_t
get_rows_in_cache (tiler_t &t, int row)
{
    SmallVector<int64_t> sizes = get_loop_sizes (t.core);
    loop_dims dims = get_dims (t.core);
    int64_t bytes = 0, again = 1;

    llvm::erase (dims.parallel, row);

    for (int dim : dims.parallel)
        again *= sizes[dim];

    for (OpOperand *x : t.core.getDpsInputOperands ())
    {
        AffineMap map = t.core.getMatchingIndexingMap (x);

        if (!has_dim (map, row))
            continue;

        if (llvm::any_of (dims.parallel,
                          [&] (int dim) { return has_dim (map, dim); }))
            return 0;

        bytes += sizes[dims.reduced[0]] * get_bit_width (x->get ()) / 8;
    }

    int64_t room = t.target.l1 / 2;

    if (!bytes || again < 8 || t.spread == row || sizes[row] * bytes <= room)
        return 0;

    /* Long rows only fit into the second cache.  */
    if (room / bytes < 2 * rows_at_once)
        room = t.target.l2 / 2;

    int64_t block
        = std::max<int64_t> (room / bytes / rows_at_once, 1) * rows_at_once;

    return block < sizes[row] ? block : 0;
}

/* Let each vector of the loop ALONG have sums of its own, which are added
   at the end.  */
static LogicalResult
split_lanes (tiler_t &t, unsigned along, int64_t width)
{
    auto all = collect<LinalgOp> (t.func, [] (LinalgOp op)
                                  { return op->hasAttr (is_core); });

    for (LinalgOp op : all)
    {
        /* The sums of a part whose size is not known would have no place.  */
        if (llvm::any_of (get_dims (op).parallel,
                          [&] (int dim) { return is_dynamic (op, dim); }))
            continue;

        SmallVector<int64_t> sizes (op.getNumLoops (), 0);
        scf::SCFTilingOptions options;

        sizes[along] = width;
        options.setTileSizes (getAsIndexOpFoldResult (op.getContext (), sizes));
        options.setReductionTilingStrategy (
            ReductionTilingStrategy::PartialReductionOuterReduction);

        options.setReductionDims ({ along });

        t.b.setInsertionPoint (op);
        auto done = scf::tileUsingSCF (
            t.b, cast<TilingInterface> (op.getOperation ()), options);

        if (failed (done))
            return failure ();

        t.b.replaceOp (op, done->replacements);
    }

    return finish_loops (t);
}

/* The loop along the operands is the outer one, and LLVM makes vectors of
   it.  */
LogicalResult
yo::run_sums (tiler_t &t, int row)
{
    int64_t width = 2 * get_lanes (t.target, t.core);
    unsigned along = get_dims (t.core).reduced[0];
    cuts_t cuts = cut_singles (t.core, row), outer;

    cuts.push_back ({ row, rows_at_once });

    choose_spread (t, cuts);

    if (int64_t block = get_rows_in_cache (t, row))
        outer.push_back ({ row, block });

    if (failed (cut_loops (t, is_root, outer))
        || failed (cut_loops (t, is_root, cuts))
        || failed (split_lanes (t, along, width)))
        return failure ();

    mark_small (t.func);

    return success ();
}
