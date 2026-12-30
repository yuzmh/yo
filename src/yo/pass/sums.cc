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

/* Let each vector of the loop ALONG have sums of its own, which are added
   at the end.  */
static LogicalResult
split_lanes (tiler_t &t, unsigned along, int64_t width)
{
    for (LinalgOp op : find_marked (t.func, is_core))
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

        if (failed (yo::cut_loops (t.b, op, options, false)))
            return failure ();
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
    cuts_t cuts = cut_singles (t.core, row);

    cuts.push_back ({ row, rows_at_once });

    choose_spread (t, cuts);

    if (failed (cut_loops (t, is_root, cuts))
        || failed (split_lanes (t, along, width)))
        return failure ();

    mark_small (t.func);

    return success ();
}
