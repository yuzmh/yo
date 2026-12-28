/* itemtile.cc - What a work item computes.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "pass/itemtile.h"
#include "llvm/ADT/bit.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/* The items that run in step at least.  */
static constexpr int64_t wave_size = 32;

LinalgOp
yo::find_core (func::FuncOp func)
{
    LinalgOp core;
    bool good = true;

    func.walk (
        [&] (LinalgOp op)
        {
            if (!op.getNumReductionLoops ())
                return;

            good &= !core;
            core = op;
        });

    return good ? core : LinalgOp ();
}

/* Return the dimension of ROOT that stands for DIM of CORE, or -1.  */
static int
get_root_dim (LinalgOp root, LinalgOp core, unsigned dim)
{
    if (root == core)
        return int (dim);

    auto at = get_output_map (core).getResultPosition (
        getAffineDimExpr (dim, core.getContext ()));

    if (!at)
        return -1;

    for (OpOperand *x : root.getDpsInputOperands ())
    {
        if (x->get () == core->getResult (0))
            return get_dim_of (root.getMatchingIndexingMap (x).getResult (*at));
    }

    return -1;
}

item_tile
yo::find_tile (func::FuncOp func, LinalgOp root, int64_t cores)
{
    item_tile none, tile;
    LinalgOp core = find_core (func);
    bool good = true;

    func.walk (
        [&] (LinalgOp op)
        {
            if (isa<linalg::FillOp> (op))
                return;

            good &= is_plain (op) && op.getNumDpsInits () == 1
                    && (!op.getNumReductionLoops () || op == core)
                    && llvm::all_of (op.getIndexingMapsArray (),
                                     [] (AffineMap map)
                                     { return map.isProjectedPermutation (); });
        });

    if (!good)
        return none;

    SmallVector<int64_t> loops = get_loop_sizes (root);

    tile.wide = get_last_dim (get_output_map (root));

    if (tile.wide < 0)
        return none;

    if (!core)
    {
        /* The rows of an operand become columns.  */
        for (OpOperand *x : root.getDpsInputOperands ())
        {
            AffineMap map = root.getMatchingIndexingMap (x);
            int last = get_last_dim (map);

            if (last >= 0 && last != tile.wide && has_dim (map, tile.wide))
                tile.tall = last;
        }

        tile.width = 4;
        tile.height = 8;

        /* Two items, or few more, write a line of the cache together.  */
        constexpr int64_t row_bits = 512;

        tile.row = std::max<int64_t> (
            row_bits / (tile.width * get_bit_width (root.getDpsInits ()[0])),
            1);
    }
    else
    {
        if (llvm::any_of (core.getDpsInputs (), [] (Value v)
                          { return bool (v.getDefiningOp<LinalgOp> ()); }))
            return none;

        SmallVector<unsigned> parallel = get_dims (core).parallel;
        unsigned wide = 0;

        for (unsigned dim : parallel)
        {
            if (get_root_dim (root, core, dim) == tile.wide)
                wide = dim;
        }

        for (unsigned dim : parallel)
        {
            int out = get_root_dim (root, core, dim);

            if (out < 0)
                return none;

            bool shares
                = dim != wide
                  && llvm::any_of (core.getDpsInputOperands (),
                                   [&] (OpOperand *x)
                                   {
                                       AffineMap map
                                           = core.getMatchingIndexingMap (x);

                                       return has_dim (map, int (wide))
                                              && !has_dim (map, int (dim));
                                   });

            if (shares
                && (tile.tall < 0
                    || loops[size_t (out)] > loops[size_t (tile.tall)]))
                tile.tall = out;
        }

        if (tile.tall < 0)
            return none;

        /* Tiles save nothing if most of what they read is for one result only.
           Then the items of a wave are better off with neighbors.  */
        int64_t shared = 0, own = 0;

        for (OpOperand *x : core.getDpsInputOperands ())
        {
            AffineMap map = core.getMatchingIndexingMap (x);
            auto has = [&] (int dim)
            {
                return llvm::any_of (parallel,
                                     [&] (unsigned i)
                                     {
                                         return get_root_dim (root, core, i)
                                                    == dim
                                                && has_dim (map, int (i));
                                     });
            };

            (has (tile.wide) && has (tile.tall) ? own : shared)
                += get_likely_elements (
                    cast<ShapedType> (x->get ().getType ()));
        }

        if (own > shared)
            return none;

        /* The sums stay in registers of 32 bits, of which each item has 256.
           Larger tiles read less, as long as enough items are left to fill the
           units.  The largest ones only leave room for few items at once, and
           so need more to follow.  Tall tiles are best, since the items of a
           wave share what they read for each row.  */
        constexpr int64_t items_per_core = 512, large = 128, most_width = 8;

        /* Lengths that are not known may turn out to be short.  */
        const int64_t most = has_known_loops (core) ? large : 32;
        int64_t results = 1;

        for (unsigned dim : parallel)
            results *= get_loop_sizes (core)[dim];

        int64_t size = std::max (
            int64_t (get_bit_width (core.getDpsInits ()[0])) / 32, int64_t (1));

        for (;;)
        {
            int64_t sums = 2 * tile.width * tile.height;
            bool is_large = sums * size >= large;

            if (sums * size > most
                || results / sums < items_per_core * cores * (is_large ? 2 : 1))
                break;

            if (2 * tile.width <= tile.height && tile.width < most_width)
                tile.width *= 2;
            else
                tile.height *= 2;
        }

        tile.row = wave_size;
    }

    if (tile.tall < 0 || loops[size_t (tile.tall)] < 2
        || loops[size_t (tile.wide)] < 2)
        return none;

    auto limit = [&] (int64_t size, int dim)
    {
        return std::min (size,
                         int64_t (llvm::bit_floor (uint64_t (loops[dim]))));
    };

    tile.width = limit (tile.width, tile.wide);
    tile.height = limit (tile.height, tile.tall);

    return tile;
}
