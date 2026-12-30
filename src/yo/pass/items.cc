/* items.cc - Work items of a GPU.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   All parallel loops are distributed.  A work item runs one unit, whose
   number is the last argument but one of the step.  */

#include "ir/ir.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/num.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

using namespace mlir;

namespace yo
{

namespace
{

using linalg::LinalgOp;

/* The part of the result that one work item computes.  Dimensions are -1 if
   there are none.  Without a wide one, the item computes one element.  */
struct item_tile
{
    /* The dimension that is contiguous in the result.  */
    int wide = -1;
    int64_t width = 1;

    /* A dimension that shares what is read, or that is contiguous in an
       operand.  */
    int tall = -1;
    int64_t height = 1;

    /* The most items of a group that lie next to each other in a row.  */
    int64_t row = 1;
};

typedef struct item_tile item_tile_t;

/* A loop over the tiles of a dimension.  */
struct tile_loop
{
    int dim;
    int64_t size, count;

    /* The iterations of the loop that is cut.  */
    OpFoldResult length;

    /* Whether some items have no tile, or a smaller one.  */
    bool ispartial;

    /* Whether the last tile moves back to be whole, and so computes some
       results of its neighbor again.  */
    bool ismoved;

    /* Where the tile of the item starts.  */
    Value start = {};
};

typedef struct tile_loop tile_loop_t;

/* Names of the attributes with the number of the tile loop that a loop is,
   and of loops for a length that is shorter than a tile.  */
constexpr llvm::StringLiteral loop_number = "yo.loop";
constexpr llvm::StringLiteral short_loop = "yo.short";

/* Return the only operation of FUNC that reduces, or null.  */
LinalgOp
find_core (func::FuncOp func)
{
    auto all = collect<LinalgOp> (func, [] (LinalgOp op)
                                  { return op.getNumReductionLoops () > 0; });

    return all.size () == 1 ? all[0] : LinalgOp ();
}

/* Return the dimension of ROOT that stands for DIM of CORE, or -1.  */
int
get_root_dim (LinalgOp root, LinalgOp core, unsigned dim)
{
    if (root == core)
        return dim;

    auto at = get_output_map (core).getResultPosition (
        getAffineDimExpr (dim, core.getContext ()));

    for (OpOperand *x : root.getDpsInputOperands ())
    {
        if (at && x->get () == core->getResult (0))
            return get_dim_of (root.getMatchingIndexingMap (x).getResult (*at));
    }

    return -1;
}

/* Return whether the operations of FUNC can become vectors, and at most CORE
   reduces.  */
bool
has_plain_loops (func::FuncOp func, LinalgOp core)
{
    return collect<LinalgOp> (
               func,
               [&] (LinalgOp op)
               {
                   return !isa<linalg::FillOp> (op)
                          && (!can_be_vectors (op) || op.getNumDpsInits () != 1
                              || (op.getNumReductionLoops () && op != core)
                              || !llvm::all_of (
                                  op.getIndexingMapsArray (), [] (AffineMap map)
                                  { return map.isProjectedPermutation (); }));
               })
        .empty ();
}

/* Let the rows of an operand of ROOT become columns of TILE.  */
void
find_turned_tile (LinalgOp root, item_tile_t &tile)
{
    for (OpOperand *x : root.getDpsInputOperands ())
    {
        AffineMap map = root.getMatchingIndexingMap (x);
        int last = get_last_dim (map);

        if (last >= 0 && last != tile.wide && has_dim (map, tile.wide))
            tile.tall = last;
    }

    if (tile.tall < 0)
        return;

    /* Two items, or few more, write a line of the cache together.  */
    constexpr int64_t row_bits = 512;

    tile.width = 4;
    tile.height = 8;
    tile.row = std::max<int64_t> (
        row_bits / (tile.width * get_bit_width (root.getDpsInits ()[0])), 1);
}

/* Choose TILE so that an element that CORE reads serves several results.  */
void
find_sum_tile (LinalgOp root, LinalgOp core, const yo_target_t &target,
               item_tile_t &tile)
{
    SmallVector<int64_t> loops = get_loop_sizes (core);
    SmallVector<unsigned> parallel = get_dims (core).parallel;
    int wide = -1, tall = -1;

    for (unsigned dim : parallel)
    {
        int out = get_root_dim (root, core, dim);

        if (out < 0)
            return;

        if (out == tile.wide)
            wide = dim;
    }

    for (Value v : core.getDpsInputs ())
    {
        if (v.getDefiningOp<LinalgOp> ())
            return;
    }

    /* The longest dimension that shares an operand with neighbors in a row
       is best.  */
    for (unsigned dim : parallel)
    {
        for (OpOperand *x : core.getDpsInputOperands ())
        {
            AffineMap map = core.getMatchingIndexingMap (x);

            if (has_dim (map, wide) && !has_dim (map, dim)
                && (tall < 0 || loops[dim] > loops[tall]))
                tall = dim;
        }
    }

    if (tall < 0)
    {
        /* As many results as one instruction writes.  With more, the items of
           a wave would write to more lines of the cache at once.  */
        if (shares_reads (core, wide))
            tile.width = 4;

        return;
    }

    /* Tiles save nothing if most of what they read is for one result only.
       Then the items of a wave are better off with neighbors.  */
    int64_t shared = 0, own = 0;

    for (OpOperand *x : core.getDpsInputOperands ())
    {
        AffineMap map = core.getMatchingIndexingMap (x);

        int64_t count
            = get_likely_elements (cast<ShapedType> (x->get ().getType ()));

        (has_dim (map, wide) && has_dim (map, tall) ? own : shared) += count;
    }

    if (own > shared)
        return;

    /* Sums and terms stay in registers of 32 bits, of which each item has 256.
       Larger tiles read less, as long as enough items are left to fill the
       units.  The largest ones only leave room for few items at once, and
       so need more to follow, except on GPUs of NVIDIA, whose caches are
       smaller.  Tall tiles are best, since the items of a wave share what they
       read for each row.  */
    constexpr int64_t large = 128, most_width = 8;
    constexpr int64_t wave_size = 32;

    /* Lengths that are not known may turn out to be short.  All terms of short
       sums are in registers at once, which leaves less room.  */
    int64_t terms = count_iterations (loops, get_dims (core).reduced);
    const int64_t most = has_known_loops (core) && terms >= 32 ? large : 32;
    const int64_t items_per_core = is_nvidia (target) ? 96 : 512;
    const int64_t more = is_nvidia (target) ? 1 : 2;
    int64_t results = count_iterations (loops, parallel), size = 32;

    /* Terms are as wide as the widest number that they are made of.  */
    for (Value x : core->getOperands ())
        size = std::max<int64_t> (size, get_bit_width (x));

    for (;;)
    {
        int64_t sums = 2 * tile.width * tile.height;
        int64_t registers = sums * size / 32;
        int64_t items
            = items_per_core * target.cores * (registers >= large ? more : 1);

        if (registers > most || results / sums < items)
            break;

        if (2 * tile.width <= tile.height && tile.width < most_width)
            tile.width *= 2;
        else
            tile.height *= 2;
    }

    tile.tall = get_root_dim (root, core, tall);
    tile.row = wave_size;
}

/* Choose the tile of an item of the GPU TARGET.  */
item_tile_t
find_tile (func::FuncOp func, LinalgOp root, const yo_target_t &target)
{
    item_tile_t tile;
    LinalgOp core = find_core (func);

    tile.wide = get_last_dim (get_output_map (root));

    if (tile.wide < 0 || !has_plain_loops (func, core))
        return {};

    if (core)
        find_sum_tile (root, core, target, tile);
    else
        find_turned_tile (root, tile);

    SmallVector<int64_t> loops = get_loop_sizes (root);
    int64_t columns = loops[tile.wide];
    int64_t rows = tile.tall < 0 ? 1 : loops[tile.tall];

    if (columns < 2 || (tile.tall < 0 ? tile.width : rows) < 2)
        return {};

    while (tile.width > columns)
        tile.width /= 2;

    while (tile.height > rows)
        tile.height /= 2;

    return tile;
}

/* Cut the sums of each core into single steps, whose results are in
   registers.  */
LogicalResult
cut_sums (IRRewriter &b, func::FuncOp func)
{
    for (LinalgOp core : find_marked (func, is_core))
    {
        SmallVector<int64_t> sizes (core.getNumLoops (), 0);
        scf::SCFTilingOptions options;

        for (unsigned dim : get_dims (core).reduced)
            sizes[dim] = 1;

        options.setTileSizes (getAsIndexOpFoldResult (b.getContext (), sizes));
        core->removeAttr (is_core);

        if (failed (yo::cut_loops (b, core, options, false)))
            return failure ();
    }

    return success ();
}

/* Return whether two items may compute the same result.  They may not if
   the step works in place, or adds to its result.  */
bool
can_repeat (func::FuncOp func)
{
    bool isgood = true;

    func.walk (
        [&] (LinalgOp op)
        {
            OpOperand *out = op.getDpsInitOperand (0);
            AffineMap map = op.getMatchingIndexingMap (out);

            isgood &= !isa<BlockArgument> (out->get ())
                      || !op.payloadUsesValueFromOperand (out);

            for (OpOperand *x : op.getDpsInputOperands ())
                isgood &= !isa<BlockArgument> (x->get ())
                          || op.getMatchingIndexingMap (x) != map;
        });

    return isgood;
}

/* Return how many of COUNT tiles, but at most MOST, lie next to each other
   in a group.  It is a power of two that leaves few items without work.  */
int64_t
get_items_in_row (int64_t count, int64_t most)
{
    int64_t n = most;

    while (n > 1 && (llvm::divideCeilSigned (count, n) * n - count) * 4 > count)
        n /= 2;

    return n;
}

/* Compute from the number UNIT where its tile in all LOOPS starts.  Return
   how many units there are, without dynamic lengths.  */
int64_t
place_tiles (IRRewriter &b, func::FuncOp func, Value unit,
             const item_tile_t &tile, MutableArrayRef<tile_loop_t> loops)
{
    /* The number of a unit has these digits, the lowest first: a loop, and how
       many of its tiles there are, or groups of them.  A group gets a rectangle
       of tiles, and each wave a part of a row, so that the items of a wave
       read from the same cache lines.  */
    SmallVector<std::pair<size_t, int64_t>> digits;
    SmallVector<int64_t> left, weights;

    for (const tile_loop_t &loop : loops)
    {
        left.push_back (loop.count);
        weights.push_back (loop.size);
    }

    int64_t most = tile.row;

    for (int dim : { tile.wide, tile.tall })
    {
        for (auto [i, loop] : llvm::enumerate (loops))
        {
            if (loop.dim != dim)
                continue;

            int64_t n = get_items_in_row (loop.count, most);

            most = yo_groupsize / n;
            loop.ispartial |= loop.count % n != 0;
            digits.push_back ({ i, n });

            left[i] = llvm::divideCeilSigned (loop.count, n);
        }
    }

    size_t inner = digits.size ();

    for (size_t i = loops.size (); i-- > 0;)
        digits.push_back ({ i, left[i] });

    b.setInsertionPointToStart (&func.getBody ().front ());

    int64_t units = 1;
    SmallVector<int64_t> terms;

    num_t rest (b, unit);

    for (auto [position, digit] : llvm::enumerate (digits))
    {
        auto [i, n] = digit;
        Value &start = loops[i].start;
        auto length = dyn_cast<Value> (loops[i].length);
        num_t count = n;

        if (position >= inner && length)
        {
            count = (num_t (b, length) + (weights[i] - 1)) / weights[i];
            terms.append (
                { cast<BlockArgument> (length).getArgNumber (), weights[i] });

            n = 1;
        }

        num_t v = rest;

        if (position + 1 < digits.size ())
        {
            v = rest % count;
            rest = rest / count;
        }

        v = v * weights[i];
        start = start ? num_t (b, start) + v : v;
        weights[i] *= n;
        units *= n;
    }

    if (func->hasAttr (mark::unit_terms))
        set_list (func, mark::unit_terms, terms);

    return units;
}

/* Return the tile loop of LOOPS that LOOP is, or null.  */
const tile_loop_t *
find_tile_loop (scf::ForOp loop, ArrayRef<tile_loop_t> loops)
{
    int64_t number = get_number (loop, loop_number, -1);

    return number < 0 ? nullptr : &loops[number];
}

/* Smaller tiles at the end get loops of their own, so that all have a known
   size.  */
void
split_ends (IRRewriter &b, func::FuncOp func, ArrayRef<tile_loop_t> loops)
{
    /* Inner loops come first, as the others are copied with them.  */
    for (auto loop : collect<scf::ForOp> (func))
    {
        const tile_loop_t *tile = find_tile_loop (loop, loops);
        scf::ForOp rest = tile ? peel_loop (b, loop) : scf::ForOp ();

        if (!rest || !tile->ismoved)
            continue;

        if (getConstantIntValue (tile->length))
        {
            b.replaceOp (rest, rest.getInitArgs ());
            continue;
        }

        /* Only one of both runs.  The one for short lengths comes first, so
           that it needs no registers while the other one runs.  */
        rest->setAttr (short_loop, b.getUnitAttr ());
        SmallVector<Value> before (loop.getInitArgs ());
        b.replaceAllUsesWith (rest.getResults (), loop.getResults ());
        rest.getInitArgsMutable ().assign (before);
        rest->moveBefore (loop);
        loop.getInitArgsMutable ().assign (rest.getResults ());
    }
}

/* Let LOOP run its part of the TILE of the unit, which is at most one
   iteration.  */
void
run_own_tile (IRRewriter &b, scf::ForOp loop, const tile_loop_t &tile)
{
    b.setInsertionPoint (loop);
    num_t first (b, tile.start), last = first + tile.size;

    if (tile.ismoved)
    {
        num_t length (b, loop.getLoc (), tile.length);
        num_t fits = length >= tile.size;

        if (loop->hasAttr (short_loop))
        {
            last = select (fits, first, length);
        }
        else
        {
            num_t runs = fits & (first < length);

            first = min (first, length - tile.size);
            last = select (runs, first + tile.size, first);
        }
    }
    else if (tile.ispartial)
    {
        num_t begin (b, loop.getLowerBound ()), end (b, loop.getUpperBound ());
        auto trips = loop.getStaticTripCount ();

        if (trips && trips->ule (1))
            loop.getInductionVar ().replaceAllUsesWith (begin);

        first = max (first, begin);
        last = min (last, end);
    }

    loop.setLowerBound (first);
    loop.setUpperBound (last);
    loop->removeAttr (loop_number);
    loop->removeAttr (short_loop);
}

/* Return whether the first dimension of WHOLE is that of a tensor in
   another shape, which has the dimensions GROUPS for each of its own.  The
   others of the first group have one element then.  */
bool
keeps_rows (RankedTensorType whole, ArrayRef<ReassociationIndices> groups)
{
    return !groups.empty ()
           && llvm::all_of (ArrayRef (groups[0]).drop_front (),
                            [&] (int64_t dim)
                            { return whole.getDimSize (dim) == 1; });
}

/* Return whether all operations of FUNC only use the elements of the tensor V
   that are in their own row, which is the index of the first loop.  */
bool
is_in_row (Value v)
{
    return llvm::all_of (
        v.getUses (),
        [] (OpOperand &use)
        {
            Operation *op = use.getOwner ();

            if (auto expand = dyn_cast<tensor::ExpandShapeOp> (op))
                return keeps_rows (expand.getResultType (),
                                   expand.getReassociationIndices ())
                       && is_in_row (expand);

            if (auto collapse = dyn_cast<tensor::CollapseShapeOp> (op))
                return keeps_rows (collapse.getSrcType (),
                                   collapse.getReassociationIndices ())
                       && is_in_row (collapse);

            /* Only dimensions with one element go away.  */
            if (auto part = dyn_cast<tensor::ExtractSliceOp> (op))
                return part.getSourceType ().getNumElements ()
                           == part.getType ().getNumElements ()
                       && !part.getDroppedDims ()[0] && is_in_row (part);

            auto nest = dyn_cast<LinalgOp> (op);

            if (!nest)
                return isa<func::ReturnOp> (op);

            AffineMap map = nest.getMatchingIndexingMap (&use);

            return map.getNumResults () && get_dim_of (map.getResult (0)) == 0;
        });
}

/* Note at FUNC, whose operations are LOOPS, which arguments a unit only uses in
   its own row, if all operations have the same rows.  */
void
note_rows (func::FuncOp func, ArrayRef<LinalgOp> loops)
{
    SmallVector<int64_t> own;

    for (LinalgOp op : loops)
    {
        AffineMap map = get_output_map (op);

        if (op->getNumResults () != 1 || !map.getNumResults ()
            || get_dim_of (map.getResult (0)) != 0
            || !is_in_row (op->getResult (0)))
            return;
    }

    for (BlockArgument arg : func.getArguments ())
    {
        if (isa<RankedTensorType> (arg.getType ()) && is_in_row (arg))
            own.push_back (arg.getArgNumber ());
    }

    set_list (func, mark::own_rows, own);
}

/* Cut the parallel loops of ROOT in the step FUNC, so that each UNIT of work
   is one tile, for the GPU TARGET.  */
LogicalResult
cut_root (func::FuncOp func, LinalgOp root, Value unit,
          const yo_target_t &target)
{
    IRRewriter b (func.getContext ());
    SmallVector<int64_t> all = get_loop_sizes (root);
    SmallVector<OpFoldResult> lengths = find_loop_lengths (root);

    auto [parallel, reduced] = get_dims (root);
    SmallVector<int64_t> sizes (all.size (), 0);
    SmallVector<int64_t> order (ArrayRef<unsigned>{ parallel });

    llvm::append_range (order, reduced);

    for (unsigned dim : parallel)
        sizes[dim] = all[dim] > 1;

    set_number (func, mark::units, 1);

    if (llvm::all_of (sizes, [] (int64_t n) { return n == 0; }))
        return success ();

    /* Without its length, a loop cannot be a part of the number of a unit.  */
    bool issingle = llvm::any_of (
        lengths, [] (OpFoldResult n)
        { return getConstantIntValue (n) == ShapedType::kDynamic; });

    unsigned bits = get_bit_width (root.getDpsInits ()[0]);
    item_tile_t tile;

    if (bits < 8)
    {
        /* An item writes whole bytes, or else one item writes all.  */
        int column = get_last_dim (get_output_map (root));
        int64_t parts = 8 / bits;

        if (column < 0 || !has_known_loops (root)
            || !is_whole_bytes (root, parts) || all[column] % parts
            || all[column] == parts)
            issingle = true;
        else
            sizes[column] = parts;
    }
    else
    {
        tile = find_tile (func, root, target);
    }

    if (tile.wide >= 0)
    {
        sizes[tile.wide] = tile.width;

        if (tile.tall >= 0)
            sizes[tile.tall] = tile.height;

        if (LinalgOp core = find_core (func))
            core->setAttr (is_core, b.getUnitAttr ());
    }

    const bool can_move = tile.wide >= 0 && can_repeat (func);
    scf::SCFTilingOptions options;

    options.setTileSizes (getAsIndexOpFoldResult (b.getContext (), sizes));
    options.setInterchange (order);

    auto cut = yo::cut_loops (b, root, options, true);

    if (failed (cut))
        return failure ();

    resolve_lengths (func);

    if (issingle)
        return success ();

    SmallVector<tile_loop_t> loops;

    for (int64_t dim : order)
    {
        int64_t size = sizes[dim];

        if (!size)
            continue;

        bool ispartial = all[dim] % size || !getConstantIntValue (lengths[dim]);

        set_number ((*cut)[loops.size ()], loop_number, loops.size ());

        loops.push_back (
            { int (dim), size, llvm::divideCeilSigned (all[dim], size),
              lengths[dim], ispartial, can_move && ispartial && size > 1 });
    }

    int64_t units = place_tiles (b, func, unit, tile, loops);

    set_number (func, mark::units, units);

    /* The first loop has the highest digit of the number of a unit.  */
    if (order[0] == 0 && sizes[0] == 1 && tile.wide && tile.tall)
        set_number (func, mark::row_units, units / loops[0].count);

    split_ends (b, func, loops);

    for (auto loop : collect<scf::ForOp> (func))
    {
        if (const tile_loop_t *own = find_tile_loop (loop, loops))
            run_own_tile (b, loop, *own);
    }

    if (tile.wide < 0)
        return success ();

    if (failed (clean_tiles (func)) || failed (cut_sums (b, func)))
        return failure ();

    mark_small (func);

    return success ();
}

/* Return how many updates of OP each item should do in memory of its
   group, or 0 if they should go to the result at once.  The items of a GPU
   wait for each other if they change the same element, and memory of a
   group is close.  UPDATES is the number of all.  */
int64_t
get_batch (ScatterOp op, int64_t updates, int64_t cores)
{
    constexpr int64_t most_bytes = 16 << 10, least_batch = 16;
    auto ty = cast<ShapedType> (op.getDest ().getType ());
    unsigned bits = ty.getElementTypeBitWidth ();

    if (!op.getKind () || *op.getKind () == ReductionKind::Mul
        || !ty.hasStaticShape () || !op.getDynamic ().empty ()
        || (bits != 32 && bits != 64)
        || bits != op.getType ().getIntOrFloatBitWidth ()
        || ty.getNumElements () * bits / 8 > most_bytes)
        return 0;

    /* Each element of the copy has to stand for a few updates.  */
    int64_t batch
        = std::max (16 * ty.getNumElements () / yo_groupsize, least_batch);

    return updates / (batch * yo_groupsize) >= 2 * cores ? batch : 0;
}

/* Let each update of OP be a unit of the step FUNC, or a few of them.  */
void
cut_updates (func::FuncOp func, ScatterOp op, int64_t cores)
{
    int64_t units = 1;
    SmallVector<int64_t> terms;

    for (OpFoldResult n : op.getMixedSizes ())
    {
        if (auto number = getConstantIntValue (n))
            units *= *number;
        else
            terms.append (
                { cast<BlockArgument> (cast<Value> (n)).getArgNumber (), 1 });
    }

    if (!terms.empty ())
        set_list (func, mark::unit_terms, terms);

    if (int64_t batch = get_batch (op, units, cores))
    {
        set_number (func, mark::batch, batch);
        units = llvm::divideCeilSigned (units, batch * yo_groupsize)
                * yo_groupsize;
    }

    set_number (func, mark::units, units);
}

/* Choose the units of the step FUNC, and cut its loops to them.  */
LogicalResult
cut_step (func::FuncOp func, const yo_target_t &target)
{
    bool isdynamic = has_dynamic_lengths (func);

    /* The numbers of units come last, after how many there are.  */
    if (isdynamic)
    {
        add_number (func);
        set_list (func, mark::unit_terms, {});
    }

    Value unit = add_number (func);

    add_number (func);

    auto loops = collect<LinalgOp> (func);

    if (!loops.empty ())
    {
        if (!isdynamic)
            note_rows (func, loops);

        return cut_root (func, loops.back (), unit, target);
    }

    set_number (func, mark::units, 1);

    func.walk ([&] (WordsOp op)
               { set_number (func, mark::units, op.getNumParts ()); });

    for (auto op : collect<ScatterOp> (func))
        cut_updates (func, op, target.cores);

    return success ();
}

}

/* Cut the step FUNC into units for the work items of TARGET.  This fails if
   MLIR cannot cut the loops.  */
LogicalResult
distribute_items (func::FuncOp func, const yo_target_t &target)
{
    if (!func->hasAttr (mark::step))
        return success ();

    if (failed (cut_step (func, target)))
        return failure ();

    /* An item only needs its own part of a temporary tensor.  */
    RewritePatternSet set (func.getContext ());
    tensor::populateFoldTensorEmptyPatterns (set);

    return applyPatternsGreedily (func, std::move (set));
}

}
