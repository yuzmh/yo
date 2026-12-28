/* items.cc - Work items of a GPU.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   All parallel loops are distributed.  A work item runs one unit, whose
   number is the last argument but one of the step.  */

#include "ir/ir.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/itemtile.h"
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

/* Cut the loops of ROOT into tiles of SIZES, together with all that it
   reads from.  ORDER lists the dimensions from the outermost loop.  */
LogicalResult
cut (IRRewriter &b, LinalgOp root, ArrayRef<int64_t> sizes,
     ArrayRef<int64_t> order)
{
    scf::SCFTilingOptions options;

    options.setTileSizes (getAsIndexOpFoldResult (b.getContext (), sizes));
    options.setInterchange (order);

    return tile_together (b, root, options);
}

/* Cut the sums of each core into single steps, whose results are in
   registers.  */
LogicalResult
cut_sums (IRRewriter &b, func::FuncOp func)
{
    for (LinalgOp core :
         collect<LinalgOp> (func, [] (LinalgOp op)
                            { return bool (op->removeAttr (is_core)); }))
    {
        SmallVector<int64_t> sizes;

        for (utils::IteratorType kind : core.getIteratorTypesArray ())
            sizes.push_back (kind == utils::IteratorType::reduction);

        scf::SCFTilingOptions options;

        options.setTileSizes (getAsIndexOpFoldResult (b.getContext (), sizes));
        b.setInsertionPoint (core);
        auto done = scf::tileUsingSCF (
            b, cast<TilingInterface> (core.getOperation ()), options);

        if (failed (done))
            return failure ();

        b.replaceOp (core, done->replacements);
    }

    return success ();
}

/* Return how many of COUNT tiles, but at most MOST, lie next to each other
   in a group.  It is a power of two that leaves few items without work.  */
int64_t
get_items_in_row (int64_t count, int64_t most)
{
    int64_t n = most;

    while (n > 1 && (int64_t (llvm::alignTo (count, n)) - count) * 4 > count)
        n /= 2;

    return n;
}

/* A loop over tiles, and the number of the one that an item computes.  */
struct tile_loop
{
    int64_t size, count;

    /* The iterations of the loop that is cut.  */
    OpFoldResult length;
    Value start;

    /* Whether some items have no tile, or a smaller one.  */
    bool is_partial;

    /* Whether the last tile moves back to be whole, and so computes some
       results of its neighbor again.  */
    bool is_moved;
};

/* Names of the attributes with the number of the tile loop that a loop is,
   and of loops for a length that is shorter than a tile.  */
constexpr llvm::StringLiteral loop_number = "yo.loop";
constexpr llvm::StringLiteral is_short = "yo.short";

/* Return whether two items may compute the same result.  They may not if
   the step works in place, or adds to its result.  */
bool
can_repeat (func::FuncOp func)
{
    bool good = true;

    func.walk (
        [&] (LinalgOp op)
        {
            OpOperand *out = op.getDpsInitOperand (0);
            AffineMap map = op.getMatchingIndexingMap (out);

            if (isa<BlockArgument> (out->get ()))
                good &= !op.payloadUsesValueFromOperand (out);

            for (OpOperand *x : op.getDpsInputOperands ())
                good &= !isa<BlockArgument> (x->get ())
                        || op.getMatchingIndexingMap (x) != map;
        });

    return good;
}

/* Cuts the parallel loops of a step, so that each unit of work is one
   tile.  */
class item_cutter
{
  public:
    /* UNIT is the argument with the number of the unit.  */
    item_cutter (func::FuncOp func, LinalgOp root, Value unit)
        : func (func), root (root), unit (unit), b (func.getContext ()),
          loc (func.getLoc ())
    {
    }

    /* Cut the step for a GPU with CORES cores.  */
    LogicalResult run (int64_t cores);

  private:
    func::FuncOp func;
    LinalgOp root;
    Value unit;
    IRRewriter b;
    Location loc;

    item_tile tile;
    SmallVector<tile_loop> loops;

    /* The number of the tile loop over each dimension, or -1.  */
    SmallVector<int> numbers;

    int64_t place_tiles ();
    void split_ends ();
    void run_own_tile (scf::ForOp loop, const tile_loop &tile);
};

/* Compute from the number of the unit where its tile starts.  Return how
   many units there are, without dynamic lengths.  */
int64_t
item_cutter::place_tiles ()
{
    /* The number of a unit has these digits, the lowest first.  A group gets
       a rectangle of tiles, and each wave a part of a row, so that the items
       of a wave read from the same cache lines.  */
    SmallVector<std::pair<int, int64_t>> digits;
    SmallVector<int64_t> left;

    for (tile_loop &loop : loops)
        left.push_back (loop.count);

    if (tile.tall >= 0)
    {
        int wide = numbers[size_t (tile.wide)],
            tall = numbers[size_t (tile.tall)];

        int64_t row = get_items_in_row (left[size_t (wide)], tile.row);

        int64_t rows
            = get_items_in_row (left[size_t (tall)], yo_groupsize / row);

        for (auto [i, n] : { std::pair (wide, row), std::pair (tall, rows) })
        {
            tile_loop &loop = loops[size_t (i)];

            loop.is_partial |= loop.count % n != 0;
            digits.push_back ({ i, n });

            left[size_t (i)] = int64_t (llvm::divideCeil (loop.count, n));
        }
    }

    size_t num_inner = digits.size ();

    for (size_t i = loops.size (); i--;)
        digits.push_back ({ int (i), left[i] });

    b.setInsertionPointToStart (&func.getBody ().front ());
    int64_t units = 1;
    SmallVector<int64_t> weights, terms;

    for (tile_loop &loop : loops)
        weights.push_back (loop.size);

    /* What the digits so far count, as a number and as a value for the rest. */
    std::optional<Num> before;

    for (auto [position, digit] : llvm::enumerate (digits))
    {
        auto [i, n] = digit;
        Num v (b, unit);

        if (units > 1)
            v = v / units;

        if (before)
            v = v / *before;

        /* How many tiles or groups of them a dynamic length has.  */
        std::optional<Num> count;
        auto length = dyn_cast<Value> (loops[size_t (i)].length);

        if (position >= num_inner && length)
        {
            int64_t weight = weights[size_t (i)];

            count = (Num (b, length) + (weight - 1)) / weight;
            terms.append (
                { int64_t (cast<BlockArgument> (length).getArgNumber ()),
                  weight });

            n = 1;
        }

        if (position + 1 < digits.size ())
            v = v % (count ? *count : Num (n));

        v = v * weights[size_t (i)];
        Value &start = loops[size_t (i)].start;

        start = start ? Num (b, start) + v : v;
        weights[size_t (i)] *= n;
        units *= n;

        if (count)
            before = before ? *before * *count : *count;
    }

    if (func->hasAttr (mark::unit_terms))
        func->setAttr (mark::unit_terms, b.getDenseI64ArrayAttr (terms));

    return units;
}

/* Let all tiles have a known size, also those at the end.  */
void
item_cutter::split_ends ()
{
    /* Smaller tiles at the end get loops of their own, so that all have a
       known size.  Inner loops come first, as the others are copied with
       them.  */
    for (scf::ForOp loop :
         collect<scf::ForOp> (func, [] (scf::ForOp loop)
                              { return loop->hasAttr (loop_number); }))
    {
        const tile_loop &tile = loops[size_t (
            loop->getAttrOfType<IntegerAttr> (loop_number).getInt ())];

        scf::ForOp rest = peel_loop (b, loop);

        if (!rest || !tile.is_moved)
            continue;

        if (getConstantIntValue (tile.length))
        {
            b.replaceOp (rest, rest.getInitArgs ());
            continue;
        }

        /* Only one of both runs.  The one for short lengths comes first, so
           that it needs no registers while the other one runs.  */
        rest->setAttr (is_short, b.getUnitAttr ());
        SmallVector<Value> before (loop.getInitArgs ());
        b.replaceAllUsesWith (rest.getResults (), loop.getResults ());
        rest.getInitArgsMutable ().assign (before);
        rest->moveBefore (loop);
        loop.getInitArgsMutable ().assign (rest.getResults ());
    }
}

/* Let LOOP run its part of the tile of the unit, which is at most one
   iteration.  */
void
item_cutter::run_own_tile (scf::ForOp loop, const tile_loop &tile)
{
    b.setInsertionPoint (loop);
    Num first (b, tile.start), last = first + tile.size;
    const bool brief = bool (loop->removeAttr (is_short));

    if (tile.is_moved)
    {
        Num length (b, loc, tile.length), fits = length >= tile.size;

        if (brief)
        {
            last = select (fits, first, length);
        }
        else
        {
            Num runs = fits & (first < length);

            first = min (first, length - tile.size);
            last = select (runs, first + tile.size, first);
        }
    }
    else if (tile.is_partial)
    {
        auto begin = getConstantIntValue (loop.getLowerBound ());
        auto end = getConstantIntValue (loop.getUpperBound ());

        if (begin && end && *end - *begin <= tile.size)
            loop.getInductionVar ().replaceAllUsesWith (loop.getLowerBound ());

        first = max (first, { b, loop.getLowerBound () });

        last = min (last, { b, loop.getUpperBound () });
    }

    loop.setLowerBound (first);
    loop.setUpperBound (last);
}

LogicalResult
item_cutter::run (int64_t cores)
{
    SmallVector<int64_t> all = get_loop_sizes (root);
    SmallVector<OpFoldResult> lengths = find_loop_lengths (root);

    auto [parallel, reduced] = get_dims (root);
    SmallVector<int64_t> sizes (all.size (), 0), order;
    unsigned bits = get_bit_width (root.getDpsInits ()[0]);
    int column = get_last_dim (get_output_map (root));

    for (unsigned dim : parallel)
    {
        sizes[dim] = all[dim] > 1;
        order.push_back (dim);
    }

    for (unsigned dim : reduced)
        order.push_back (dim);

    if (llvm::none_of (sizes, [] (int64_t n) { return n; }))
        return set_units (func, 1), success ();

    /* An item writes whole bytes, or else one item writes all.  */
    bool single = false;

    if (bits < 8)
    {
        int64_t together = 8 / bits;

        single = column < 0 || !has_known_loops (root)
                 || !is_whole_bytes (root, together)
                 || all[size_t (column)] % together
                 || all[size_t (column)] == together;

        if (!single)
            sizes[size_t (column)] = together;
    }
    else
    {
        tile = find_tile (func, root, cores);
    }

    if (tile.tall >= 0)
    {
        sizes[size_t (tile.wide)] = tile.width;
        sizes[size_t (tile.tall)] = tile.height;

        if (LinalgOp core = find_core (func))
            core->setAttr (is_core, b.getUnitAttr ());
    }

    /* Without its length, a loop cannot be a part of the number of a unit.  */
    for (OpFoldResult length : lengths)
        single |= getConstantIntValue (length) == ShapedType::kDynamic;

    const bool can_move = tile.tall >= 0 && can_repeat (func);

    if (failed (cut (b, root, sizes, order)))
        return failure ();

    resolve_lengths (func);

    if (single)
        return set_units (func, 1), success ();

    /* The loops are in the order of Order.  */
    numbers.assign (all.size (), -1);

    for (int64_t dim : order)
    {
        int64_t size = sizes[size_t (dim)], length = all[size_t (dim)];

        if (!size)
            continue;

        numbers[size_t (dim)] = int (loops.size ());
        bool is_partial = length % size != 0
                          || !getConstantIntValue (lengths[size_t (dim)]);

        loops.push_back ({ size, int64_t (llvm::divideCeil (length, size)),
                           lengths[size_t (dim)], Value (), is_partial,
                           can_move && is_partial && size > 1 });
    }

    size_t next = 0;

    func.walk<WalkOrder::PreOrder> (
        [&] (scf::ForOp loop)
        {
            if (next < loops.size ())
                loop->setAttr (loop_number,
                               b.getI64IntegerAttr (int64_t (next++)));
        });

    int64_t units = place_tiles ();

    split_ends ();
    func.walk (
        [&] (scf::ForOp loop)
        {
            if (auto attr = dyn_cast_or_null<IntegerAttr> (
                    loop->removeAttr (loop_number)))
                run_own_tile (loop, loops[size_t (attr.getInt ())]);
        });

    set_units (func, units);

    if (tile.tall < 0)
        return success ();

    if (failed (clean_tiles (func)) || failed (cut_sums (b, func)))
        return failure ();

    mark_small (func);

    return success ();
}

/* Return how many updates of OP each item should do in memory of its
   group, or 0 if they should go to the result at once.  The items of a GPU
   wait for each other if they change the same element, and memory of a
   group is close.  */
int64_t
get_batch (ScatterOp op, int64_t cores)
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
    int64_t updates = 1;

    for (int64_t n : op.getSizes ())
        updates *= n;

    int64_t batch
        = std::max (16 * ty.getNumElements () / yo_groupsize, least_batch);

    return updates / (batch * yo_groupsize) >= 2 * cores ? batch : 0;
}

/* Choose the units of the step FUNC, and cut its loops to them.  */
LogicalResult
cut_step (func::FuncOp func, const yo_target_t &target)
{
    IRRewriter b (func.getContext ());
    unsigned count = func.getNumArguments ();
    Type idx = b.getIndexType ();
    Location loc = func.getLoc ();

    if (has_dynamic_lengths (func))
    {
        if (failed (func.insertArgument (count++, idx, {}, loc)))
            return failure ();

        func->setAttr (mark::unit_terms, b.getDenseI64ArrayAttr ({}));
    }

    if (failed (func.insertArguments ({ count, count }, { idx, idx },
                                      { {}, {} }, { loc, loc })))
        return failure ();

    LinalgOp root;

    func.walk ([&] (LinalgOp op) { root = op; });

    if (root)
        return item_cutter (func, root, func.getArgument (count))
            .run (std::max (target.cores, 1u));

    /* Each update is a unit.  */
    int64_t units = 1;
    SmallVector<int64_t> terms;

    func.walk (
        [&] (ScatterOp op)
        {
            for (OpFoldResult n : op.getMixedSizes ())
            {
                if (auto number = getConstantIntValue (n))
                    units *= *number;
                else
                    terms.append (
                        { int64_t (cast<BlockArgument> (cast<Value> (n))
                                       .getArgNumber ()),
                          1 });
            }
        });

    if (!terms.empty ())
        func->setAttr (mark::unit_terms, b.getDenseI64ArrayAttr (terms));

    func.walk (
        [&] (ScatterOp op)
        {
            if (int64_t batch = get_batch (op, target.cores))
            {
                func->setAttr (mark::batch, b.getI64IntegerAttr (batch));
                units = int64_t (llvm::divideCeil (units, batch * yo_groupsize))
                        * yo_groupsize;
            }
        });

    return set_units (func, units), success ();
}

}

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
