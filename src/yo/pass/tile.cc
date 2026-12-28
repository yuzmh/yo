/* tile.cc - Loops for a processor.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   There are these shapes of loops:

     - Products like that of matrices, see products.cc.
     - Sums that share what they read, see sums.cc.
     - A transposition goes through squares as large as a vector.
     - Loops that read or write single bits, next to larger elements, take a
       word of bits at once.
     - All others run element by element, and LLVM makes vectors of them.

   One of the parallel loops is distributed: the step only runs the units of
   work between its two last arguments.  */

#include "ir/ir.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "pass/num.h"
#include "pass/tiler.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/* The distributed loop.  */
static constexpr llvm::StringLiteral is_spread = "yo.spread";

cuts_t
yo::cut_singles (LinalgOp op, ArrayRef<int> skip)
{
    SmallVector<int64_t> sizes = get_loop_sizes (op);
    cuts_t cuts;

    for (int dim : get_dims (op).parallel)
    {
        if (sizes[dim] > 1 && !llvm::is_contained (skip, dim))
            cuts.push_back ({ dim, 1 });
    }

    return cuts;
}

/* Tell that a unit has GRAIN of the dynamic LENGTH.  Return false if that
   is not an argument.  */
static bool
set_open_units (tiler_t &t, Value length, int64_t grain)
{
    auto arg = dyn_cast_if_present<BlockArgument> (length);

    if (!arg || arg.getOwner () != &t.func.getBody ().front ())
        return false;

    t.func->setAttr (mark::unit_terms,
                     t.b.getDenseI64ArrayAttr ({ arg.getArgNumber (), grain }));

    return true;
}

/* Return the distance in elements between results of ROOT that are
   neighbors in the dimension DIM.  */
static int64_t
get_output_gap (LinalgOp root, int dim)
{
    Value out = root.getDpsInits ()[0];
    AffineMap map = get_output_map (root);
    unsigned at = map.getNumResults ();
    int64_t gap = 1;

    /* A part of a tensor has the distances of the whole.  */
    auto part = out.getDefiningOp<tensor::ExtractSliceOp> ();
    auto ty = cast<ShapedType> (part ? part.getSourceType () : out.getType ());

    llvm::SmallBitVector dropped
        = part ? part.getDroppedDims () : llvm::SmallBitVector (ty.getRank ());

    for (int i = ty.getRank (); i--;)
    {
        if (!dropped[i] && get_dim_of (map.getResult (--at)) == dim)
            return gap;

        gap *= get_likely_size (ty.getDimSize (i));
    }

    return 1;
}

void
yo::choose_spread (tiler_t &t, ArrayRef<cut_t> cuts)
{
    LinalgOp root = t.root;
    SmallVector<int64_t> sizes = get_loop_sizes (root);
    int64_t work = t.func->getAttrOfType<IntegerAttr> (mark::work).getInt ();
    int64_t most = 1;
    cut_t best;

    /* The first dimension with enough tiles, or else that with the most.  Units
       of outer ones write memory of their own.  */
    cuts_t inorder (cuts);

    llvm::sort (inorder, [] (cut_t a, cut_t b) { return a.dim < b.dim; });

    for (cut_t cut : inorder)
    {
        int64_t tiles = llvm::divideCeil (sizes[cut.dim], cut.size);

        if (tiles > most)
        {
            most = tiles;
            best = cut;
        }

        if (tiles >= 32)
            break;
    }

    if (most == 1)
        return;

    /* A hundred units are enough for a good balance, and short ones would
       cost more than their work.  */
    int64_t want = std::clamp<int64_t> (work / 500, 1, 96);
    int64_t gap = get_output_gap (root, best.dim), grain = best.size;
    bool is_open = is_dynamic (root, best.dim);

    if (!is_open)
        grain *= llvm::divideCeil (most, want);

    while (grain % 8 && !is_whole_bytes (root, grain * gap))
        grain *= 2;

    if (!is_whole_bytes (root, grain * gap))
        return;

    /* Units along a row begin at a cache line: their vectors do not cross
       lines, and two cores do not write the same one.  */
    int64_t line = 512 / get_bit_width (root.getDpsInits ()[0]);

    if (gap == 1 && (grain > line || is_open))
        grain = llvm::alignTo (grain, std::lcm (line, best.size));

    if (!is_open)
        set_units (t.func, llvm::divideCeil (sizes[best.dim], grain));
    else if (!set_open_units (
                 t, dyn_cast<Value> (find_loop_lengths (root)[best.dim]),
                 grain))
        return;

    t.spread = best.dim;
    t.grain = grain;
}

/* Cut the loops of OP as CUTS tell.  With FUSE, the operations that it
   reads from move into its loops.  */
static LogicalResult
tile (tiler_t &t, LinalgOp op, ArrayRef<cut_t> cuts, bool fuse)
{
    IRRewriter &b = t.b;

    SmallVector<OpFoldResult> sizes (op.getNumLoops (), b.getIndexAttr (0));
    SmallVector<int64_t> order;

    for (cut_t cut : cuts)
    {
        sizes[cut.dim] = b.getIndexAttr (cut.size);
        order.push_back (cut.dim);

        if (cut.dim == t.spread && t.stride)
            sizes[cut.dim] = t.stride;
    }

    for (int dim = 0; dim < int (sizes.size ()); dim++)
    {
        if (!llvm::is_contained (order, dim))
            order.push_back (dim);
    }

    scf::SCFTilingOptions options;
    SmallVector<LoopLikeOpInterface> loops;

    options.setTileSizes (sizes);
    options.setInterchange (order);

    if (fuse)
    {
        auto done = tile_together (b, op, options);

        if (failed (done))
            return failure ();

        loops = *done;
    }
    else
    {
        b.setInsertionPoint (op);
        auto done = scf::tileUsingSCF (
            b, cast<TilingInterface> (op.getOperation ()), options);

        if (failed (done))
            return failure ();

        b.replaceOp (op, done->replacements);
        loops = done->loops;
    }

    for (auto [loop, dim] : llvm::zip (loops, order))
    {
        if (dim == t.spread)
            loop->setAttr (is_spread, b.getUnitAttr ());
    }

    return success ();
}

LogicalResult
yo::cut_loops (tiler_t &t, StringRef mark, ArrayRef<cut_t> cuts, bool peel)
{
    if (cuts.empty ())
        return success ();

    auto all = collect<LinalgOp> (t.func, [&] (LinalgOp op)
                                  { return op->hasAttr (mark); });

    for (LinalgOp op : all)
    {
        if (failed (tile (t, op, cuts, mark == is_root)))
            return failure ();
    }

    return finish_loops (t, peel);
}

/* Give the last iterations of loops copies of their own, so that all tiles
   have a known size.  */
static void
peel_loops (tiler_t &t)
{
    /* Larger tiles may have any size, as they are cut again.  */
    constexpr int64_t most_open = 64;

    auto all = collect<scf::ForOp> (
        t.func,
        [] (scf::ForOp loop)
        {
            auto step = getConstantIntValue (loop.getStep ());

            /* Those that are limited to units begin and end between tiles.  */
            return getConstantIntValue (loop.getLowerBound ())
                   && (getConstantIntValue (loop.getUpperBound ())
                       || (step && *step > 1 && *step <= most_open));
        });

    for (scf::ForOp loop : all)
        peel_loop (t.b, loop);
}

LogicalResult
yo::finish_loops (tiler_t &t, bool peel)
{
    resolve_lengths (t.func);

    if (peel)
        peel_loops (t);

    t.func.walk (
        [&] (scf::ForOp loop)
        {
            if (!loop->removeAttr (is_spread))
                return;

            OpBuilder b (loop);
            Value from = loop.getLowerBound (), to = loop.getUpperBound ();
            auto start = getConstantIntValue (from),
                 end = getConstantIntValue (to);

            /* The index of a single iteration is known, but whether this call
               runs it is not.  */
            if (start && end
                && *end - *start <= *getConstantIntValue (loop.getStep ()))
                loop.getInductionVar ().replaceAllUsesWith (from);

            num_t unit = t.together ? num_t (b, t.together) * t.grain : t.grain;

            loop.setLowerBound (max ({ b, from }, num_t (b, t.lo) * unit));
            loop.setUpperBound (min ({ b, to }, num_t (b, t.hi) * unit));
            t.spread = -1;
        });

    return clean_tiles (t.func);
}

/* Return the dimension of the contiguous elements of an operand of ROOT if
   its rows become columns of the result, or -1.  */
static int
find_turned (LinalgOp root, int column)
{
    SmallVector<int64_t> sizes = get_loop_sizes (root);

    if (!is_plain (root) || column < 0 || sizes[column] < 8)
        return -1;

    int row = -1;

    for (OpOperand *x : root.getDpsInputOperands ())
    {
        AffineMap map = root.getMatchingIndexingMap (x);
        int last = get_last_dim (map);

        if (last >= 0 && last != column && has_dim (map, column)
            && sizes[last] >= 8)
            row = last;
    }

    return row;
}

/* Transpose in squares of ROW and COLUMN.  */
static LogicalResult
run_squares (tiler_t &t, int row, int column)
{
    SmallVector<int64_t> sizes = get_loop_sizes (t.root);
    cuts_t cuts = cut_singles (t.root, { row, column });

    int64_t line
        = 512 / std::max (get_bit_width (t.root.getDpsInits ()[0]), 8u);

    /* Squares of whole cache lines come first if the lines of a column do
       not stay in a cache: then each line is read once.  */
    if (line > 8 && sizes[row] >= 2 * line
        && sizes[column] * 64 > int64_t (t.target.l1))
    {
        cuts.append ({ { row, line }, { column, line } });

        choose_spread (t, cuts);

        /* Only the smaller squares need a known size.  */
        if (failed (cut_loops (t, is_root, cuts, false)))
            return failure ();

        cuts = { { row, 8 }, { column, 8 } };
    }
    else
    {
        cuts.append ({ { row, 8 }, { column, 8 } });

        choose_spread (t, cuts);
    }

    if (failed (cut_loops (t, is_root, cuts)))
        return failure ();

    mark_small (t.func);

    return success ();
}

/* Return how many elements to compute at once if the step computes
   contiguous bits from larger elements, or the other way round.  LLVM
   would join and split the bits one by one.  Return 0 for other steps.  */
static int64_t
find_bits (tiler_t &t)
{
    LinalgOp root = t.root;
    int last = int (root.getNumLoops ()) - 1;

    if (last < 0 || !has_plain_body (root) || has_dynamic_lengths (t.func))
        return 0;

    unsigned widest = 1;
    bool some = false;

    for (OpOperand &x : root->getOpOperands ())
    {
        AffineMap map = root.getMatchingIndexingMap (&x);
        unsigned bits = get_bit_width (x.get ());

        if (has_dim (map, last) && !is_dense_along (map, last))
            return 0;

        widest = std::max (widest, bits);

        if (bits >= 8)
            continue;

        /* Each row begins with a byte.  */
        auto ty = cast<ShapedType> (x.get ().getType ());

        if (bits != 1 || !isa<BlockArgument> (x.get ()) || !has_dim (map, last)
            || (ty.getRank () > 1 && ty.getShape ().back () % 8))
            return 0;

        some = true;
    }

    if (!some || widest < 8 || widest > 64)
        return 0;

    int64_t width = widest <= 32 ? 64 : 32;

    return get_loop_sizes (root)[last] >= width ? width : 0;
}

/* Compute WIDTH elements of a row at once.  */
static LogicalResult
run_bits (tiler_t &t, int64_t width)
{
    int last = t.root.getNumLoops () - 1;
    cuts_t cuts = cut_singles (t.root, last);

    cuts.push_back ({ last, width });

    choose_spread (t, cuts);

    if (failed (cut_loops (t, is_root, cuts)))
        return failure ();

    t.func.walk ([&] (LinalgOp op)
                 { op->setAttr (mark::small, t.b.getUnitAttr ()); });

    return success ();
}

/* Run element by element, or only the outer loops ROWS so.  */
static LogicalResult
run_elements (tiler_t &t, IntegerAttr rows)
{
    cuts_t cuts = cut_singles (t.root);

    if (rows)
        llvm::erase_if (cuts,
                        [&] (cut_t cut) { return cut.dim >= rows.getInt (); });

    choose_spread (t, cuts);

    return cut_loops (t, is_root, cuts);
}

/* Updates run one after another, unless each unit has its own part.  */
static void
set_update_units (tiler_t &t)
{
    t.func.walk (
        [&] (ScatterOp op)
        {
            if (!op.hasOwnRows ())
                return;

            if (int64_t parts = op.getSizes ()[0];
                !ShapedType::isDynamic (parts))
                set_units (t.func, parts);
            else
                set_open_units (t, op.getDynamic ()[0], 1);
        });

    t.func.walk ([&] (WordsOp op) { set_units (t.func, op.getNumParts ()); });
}

/* Cut the loops of the root of T in the shape that is best for it.  */
static LogicalResult
run_loops (tiler_t &t)
{
    if (auto rows = t.func->getAttrOfType<IntegerAttr> (mark::rows))
        return run_elements (t, rows);

    if (t.core)
    {
        split_panels (t);

        if (kernel_t k; find_kernel (t, k))
            return is_open (t, k) ? run_open_kernel (t, k) : run_kernel (t, k);

        if (int row = find_shared_row (t); row >= 0)
            return run_sums (t, row);

        return run_elements (t, {});
    }

    if (int64_t width = find_bits (t))
        return run_bits (t, width);

    int column = get_last_dim (get_output_map (t.root));

    if (int row = find_turned (t.root, column); row >= 0)
        return run_squares (t, row, column);

    return run_elements (t, {});
}

LogicalResult
yo::tile_loops (func::FuncOp func, const yo_target_t &target)
{
    if (!func->hasAttr (mark::step))
        return success ();

    tiler_t t = { func, target, IRRewriter (func.getContext ()) };
    IRRewriter &b = t.b;
    auto add = [&] ()
    {
        unsigned count = func.getNumArguments ();

        (void)func.insertArgument (count, b.getIndexType (), {},
                                   func.getLoc ());

        return func.getArgument (count);
    };

    if (has_dynamic_lengths (func))
    {
        t.together = add ();
        func->setAttr (mark::unit_terms, b.getDenseI64ArrayAttr ({}));
    }

    t.lo = add ();
    t.hi = add ();
    set_units (func, 1);

    func.walk (
        [&] (LinalgOp op)
        {
            t.root = op;

            if (op.getNumReductionLoops ())
                t.core = op;
        });

    if (!t.root)
    {
        set_update_units (t);

        return success ();
    }

    t.root->setAttr (is_root, b.getUnitAttr ());

    if (t.core)
        t.core->setAttr (is_core, b.getUnitAttr ());

    LogicalResult done = run_loops (t);

    func.walk (
        [] (LinalgOp op)
        {
            op->removeAttr (is_root);
            op->removeAttr (is_core);
        });

    return done;
}
