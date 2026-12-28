/* tile.cc - Loops for a processor.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   There are these shapes of loops:

     - Products like that of matrices, see TileProducts.cpp.
     - Sums that share what they read, see TileSums.cpp.
     - A transposition goes through squares as large as a vector.
     - Loops that read or write single bits, next to larger elements, take a
       word of bits at once.
     - All others run element by element, and LLVM makes vectors of them.

   One of the parallel loops is distributed: the step only runs the units of
   work between its two last arguments.  */

#include "ir/ir.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "pass/num.h"
#include "pass/tiler.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/* The distributed loop, and one that is already limited to units.  */
static constexpr llvm::StringLiteral is_spread = "yo.spread";
static constexpr llvm::StringLiteral is_cut = "yo.done";

/* Return whether the step reads the rows of a tensor for the columns of
   its result.  */
bool
tiler::is_transposed (int &row, int &column)
{
    if (core || !is_plain (root)
        || func.getBody ().front ().getOperations ().size () > 6)
        return false;

    column = get_last_dim (get_output_map (root));
    row = -1;

    for (OpOperand *x : root.getDpsInputOperands ())
    {
        AffineMap map = root.getMatchingIndexingMap (x);
        int last = get_last_dim (map);

        if (last >= 0 && last != column && has_dim (map, column))
            row = last;
    }

    loop_nest loops (root);

    return row >= 0 && column >= 0 && loops.sizes[size_t (row)] >= 8
           && loops.sizes[size_t (column)] >= 8;
}

/* Tell that a unit has Grain of the dynamic LENGTH.  Return false if that
   is not an argument.  */
bool
tiler::set_open_units (Value length)
{
    auto arg = dyn_cast<BlockArgument> (length);

    if (!arg || arg.getOwner () != &func.getBody ().front ())
        return false;

    set_units (func, 1);
    func->setAttr (
        mark::unit_terms,
        b.getDenseI64ArrayAttr ({ int64_t (arg.getArgNumber ()), grain }));

    return true;
}

/* Return the distance in elements between results that are neighbors in
   the dimension DIM.  */
int64_t
tiler::get_output_gap (int dim)
{
    Value out = root.getDpsInits ()[0];
    AffineMap map = get_output_map (root);
    ArrayRef<int64_t> shape = cast<ShapedType> (out.getType ()).getShape ();
    int64_t gap = 1;

    /* A part of a tensor has the distances of the whole.  */
    if (auto part = out.getDefiningOp<tensor::ExtractSliceOp> ())
    {
        llvm::SmallBitVector dropped = part.getDroppedDims ();
        ArrayRef<int64_t> whole = part.getSourceType ().getShape ();
        SmallVector<int64_t> gaps;

        for (size_t i = whole.size (); i--;)
        {
            if (!dropped[unsigned (i)])
                gaps.insert (gaps.begin (), gap);

            gap *= get_likely_size (whole[i]);
        }

        for (auto [i, expr] : llvm::enumerate (map.getResults ()))
        {
            if (get_dim_of (expr) == dim)
                return gaps[i];
        }

        return 1;
    }

    for (size_t i = shape.size (); i--;)
    {
        if (get_dim_of (map.getResult (unsigned (i))) == dim)
            return gap;

        gap *= get_likely_size (shape[i]);
    }

    return 1;
}

/* Choose the distributed loop for tiles of SIZES, and the units of work.  */
void
tiler::choose_spread (ArrayRef<int64_t> sizes)
{
    loop_nest loops (root);
    int64_t work = func->getAttrOfType<IntegerAttr> (mark::work).getInt ();
    int64_t most = 0;

    /* The first loop with enough tiles, or else that with the most.  */
    for (unsigned dim : loops.parallel)
    {
        if (!sizes[dim])
            continue;

        int64_t tiles = llvm::divideCeil (loops.sizes[dim], sizes[dim]);

        if (tiles > most)
        {
            most = tiles;
            spread = int (dim);
        }

        if (tiles >= 32)
            break;
    }

    if (most < 2)
    {
        spread = -1;

        return set_units (func, 1);
    }

    /* A hundred units are enough for a good balance, and short ones would
       cost more than their work.  */
    int64_t size = loops.sizes[size_t (spread)];
    int64_t want = std::clamp<int64_t> (work / 500, 1, 96);
    bool is_open = is_dynamic (root, spread);

    grain = (is_open ? 1 : llvm::divideCeil (most, want))
            * sizes[size_t (spread)];

    for (int i = 0;
         i < 3 && !is_whole_bytes (root, grain * get_output_gap (spread)); i++)
        grain *= 2;

    if (!is_whole_bytes (root, grain * get_output_gap (spread)))
    {
        if (is_open)
        {
            spread = -1;

            return set_units (func, 1);
        }

        grain = llvm::alignTo (size, sizes[size_t (spread)]);
    }

    /* Units along a row begin at a cache line: their vectors do not cross
       lines, and two cores do not write the same one.  */
    unsigned bits = get_bit_width (root.getDpsInits ()[0]);
    int64_t line = bits ? 512 / bits : 1;

    if (get_output_gap (spread) == 1 && (grain > line || is_open))
        grain = llvm::alignTo (grain, std::lcm (line, sizes[size_t (spread)]));

    if (!is_open)
        return set_units (func, int64_t (llvm::divideCeil (size, grain)));

    auto length = dyn_cast<Value> (find_loop_lengths (root)[size_t (spread)]);

    if (!length || !set_open_units (length))
    {
        spread = -1;
        set_units (func, 1);
    }
}

/* Cut the loops of OP into tiles of SIZES, where 0 keeps a loop.  ORDER
   lists the dimensions from the outermost loop.  With FUSE, the operations
   that OP reads from move into its loops.  */
LogicalResult
tiler::tile (LinalgOp op, ArrayRef<OpFoldResult> sizes, ArrayRef<int64_t> order,
             bool fuse)
{
    scf::SCFTilingOptions options;

    options.setTileSizes (sizes);
    options.setInterchange (order);

    SmallVector<LoopLikeOpInterface> loops;

    if (fuse)
    {
        auto done = tile_together (b, op, options);

        if (failed (done))
            return failure ();

        loops = std::move (*done);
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

    /* The loops are in the order of Order, without those that stay.  */
    size_t next = 0;

    for (int64_t dim : order)
    {
        if (isConstantIntValue (sizes[size_t (dim)], 0)
            || next == loops.size ())
            continue;

        if (dim == spread)
            loops[next]->setAttr (is_spread, b.getUnitAttr ());

        next++;
    }

    return success ();
}

/* Do the same for all operations with the attribute MARK.  */
LogicalResult
tiler::tile_all (StringRef mark, ArrayRef<int64_t> sizes,
                 ArrayRef<int64_t> order, bool fuse)
{
    auto all = collect<LinalgOp> (func, [&] (LinalgOp op)
                                  { return op->hasAttr (mark); });

    for (LinalgOp op : all)
    {
        if (failed (tile (op, getAsIndexOpFoldResult (b.getContext (), sizes),
                          order, fuse)))
            return failure ();
    }

    return success ();
}

/* Give the last iteration of loops a copy of its own if it is smaller, so
   that all tiles have a known size.  */
LogicalResult
tiler::peel_all ()
{
    SmallVector<scf::ForOp> all;

    /* The distributed loop is already cut, and begins and ends between
       tiles.  */
    resolve_lengths (func);
    func.walk (
        [&] (scf::ForOp loop)
        {
            if (loop->hasAttr (is_cut)
                || !getConstantIntValue (loop.getLowerBound ()))
                return;

            /* Larger tiles may have any size, as they are cut again.  */
            constexpr int64_t most_open = 64;
            auto step = getConstantIntValue (loop.getStep ());

            if (getConstantIntValue (loop.getUpperBound ())
                || (step && *step > 1 && *step <= most_open))
                all.push_back (loop);
        });

    for (scf::ForOp loop : all)
        peel_loop (b, loop);

    cut_spread ();

    return clean_tiles (func);
}

/* Limit the distributed loops to the units of this call.  */
void
tiler::cut_spread ()
{
    func.walk (
        [&] (scf::ForOp loop)
        {
            if (!loop->removeAttr (is_spread))
                return;

            b.setInsertionPoint (loop);

            /* The index of a single iteration is known, but whether this call
               runs it is not.  */
            auto start = getConstantIntValue (loop.getLowerBound ());
            auto end = getConstantIntValue (loop.getUpperBound ());

            if (start && end
                && *end - *start <= *getConstantIntValue (loop.getStep ()))
                loop.getInductionVar ().replaceAllUsesWith (
                    loop.getLowerBound ());

            loop->setAttr (is_cut, b.getUnitAttr ());
            Num unit = together ? Num (b, together) * grain : Num (grain);

            loop.setLowerBound (
                max ({ b, loop.getLowerBound () }, Num (b, lo) * unit));

            loop.setUpperBound (
                min ({ b, loop.getUpperBound () }, Num (b, hi) * unit));
        });
}

LogicalResult
tiler::run_squares (int row, int column)
{
    loop_nest loops (root);
    SmallVector<int64_t> sizes = loops.get_singles (), order;

    for (unsigned dim : loops.parallel)
    {
        if (int (dim) != row && int (dim) != column)
            order.push_back (dim);
    }

    order.push_back (row);
    order.push_back (column);

    /* Squares of whole cache lines come first if the lines of a column do
       not stay in a cache: then each line is read once.  */
    int64_t line = 512 / std::max (get_bit_width (root.getDpsInits ()[0]), 8u);

    if (line > 8 && loops.sizes[size_t (row)] >= 2 * line
        && loops.sizes[size_t (column)] * 64 > int64_t (target.l1))
    {
        sizes[size_t (row)] = sizes[size_t (column)] = line;
        choose_spread (sizes);

        if (failed (tile_all (is_root, sizes, order, false)))
            return failure ();

        /* Only the smaller squares need a known size.  */
        resolve_lengths (func);
        cut_spread ();

        if (failed (clean_tiles (func)))
            return failure ();

        spread = -1;
        llvm::fill (sizes, 0);
    }

    sizes[size_t (row)] = sizes[size_t (column)] = 8;

    if (!func->hasAttr (mark::units))
        choose_spread (sizes);

    if (failed (tile_all (is_root, sizes, order, false))
        || failed (peel_all ()))
        return failure ();

    mark_small (func);

    return success ();
}

/* Return how many elements to compute at once if the step computes
   contiguous bits from larger elements, or the other way round.  LLVM
   would join and split the bits one by one.  Return 0 for other steps.  */
int64_t
tiler::find_bits ()
{
    auto op = dyn_cast<linalg::GenericOp> (root.getOperation ());

    if (!op || core || op.getNumDpsInits () != 1 || !op.getNumLoops ()
        || has_dynamic_lengths (func))
        return 0;

    for (Operation &x : *op.getBlock ())
    {
        if (isa<tensor::ExtractOp, linalg::IndexOp> (x)
            || isa<math::MathDialect> (x.getDialect ()))
            return 0;
    }

    int last = int (op.getNumLoops ()) - 1;
    unsigned widest = 1;
    bool some = false;

    for (OpOperand &x : op->getOpOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (&x);
        unsigned bits = get_bit_width (x.get ());

        if (has_dim (map, last) && !is_dense_along (map, last))
            return 0;

        widest = std::max (widest, bits);

        if (bits >= 8)
            continue;

        /* Each row begins with a byte.  */
        auto ty = dyn_cast<RankedTensorType> (x.get ().getType ());

        if (bits != 1 || !ty || !isa<BlockArgument> (x.get ())
            || !has_dim (map, last)
            || (ty.getRank () > 1 && ty.getShape ().back () % 8 != 0))
            return 0;

        some = true;
    }

    int64_t width = widest <= 32 ? 64 : 32;

    return some && widest >= 8 && widest <= 64
                   && op.getStaticLoopRanges ()[size_t (last)] >= width
               ? width
               : 0;
}

LogicalResult
tiler::run_bits (int64_t width)
{
    loop_nest loops (root);
    SmallVector<int64_t> sizes = loops.get_singles (),
                         order = loops.get_order ();

    sizes.back () = width;

    choose_spread (sizes);

    if (failed (tile_all (is_root, sizes, order, false))
        || failed (peel_all ()))
        return failure ();

    func.walk ([&] (LinalgOp op)
               { op->setAttr (mark::small, b.getUnitAttr ()); });

    return success ();
}

/* Run element by element.  */
LogicalResult
tiler::run_elements ()
{
    loop_nest loops (root);
    SmallVector<int64_t> sizes = loops.get_singles (),
                         order = loops.get_order ();

    choose_spread (sizes);

    if (llvm::all_of (sizes, [] (int64_t n) { return n == 0; }))
        return success ();

    if (failed (tile_all (is_root, sizes, order, true)))
        return failure ();

    cut_spread ();

    return clean_tiles (func);
}

/* Run all operations for one row after another.  */
LogicalResult
tiler::run_rows (unsigned rows)
{
    loop_nest loops (root);
    SmallVector<int64_t> sizes (loops.sizes.size (), 0);

    for (unsigned dim = 0; dim < rows; ++dim)
        sizes[dim] = loops.sizes[dim] > 1;

    choose_spread (sizes);

    if (failed (tile_all (
            is_root, sizes,
            llvm::to_vector (llvm::seq<int64_t> (0, sizes.size ())), true)))
        return failure ();

    cut_spread ();

    return clean_tiles (func);
}

LogicalResult
tiler::run ()
{
    Location loc = func.getLoc ();
    unsigned count = func.getNumArguments ();
    Type idx = b.getIndexType ();

    if (has_dynamic_lengths (func))
    {
        if (failed (func.insertArgument (count, idx, {}, loc)))
            return failure ();

        together = func.getArgument (count++);
        func->setAttr (mark::unit_terms, b.getDenseI64ArrayAttr ({}));
    }

    if (failed (func.insertArguments ({ count, count }, { idx, idx },
                                      { {}, {} }, { loc, loc })))
        return failure ();

    lo = func.getArgument (count);
    hi = func.getArgument (count + 1);

    func.walk (
        [&] (LinalgOp op)
        {
            root = op;

            if (op.getNumReductionLoops ())
                core = op;
        });

    /* Updates run one after another, unless each unit has its own part.  */
    if (!root)
    {
        int64_t units = 1;

        func.walk (
            [&] (ScatterOp op)
            {
                if (op.hasOwnRows ())
                    units = op.getSizes ()[0];

                if (ShapedType::isDynamic (units))
                    set_open_units (op.getDynamic ()[0]);
            });

        func.walk ([&] (WordsOp op) { units = op.getNumParts (); });

        if (!ShapedType::isDynamic (units))
            set_units (func, units);

        return success ();
    }

    root->setAttr (is_root, b.getUnitAttr ());

    if (core)
        core->setAttr (is_core, b.getUnitAttr ());

    int row, column;
    LogicalResult done = core ? split_panels () : success ();

    if (auto rows = func->getAttrOfType<IntegerAttr> (mark::rows))
        done = run_rows (unsigned (rows.getInt ()));
    else if (auto micro = find_kernel ())
        done
            = is_open (*micro) ? run_open_kernel (*micro) : run_kernel (*micro);
    else if (int shared = find_shared_row (); shared >= 0)
        done = run_sums (unsigned (shared));
    else if (int64_t width = find_bits ())
        done = run_bits (width);
    else if (is_transposed (row, column))
        done = run_squares (row, column);
    else
        done = run_elements ();

    func.walk (
        [&] (LinalgOp op)
        {
            op->removeAttr (is_root);
            op->removeAttr (is_core);
        });

    return done;
}

LogicalResult
yo::tile_loops (func::FuncOp func, const yo_target_t &target)
{
    return success (!func->hasAttr (mark::step)
                    || succeeded (tiler (func, target).run ()));
}
