/* split.cc - Pieces of long sums.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A sum with few results would keep one thread busy, and one item of a GPU.
   It is cut into pieces, which are added at the end.  The length may be
   dynamic.

   A sum over all pairs of two operands reads both again and again.  It becomes
   a product with a result for each pair, which is fast, and a sum of these.
   And a sum over neighboring axes becomes one over a single, longer axis.  */

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

using namespace mlir;

namespace yo
{

namespace
{

/* A range of a dimension and how it is cut: into PIECES, each with ROWS of
   LANES elements.  Without pieces or lanes, these are null or 0.  */
struct cut
{
    OpFoldResult offset, size, pieces, rows;
    int64_t lanes;
};

typedef struct cut cut_t;

/* Return the loop of SUM that adds the neighbors of a row, if no operand
   is read along the rows of the result.  */
std::optional<unsigned>
find_row_sum (linalg::GenericOp sum)
{
    AffineMap out = get_output_map (sum);
    std::optional<unsigned> along;

    for (AffineMap map : sum.getIndexingMapsArray ())
    {
        if (!map.isProjectedPermutation ())
            return {};
    }

    for (OpOperand *x : sum.getDpsInputOperands ())
    {
        AffineMap map = sum.getMatchingIndexingMap (x);

        if (!map.getNumResults ())
            return {};

        AffineExpr last = map.getResults ().back ();

        if (!out.isFunctionOfDim (cast<AffineDimExpr> (last).getPosition ()))
            along = cast<AffineDimExpr> (last).getPosition ();
        else if (last == out.getResults ().back ())
            return {};
    }

    return along;
}

/* Return whether each operand of SUM has a dimension for the loop DIM, or
   none that uses it.  */
bool
has_plain_dim (linalg::GenericOp sum, unsigned dim)
{
    AffineExpr loop = getAffineDimExpr (dim, sum.getContext ());

    return llvm::all_of (sum.getIndexingMapsArray (),
                         [&] (AffineMap map)
                         {
                             return llvm::count_if (
                                        map.getResults (), [&] (AffineExpr x)
                                        { return x.isFunctionOfDim (dim); })
                                    == (map.getResultPosition (loop) ? 1 : 0);
                         });
}

/* Return LENGTH / DIVISOR * FACTOR + LENGTH * KEEP.  If it is dynamic, the
   launch computes it.  */
OpFoldResult
derive (linalg::GenericOp sum, OpFoldResult length, int64_t divisor,
        int64_t factor, int64_t keep)
{
    if (auto n = getConstantIntValue (length))
        return OpBuilder (sum).getIndexAttr (*n / divisor * factor + *n * keep);

    return add_derived_length (sum->getParentOfType<func::FuncOp> (),
                               get_length_of (cast<Value> (length)), divisor,
                               factor, keep);
}

/* The loops LOOPS of FRESH, which have the lengths SHAPE, came in place of the
   loop DIM, which began at OFFSET.  The others moved by FIRST.  Let the body
   compute with their old numbers.  */
void
replace_index (linalg::GenericOp fresh, unsigned dim, unsigned first,
               OpFoldResult offset, ArrayRef<unsigned> loops,
               ArrayRef<OpFoldResult> shape)
{
    OpBuilder b (fresh.getContext ());

    for (auto index :
         llvm::to_vector (fresh.getBlock ()->getOps<linalg::IndexOp> ()))
    {
        unsigned old = unsigned (index.getDim ());

        index.setDim (old + first);

        if (old != dim)
            continue;

        b.setInsertionPointAfter (index);

        AffineExpr place = b.getAffineDimExpr (0);
        SmallVector<OpFoldResult> values = { offset };
        int64_t stride = 1;

        for (unsigned i = unsigned (loops.size ()); i-- > 0;)
        {
            Value number
                = linalg::IndexOp::create (b, index.getLoc (), loops[i]);

            place = place
                    + b.getAffineDimExpr (unsigned (values.size ())) * stride;

            values.push_back (number);

            /* Only the outermost length may be dynamic.  */
            stride *= getConstantIntValue (shape[i]).value_or (1);
        }

        Value v = affine::makeComposedAffineApply (b, index.getLoc (), place,
                                                   values);

        index.replaceAllUsesWith (v);
        index.erase ();
    }
}

/* Return the part HOW of the dimension AT of V, with dimensions of the lengths
   SHAPE in its place.  */
Value
cut_input (OpBuilder &b, Location loc, Value v, unsigned at, const cut_t &how,
           ArrayRef<OpFoldResult> shape)
{
    SmallVector<OpFoldResult> sizes = find_lengths (v), whole;

    SmallVector<OpFoldResult> offsets (sizes.size (), b.getIndexAttr (0));

    offsets[at] = how.offset;
    sizes[at] = how.size;
    v = get_part (b, loc, v, offsets, sizes);

    if (shape.size () == 1)
        return v;

    SmallVector<ReassociationIndices> groups (sizes.size ());

    for (unsigned i = 0; i < sizes.size (); i++)
    {
        for (OpFoldResult n : i == at ? shape : ArrayRef (sizes[i]))
        {
            groups[i].push_back (int64_t (whole.size ()));
            whole.push_back (n);
        }
    }

    auto ty = RankedTensorType::get (decomposeMixedValues (whole).first,
                                     getElementTypeOrSelf (v.getType ()));

    return tensor::ExpandShapeOp::create (b, loc, ty, v, groups, whole);
}

/* Add the sum of SUM over the part HOW of the dimension DIM, on top of INIT.
   The result has one element for each piece, which is its first dimension, and
   each lane, which is its last one.  */
Value
add_part (OpBuilder &b, linalg::GenericOp sum, unsigned dim, const cut_t &how,
          Value init)
{
    Location loc = sum.getLoc ();
    const unsigned first = how.pieces ? 1 : 0;
    const unsigned lane = sum.getNumLoops () + first;
    const unsigned count = lane + (how.lanes ? 1 : 0);

    /* The loops that take the place of DIM, and their lengths.  */
    SmallVector<unsigned> loops;
    SmallVector<OpFoldResult> shape;

    if (how.pieces)
    {
        loops.push_back (0);
        shape.push_back (how.pieces);
    }

    loops.push_back (dim + first);
    shape.push_back (how.rows);

    if (how.lanes)
    {
        loops.push_back (lane);
        shape.push_back (b.getIndexAttr (how.lanes));
    }

    SmallVector<Value> inputs;
    SmallVector<AffineMap> maps;
    auto exprs = llvm::map_to_vector (loops, [&] (unsigned loop)
                                      { return b.getAffineDimExpr (loop); });

    for (OpOperand *x : sum.getDpsInputOperands ())
    {
        AffineMap map = sum.getMatchingIndexingMap (x);

        SmallVector<AffineExpr> dims (map.shiftDims (first).getResults ());
        Value in = x->get ();

        if (auto at = map.getResultPosition (b.getAffineDimExpr (dim)))
        {
            in = cut_input (b, loc, in, *at, how, shape);
            dims.erase (dims.begin () + *at);
            dims.insert (dims.begin () + *at, exprs.begin (), exprs.end ());
        }

        inputs.push_back (in);
        maps.push_back (AffineMap::get (count, 0, dims, b.getContext ()));
    }

    SmallVector<AffineExpr> out (
        get_output_map (sum).shiftDims (first).getResults ());

    SmallVector<utils::IteratorType> kinds = sum.getIteratorTypesArray ();

    if (how.pieces)
    {
        out.insert (out.begin (), exprs.front ());
        kinds.insert (kinds.begin (), utils::IteratorType::parallel);
    }

    if (how.lanes)
    {
        out.push_back (exprs.back ());
        kinds.push_back (utils::IteratorType::parallel);
    }

    maps.push_back (AffineMap::get (count, 0, out, b.getContext ()));

    auto fresh = linalg::GenericOp::create (b, loc, init.getType (), inputs,
                                            init, maps, kinds);

    IRMapping map;

    sum.getRegion ().cloneInto (&fresh.getRegion (), map);
    replace_index (fresh, dim, first, how.offset, loops, shape);

    return fresh.getResult (0);
}

/* Return the results of COMBINER along the dimensions of PARTS that INIT does
   not have, which begin with FIRST, on top of INIT.  */
linalg::GenericOp
combine (OpBuilder &b, Operation *combiner, Value parts, unsigned first,
         Value init)
{
    unsigned rank = unsigned (cast<ShapedType> (parts.getType ()).getRank ());
    unsigned count
        = rank - unsigned (cast<ShapedType> (init.getType ()).getRank ());
    AffineMap all = b.getMultiDimIdentityMap (rank), left = all;

    SmallVector<utils::IteratorType> kinds (rank,
                                            utils::IteratorType::parallel);

    for (unsigned i = first; i < first + count; i++)
    {
        left = left.dropResult (first);
        kinds[i] = utils::IteratorType::reduction;
    }

    auto add = [&] (OpBuilder &b, Location loc, ValueRange args)
    {
        Operation *sum = b.clone (*combiner);

        sum->setOperands ({ args[1], args[0] });

        linalg::YieldOp::create (b, loc, sum->getResults ());
    };

    return linalg::GenericOp::create (b, combiner->getLoc (), init.getType (),
                                      parts, init, ArrayRef{ all, left }, kinds,
                                      add);
}

/* Like add_part, but combine the lanes and pieces again with COMBINER.  */
Value
add_parts (OpBuilder &b, linalg::GenericOp sum, unsigned dim, const cut_t &how,
           Operation *combiner, Value init,
           SmallVectorImpl<linalg::GenericOp> &open)
{
    Location loc = sum.getLoc ();
    Value neutral = arith::ConstantOp::create (
        b, loc, *arith::getNeutralElement (combiner));

    auto get_start = [&] (ArrayRef<OpFoldResult> shape)
    {
        Value empty
            = tensor::EmptyOp::create (b, loc, shape, neutral.getType ());

        return linalg::FillOp::create (b, loc, neutral, empty).getResult (0);
    };

    SmallVector<OpFoldResult> shape = find_lengths (init);

    if (how.pieces)
        shape.insert (shape.begin (), how.pieces);

    SmallVector<OpFoldResult> wide = shape;

    if (how.lanes)
        wide.push_back (b.getIndexAttr (how.lanes));

    Value parts = add_part (b, sum, dim, how, get_start (wide));

    /* What is left may still be a long sum.  */
    auto add = [&] (unsigned first, Value init)
    {
        auto rest = combine (b, combiner, parts, first, init);

        if (has_known_loops (rest))
            open.push_back (rest);

        parts = rest.getResult (0);
    };

    if (how.lanes)
        add (unsigned (shape.size ()), how.pieces ? get_start (shape) : init);

    if (how.pieces)
        add (0, init);

    return parts;
}

/* Decide how to cut SUM.  Return the loop to cut, and set LENGTH to the
   elements of a piece and LANES to those that a row has, or to 0 without them.
 */
unsigned
choose_cut (linalg::GenericOp sum, bool is_gpu, int64_t &length, int64_t &lanes)
{
    /* The items of a wave read at the same time.  So if a sum goes along a
       row, each of them adds every 32nd element, and together they read
       whole cache lines.  */
    constexpr int64_t width = 32, least = 512;

    auto [parallel, reduced] = get_dims (sum);
    SmallVector<int64_t> loops = get_loop_sizes (sum);
    SmallVector<OpFoldResult> lengths = find_loop_lengths (sum);
    const bool is_known = has_known_loops (sum);
    int64_t results = 1;

    for (unsigned dim : parallel)
        results *= loops[dim];

    /* Enough independent results keep all threads busy.  */
    const bool is_few = results < (is_gpu && is_known ? 4096 : 16);

    auto is_dynamic = [&] (unsigned dim)
    {
        auto v = dyn_cast<Value> (lengths[dim]);

        return v && get_length_of (v);
    };

    auto row = is_gpu ? find_row_sum (sum) : std::nullopt;

    if (row && (is_dynamic (*row) || (is_known && loops[*row] >= least)))
    {
        lanes = width;

        /* One thread for each sum is enough for a wave of them.  */
        if (is_known ? loops[*row] >= 512 * width : is_few)
            length = 256 * width;

        return *row;
    }

    if (!is_few)
        return 0;

    if (!is_known)
    {
        auto *at = llvm::find_if (reduced, is_dynamic);

        if (at == reduced.end ())
            return 0;

        lanes = is_gpu ? width : 0;
        length = is_gpu ? 256 * width : 16384;

        return *at;
    }

    unsigned dim = *llvm::max_element (reduced, [&] (unsigned x, unsigned y)
                                       { return loops[x] < loops[y]; });

    int64_t n = loops[dim];

    if (is_gpu)
        length = n >= least ? 256 : 0;
    else if (get_num_iterations (sum) >= 1 << 17 && n >= 32)
        length = n >= 64 * 4096 ? n / 64 / 256 * 256 : (n + 31) / 32;

    return dim;
}

/* Replace SUM by the sum of its pieces and lanes, if this pays.  Sums that may
   still be too long go to OPEN.  */
void
split_sum (linalg::GenericOp sum, bool is_gpu,
           SmallVectorImpl<linalg::GenericOp> &open)
{
    if (sum.getNumDpsInits () != 1 || !sum.getNumReductionLoops ()
        || !sum.hasPureTensorSemantics ())
        return;

    int64_t length = 0, lanes = 0;
    unsigned dim = choose_cut (sum, is_gpu, length, lanes);

    SmallVector<Operation *, 4> combiners;

    if ((!length && !lanes) || !has_plain_dim (sum, dim)
        || !matchReduction (sum.getRegionOutputArgs (), 0, combiners)
        || combiners.size () != 1 || !arith::getNeutralElement (combiners[0]))
        return;

    OpBuilder b (sum);
    Value all = sum.getDpsInits ()[0];
    OpFoldResult total = find_loop_lengths (sum)[dim];
    OpFoldResult offset = b.getIndexAttr (0), rest = total;

    if (length)
    {
        OpFoldResult pieces = derive (sum, rest, length, 1, 0);
        OpFoldResult whole = derive (sum, rest, length, length, 0);
        int64_t rows = lanes ? length / lanes : length;

        all = add_parts (
            b, sum, dim,
            { offset, whole, pieces, b.getIndexAttr (rows), lanes },
            combiners[0], all, open);

        offset = whole;
        rest = derive (sum, rest, length, -length, 1);
    }

    /* What is left over is still long for one item.  */
    if (lanes && getConstantIntValue (rest).value_or (512) >= 512)
    {
        OpFoldResult rows = derive (sum, rest, lanes, 1, 0);
        OpFoldResult whole = derive (sum, rest, lanes, lanes, 0);

        all = add_parts (b, sum, dim, { offset, whole, {}, rows, lanes },
                         combiners[0], all, open);

        offset = derive (sum, total, lanes, lanes, 0);
        rest = derive (sum, rest, lanes, -lanes, 1);
    }

    if (!isConstantIntValue (rest, 0))
        all = add_part (b, sum, dim, { offset, rest, {}, rest, 0 }, all);

    sum.getResult (0).replaceAllUsesWith (all);
    sum.erase ();
}

/* Sums over several axes, which all operands have next to each other, are one
   longer sum.  */
LogicalResult
join_sums (linalg::GenericOp op, PatternRewriter &b)
{
    if (op.getNumReductionLoops () < 2 || op.getNumDpsInits () != 1
        || !op.hasPureTensorSemantics () || !has_plain_body (op))
        return failure ();

    SmallVector<unsigned> reduced = get_dims (op).reduced;

    for (size_t i = 0; i + 1 < reduced.size (); ++i)
    {
        ReassociationIndices pair
            = { int64_t (reduced[i]), int64_t (reduced[i + 1]) };

        if (pair[1] != pair[0] + 1
            || !linalg::areDimSequencesPreserved (op.getIndexingMapsArray (),
                                                  pair))
            continue;

        auto done = linalg::collapseOpIterationDims (op, pair, b);

        if (failed (done))
            return failure ();

        b.replaceOp (op, done->results);

        return success ();
    }

    return failure ();
}

/* If SUM reads all operands many times, and some of its loops only pair rows of
   them, make a result for each pair first, and add these up then.  */
void
separate_pairs (linalg::GenericOp sum)
{
    constexpr int64_t least_reads = 8, least_length = 8, most_pairs = 1 << 24;

    if (sum.getNumDpsInits () != 1 || !has_known_loops (sum)
        || !sum.hasPureTensorSemantics ())
        return;

    auto [parallel, reduced] = get_dims (sum);
    SmallVector<int64_t> loops = get_loop_sizes (sum);
    llvm::SmallSetVector<unsigned, 4> paired;
    int64_t total = get_num_iterations (sum), pairs = 1;

    for (OpOperand *x : sum.getDpsInputOperands ())
    {
        AffineMap map = sum.getMatchingIndexingMap (x);

        /* A single number.  */
        if (!map.getNumResults ())
            continue;

        auto ty = cast<RankedTensorType> (x->get ().getType ());

        if (!map.isProjectedPermutation ()
            || total / ty.getNumElements () < least_reads)
            return;

        for (unsigned dim : reduced)
            if (!map.isFunctionOfDim (dim))
                paired.insert (dim);
    }

    auto dims = llvm::to_vector_of<unsigned> (parallel);

    llvm::append_range (dims, paired);

    for (unsigned dim : dims)
        pairs *= loops[dim];

    SmallVector<Operation *, 4> combiners;

    if (paired.empty () || pairs > most_pairs || total / pairs < least_length
        || !matchReduction (sum.getRegionOutputArgs (), 0, combiners)
        || combiners.size () != 1 || !arith::getNeutralElement (combiners[0]))
        return;

    OpBuilder b (sum);
    Location loc = sum.getLoc ();
    AffineMap out = get_output_map (sum);
    SmallVector<AffineExpr> exprs (out.getResults ());
    SmallVector<AffineMap> maps = sum.getIndexingMapsArray ();
    SmallVector<utils::IteratorType> kinds = sum.getIteratorTypesArray ();
    SmallVector<int64_t> shape (
        cast<ShapedType> (sum.getResult (0).getType ()).getShape ());

    for (unsigned dim : paired)
    {
        exprs.push_back (b.getAffineDimExpr (dim));
        shape.push_back (loops[dim]);
        kinds[dim] = utils::IteratorType::parallel;
    }

    maps.back ()
        = AffineMap::get (sum.getNumLoops (), 0, exprs, b.getContext ());

    Value neutral = arith::ConstantOp::create (
        b, loc, *arith::getNeutralElement (combiners[0]));

    Value start = tensor::EmptyOp::create (b, loc, shape, neutral.getType ());

    start = linalg::FillOp::create (b, loc, neutral, start).getResult (0);

    auto fresh = linalg::GenericOp::create (
        b, loc, start.getType (), sum.getDpsInputs (), start, maps, kinds);

    fresh.getRegion ().takeBody (sum.getRegion ());

    auto all = combine (b, combiners[0], fresh.getResult (0),
                        out.getNumResults (), sum.getDpsInits ()[0]);

    sum.getResult (0).replaceAllUsesWith (all.getResult (0));
    sum.erase ();
}

}

LogicalResult
separate_sums (func::FuncOp func, const yo_target_t &)
{
    for (auto sum : collect<linalg::GenericOp> (func))
        separate_pairs (sum);

    RewritePatternSet rules (func.getContext ());

    rules.add (join_sums);

    return applyPatternsGreedily (func, std::move (rules));
}

LogicalResult
split_sums (func::FuncOp func, const yo_target_t &target)
{
    resolve_lengths (func);

    auto open = collect<linalg::GenericOp> (func);

    while (!open.empty ())
        split_sum (open.pop_back_val (), target.isgpu, open);

    return success ();
}

}
