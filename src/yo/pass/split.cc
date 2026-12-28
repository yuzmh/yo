/* split.cc - Pieces of long sums.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A sum with few results would keep one thread busy, and one item of a GPU.
   It is cut into pieces, which are added at the end.  The length may be
   dynamic.  */

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Return the loop of SUM that adds the neighbors of a row, if no operand
   is read along the rows of the result.  */
std::optional<unsigned>
find_row_sum (linalg::GenericOp sum)
{
    AffineMap out = get_output_map (sum);
    std::optional<unsigned> along;

    if (!out.isProjectedPermutation ())
        return {};

    for (OpOperand *x : sum.getDpsInputOperands ())
    {
        AffineMap map = sum.getMatchingIndexingMap (x);

        if (!map.isProjectedPermutation () || !map.getNumResults ())
            return {};

        unsigned last = map.getDimPosition (map.getNumResults () - 1);

        if (sum.getIteratorTypesArray ()[last]
            == utils::IteratorType::reduction)
            along = last;
        else if (out.getNumResults ()
                 && last == out.getDimPosition (out.getNumResults () - 1))
            return {};
    }

    return along;
}

/* Splits sums into pieces for the threads if they have few results, and
   into lanes for the items of a GPU.  The number of the pieces may be
   dynamic.  */
struct sum_splitter
{
    /* How a dimension is cut: into Pieces, each with Rows of Lanes elements.
       Without pieces or lanes, these are null or 0.  */
    struct cut
    {
        OpFoldResult pieces, rows;
        int64_t lanes = 0;
    };

    func::FuncOp func;
    bool is_gpu;
    SmallVector<linalg::GenericOp> open;

    void run ();
    void split (linalg::GenericOp sum);
    OpFoldResult derive (OpBuilder &b, OpFoldResult length, int64_t divisor,
                         int64_t factor, int64_t keep);

    Value combine (OpBuilder &b, Location loc, Operation *combiner, Value parts,
                   unsigned dim, Value init);

    Value add_part (OpBuilder &b, linalg::GenericOp sum, unsigned dim,
                    OpFoldResult offset, OpFoldResult size, const cut &how,
                    Value init);

    Value add_parts (OpBuilder &b, linalg::GenericOp sum, unsigned dim,
                     OpFoldResult offset, OpFoldResult size, const cut &how,
                     Operation *combiner, Value init);
};

/* Return LENGTH / DIVISOR * FACTOR + LENGTH * KEEP.  If it is dynamic, the
   launch computes it.  */
OpFoldResult
sum_splitter::derive (OpBuilder &b, OpFoldResult length, int64_t divisor,
                      int64_t factor, int64_t keep)
{
    if (auto n = getConstantIntValue (length))
        return b.getIndexAttr (*n / divisor * factor + *n * keep);

    return add_derived_length (func, get_length_of (cast<Value> (length)),
                               divisor, factor, keep);
}

/* Return the results of COMBINER along the dimension DIM of PARTS, on top
   of INIT.  */
Value
sum_splitter::combine (OpBuilder &b, Location loc, Operation *combiner,
                       Value parts, unsigned dim, Value init)
{
    unsigned rank = unsigned (cast<ShapedType> (parts.getType ()).getRank ());
    AffineMap all = b.getMultiDimIdentityMap (rank);

    SmallVector<utils::IteratorType> kinds (rank,
                                            utils::IteratorType::parallel);

    kinds[dim] = utils::IteratorType::reduction;
    auto sum = linalg::GenericOp::create (
        b, loc, init.getType (), parts, init,
        ArrayRef<AffineMap>{ all, all.dropResult (dim) }, kinds,
        [&] (OpBuilder &b, Location loc, ValueRange args)
        {
            Operation *add = b.clone (*combiner);

            add->setOperands ({ args[1], args[0] });

            linalg::YieldOp::create (b, loc, add->getResults ());
        });

    /* There may still be many pieces.  */
    if (has_known_loops (sum))
        open.push_back (sum);

    return sum.getResult (0);
}

/* Add the sum of SUM over the SIZE elements after OFFSET of the dimension
   DIM, on top of INIT.  The result has one element for each piece, which
   is its first dimension, and each lane, which is its last one.  */
Value
sum_splitter::add_part (OpBuilder &b, linalg::GenericOp sum, unsigned dim,
                        OpFoldResult offset, OpFoldResult size, const cut &how,
                        Value init)
{
    Location loc = sum.getLoc ();
    const unsigned first = how.pieces ? 1 : 0;
    const unsigned lane = sum.getNumLoops () + first;
    const unsigned loops = lane + (how.lanes ? 1 : 0);
    auto move = [&] (AffineMap map)
    {
        return AffineMap::get (loops, 0, map.shiftDims (first).getResults (),
                               b.getContext ());
    };

    SmallVector<OpFoldResult> shape;

    if (how.pieces)
        shape.push_back (how.pieces);

    shape.push_back (how.rows);

    if (how.lanes)
        shape.push_back (b.getIndexAttr (how.lanes));

    SmallVector<Value> inputs;
    SmallVector<AffineMap> maps;

    for (OpOperand *x : sum.getDpsInputOperands ())
    {
        AffineMap old = sum.getMatchingIndexingMap (x);
        auto at = old.getResultPosition (b.getAffineDimExpr (dim));
        AffineMap map = move (old);

        if (!at)
        {
            inputs.push_back (x->get ());
            maps.push_back (map);
            continue;
        }

        SmallVector<OpFoldResult> sizes = find_lengths (x->get ());

        SmallVector<OpFoldResult> offsets (sizes.size (), b.getIndexAttr (0));
        offsets[*at] = offset;
        sizes[*at] = size;
        Value part = get_part (b, loc, x->get (), offsets, sizes);

        if (shape.size () > 1)
        {
            SmallVector<ReassociationIndices> groups;
            int64_t next = 0;

            for (unsigned i = 0; i < sizes.size (); ++i)
            {
                int64_t count = i == *at ? int64_t (shape.size ()) : 1;

                groups.push_back (
                    llvm::to_vector (llvm::seq (next, next + count)));

                next += count;
            }

            sizes.erase (sizes.begin () + *at);
            sizes.insert (sizes.begin () + *at, shape.begin (), shape.end ());

            if (how.lanes)
                map = map.insertResult (b.getAffineDimExpr (lane), *at + 1);

            if (how.pieces)
                map = map.insertResult (b.getAffineDimExpr (0), *at);

            SmallVector<int64_t> known;
            SmallVector<Value> dynamic;

            dispatchIndexOpFoldResults (sizes, dynamic, known);
            part = tensor::ExpandShapeOp::create (
                b, loc,
                RankedTensorType::get (known,
                                       getElementTypeOrSelf (part.getType ())),
                part, groups, sizes);
        }

        inputs.push_back (part);
        maps.push_back (map);
    }

    AffineMap out = move (get_output_map (sum));
    SmallVector<utils::IteratorType> kinds = sum.getIteratorTypesArray ();

    if (how.lanes)
    {
        out = out.insertResult (b.getAffineDimExpr (lane),
                                out.getNumResults ());

        kinds.push_back (utils::IteratorType::parallel);
    }

    if (how.pieces)
    {
        out = out.insertResult (b.getAffineDimExpr (0), 0);
        kinds.insert (kinds.begin (), utils::IteratorType::parallel);
    }

    maps.push_back (out);
    auto fresh = linalg::GenericOp::create (b, loc, init.getType (), inputs,
                                            init, maps, kinds);

    IRMapping map;

    sum.getRegion ().cloneInto (&fresh.getRegion (), map);

    /* The body may compute with the number of the element.  */
    OpBuilder inner (b.getContext ());

    for (auto index :
         llvm::to_vector (fresh.getBlock ()->getOps<linalg::IndexOp> ()))
    {
        unsigned old = unsigned (index.getDim ());

        index.setDim (old + first);

        if (old != dim)
            continue;

        inner.setInsertionPointAfter (index);
        AffineExpr place
            = b.getAffineDimExpr (0) * std::max<int64_t> (how.lanes, 1)
              + b.getAffineSymbolExpr (0);

        SmallVector<OpFoldResult> values = { index.getResult () };

        if (how.lanes)
        {
            values.push_back (
                linalg::IndexOp::create (inner, loc, lane).getResult ());

            place = place + b.getAffineDimExpr (1);
        }

        if (how.pieces)
        {
            place = place
                    + b.getAffineDimExpr (unsigned (values.size ()))
                          * (*getConstantIntValue (how.rows)
                             * std::max<int64_t> (how.lanes, 1));

            values.push_back (
                linalg::IndexOp::create (inner, loc, 0).getResult ());
        }

        AffineMap whole = AffineMap::get (unsigned (values.size ()), 1, place);

        values.push_back (offset);
        SmallVector<Value> operands
            = getValueOrCreateConstantIndexOp (inner, loc, values);

        Value v = affine::AffineApplyOp::create (inner, loc, whole, operands);

        index.getResult ().replaceAllUsesExcept (v, v.getDefiningOp ());
    }

    return fresh.getResult (0);
}

/* Like addPart(), but combine the lanes and pieces again with COMBINER.  */
Value
sum_splitter::add_parts (OpBuilder &b, linalg::GenericOp sum, unsigned dim,
                         OpFoldResult offset, OpFoldResult size, const cut &how,
                         Operation *combiner, Value init)
{
    Location loc = sum.getLoc ();
    Value neutral = arith::ConstantOp::create (
        b, loc, *arith::getNeutralElement (combiner));

    auto get_start = [&] (ArrayRef<OpFoldResult> shape) -> Value
    {
        Value empty = tensor::EmptyOp::create (
            b, loc, shape, getElementTypeOrSelf (init.getType ()));

        return linalg::FillOp::create (b, loc, neutral, empty).getResult (0);
    };

    SmallVector<OpFoldResult> shape = find_lengths (init);

    if (how.pieces)
        shape.insert (shape.begin (), how.pieces);

    SmallVector<OpFoldResult> wide = shape;

    if (how.lanes)
        wide.push_back (b.getIndexAttr (how.lanes));

    Value parts = add_part (b, sum, dim, offset, size, how, get_start (wide));

    if (how.lanes)
        parts = combine (b, loc, combiner, parts, unsigned (shape.size ()),
                         how.pieces ? get_start (shape) : init);

    if (how.pieces)
        parts = combine (b, loc, combiner, parts, 0, init);

    return parts;
}

void
sum_splitter::split (linalg::GenericOp sum)
{
    if (sum.getNumDpsInits () != 1 || !sum.getNumReductionLoops ()
        || !sum.hasPureTensorSemantics ())
        return;

    auto [parallel, reduced] = get_dims (sum);
    SmallVector<int64_t> loops = get_loop_sizes (sum);
    int64_t results = 1;

    for (unsigned dim : parallel)
        results *= loops[dim];

    const bool is_known = has_known_loops (sum);
    SmallVector<OpFoldResult> lengths = find_loop_lengths (sum);
    auto is_dynamic = [&] (unsigned dim)
    {
        auto v = dyn_cast<Value> (lengths[dim]);

        return v && get_length_of (v);
    };

    /* Enough independent results keep all threads busy.  */
    const bool is_few = results < (is_gpu && is_known ? 4096 : 16);

    /* The items of a wave read at the same time.  So if a sum goes along a
       row, each of them adds every 32nd element, and together they read
       whole cache lines.  */
    constexpr int64_t width = 32, least = 512;
    std::optional<unsigned> dim = is_gpu ? find_row_sum (sum) : std::nullopt;

    if (dim && !is_dynamic (*dim) && (!is_known || loops[*dim] < least))
        dim = {};

    int64_t lanes = dim ? width : 0, length = 0;

    if (dim)
    {
        /* One thread for each sum is enough for a wave of them.  */
        if (is_known ? loops[*dim] >= 512 * width : is_few)
            length = 256 * width;
    }
    else if (is_few && is_known)
    {
        dim = *llvm::max_element (reduced, [&] (unsigned x, unsigned y)
                                  { return loops[x] < loops[y]; });

        int64_t n = loops[*dim];

        if (is_gpu)
            length = n >= least ? 256 : 0;
        else if (get_num_iterations (sum) >= 1 << 17
                 && n >= 32) /* Else it is short.  */
            length = n >= 64 * 4096 ? n / 64 / 256 * 256 : (n + 31) / 32;
    }
    else if (is_few)
    {
        auto at = llvm::find_if (reduced, is_dynamic);

        if (at == reduced.end ())
            return;

        dim = *at;
        lanes = is_gpu ? width : 0;
        length = is_gpu ? 256 * width : 16384;
    }

    /* Each operand has to have a dimension for the loop, or none that uses
       it.  */
    SmallVector<Operation *, 4> combiners;

    if ((!length && !lanes)
        || llvm::any_of (
            sum.getIndexingMapsArray (),
            [&] (AffineMap map)
            {
                return llvm::count_if (map.getResults (), [&] (AffineExpr x)
                                       { return x.isFunctionOfDim (*dim); })
                       != (map.getResultPosition (
                               getAffineDimExpr (*dim, sum.getContext ()))
                               ? 1
                               : 0);
            })
        || !matchReduction (sum.getRegionOutputArgs (), 0, combiners)
        || combiners.size () != 1 || !arith::getNeutralElement (combiners[0]))
        return;

    OpBuilder b (sum);
    Value all = sum.getDpsInits ()[0];
    OpFoldResult offset = b.getIndexAttr (0), rest = lengths[*dim];

    if (length)
    {
        cut how{ derive (b, rest, length, 1, 0),
                 b.getIndexAttr (length / std::max<int64_t> (lanes, 1)),
                 lanes };

        OpFoldResult whole = derive (b, rest, length, length, 0);

        all = add_parts (b, sum, *dim, offset, whole, how, combiners[0], all);
        offset = whole;
        rest = derive (b, rest, length, -length, 1);
    }

    /* What is left over is still long for one item.  */
    if (lanes && getConstantIntValue (rest).value_or (least) >= least)
    {
        cut how{ {}, derive (b, rest, width, 1, 0), lanes };
        all = add_parts (b, sum, *dim, offset,
                         derive (b, rest, width, width, 0), how, combiners[0],
                         all);

        offset = derive (b, lengths[*dim], width, width, 0);
        rest = derive (b, rest, width, -width, 1);
    }

    if (!isConstantIntValue (rest, 0))
        all = add_part (b, sum, *dim, offset, rest, { {}, rest }, all);

    sum.getResult (0).replaceAllUsesWith (all);
    sum.erase ();
}

void
sum_splitter::run ()
{
    func.walk ([&] (linalg::GenericOp op) { open.push_back (op); });

    while (!open.empty ())
        split (open.pop_back_val ());
}

}

LogicalResult
split_sums (func::FuncOp func, const yo_target_t &target)
{
    resolve_lengths (func);
    sum_splitter{ func, target.isgpu, {} }.run ();

    return success ();
}

}
