/* count.cc - Sums of single bits.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A sum of bits is a count of those that are 1, which a processor does for
   64 of them at once.  */

#include "ir/ir.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Return whether the operations of BODY, except for the last addition SUM,
   are logic on numbers that are 0 or 1.  Set HASONES if they need the
   constant 1.  */
bool
is_logic (Block &body, Operation *sum, bool &hasones)
{
    for (Operation &x : body.without_terminator ())
    {
        if (&x == sum)
            continue;

        if (!isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::MulIOp,
                 arith::ExtUIOp> (x))
            return false;

        for (Value v : x.getOperands ())
        {
            if (matchPattern (v, m_One ()))
                hasones = true;
            else if (v.getParentBlock () != &body
                     && !matchPattern (v, m_Zero ()))
                return false;
        }
    }

    return true;
}

/* Compute the logic of BODY with 64 bits at once.  WORDS has its arguments,
   and gets all results.  */
void
build_logic (OpBuilder &b, Location loc, Block &body, Operation *sum,
             IRMapping &words)
{
    for (Operation &x : body.without_terminator ())
    {
        if (&x == sum)
            continue;

        SmallVector<Value> v;

        for (Value old : x.getOperands ())
        {
            int64_t all = matchPattern (old, m_One ()) ? -1 : 0;

            v.push_back (words.contains (old)
                             ? words.lookup (old)
                             : arith::ConstantIntOp::create (b, loc, all, 64));
        }

        if (isa<arith::OrIOp> (x))
            v[0] = arith::OrIOp::create (b, loc, v[0], v[1]);
        else if (isa<arith::XOrIOp> (x))
            v[0] = arith::XOrIOp::create (b, loc, v[0], v[1]);
        else if (!isa<arith::ExtUIOp> (x))
            v[0] = arith::AndIOp::create (b, loc, v[0], v[1]);

        words.map (x.getResult (0), v[0]);
    }
}

/* Let OP count in words along its sum, if all that it reads are bits that it
   reads often.  */
void
count_words (linalg::GenericOp op)
{
    constexpr int64_t least_reads = 8, least_length = 64;

    if (op.getNumReductionLoops () != 1 || op.getNumDpsInits () != 1
        || op.getNumDpsInputs () == 0 || !has_known_loops (op))
        return;

    unsigned along = get_dims (op).reduced[0];
    int64_t length = op.getStaticLoopRanges ()[along];
    SmallVector<Operation *> sums;
    Value term = matchReduction (op.getRegionOutputArgs (), 0, sums);
    bool hasones = false;

    /* Bits after the end are 0, and must not become 1.  */
    if (length < least_length || !term || !isa<arith::AddIOp> (sums[0])
        || !is_logic (*op.getBlock (), sums[0], hasones)
        || (hasones && length % 64))
        return;

    OpBuilder b (op);
    AffineExpr dim = b.getAffineDimExpr (along);

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);
        auto ty = cast<RankedTensorType> (x->get ().getType ());

        if (!ty.getElementType ().isInteger (1)
            || !map.isProjectedPermutation () || !map.getResultPosition (dim)
            || ty.getShape ().back () % 64
            || get_num_iterations (op) / ty.getNumElements () < least_reads)
            return;
    }

    Location loc = op.getLoc ();
    SmallVector<Value> inputs;
    SmallVector<AffineMap> maps;

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);
        unsigned at = *map.getResultPosition (dim);
        auto ty = cast<RankedTensorType> (x->get ().getType ());

        SmallVector<int64_t> shape (ty.getShape ());

        shape.erase (shape.begin () + at);
        shape.push_back (llvm::divideCeilSigned (length, 64));
        maps.push_back (
            map.dropResult (at).insertResult (dim, map.getNumResults () - 1));

        Value empty = tensor::EmptyOp::create (b, loc, shape, b.getI64Type ());

        inputs.push_back (
            WordsOp::create (b, loc, empty.getType (), x->get (), empty, at)
                .getResult ());
    }

    maps.push_back (get_output_map (op));

    auto words = linalg::GenericOp::create (
        b, loc, op->getResultTypes (), inputs, op.getDpsInits (), maps,
        op.getIteratorTypesArray (),
        [&] (OpBuilder &b, Location loc, ValueRange args)
        {
            IRMapping now;

            now.map (op.getBlock ()->getArguments (), args);
            build_logic (b, loc, *op.getBlock (), sums[0], now);

            Value n = math::CtPopOp::create (b, loc, now.lookup (term));

            n = convertScalarToDtype (b, loc, n, args.back ().getType (),
                                      /*isUnsignedCast=*/true);

            n = arith::AddIOp::create (b, loc, args.back (), n);
            linalg::YieldOp::create (b, loc, n);
        });

    op->replaceAllUsesWith (words);
    op.erase ();
}

/* The processor counts in 64 bits.  If OP makes each count smaller to add it
   up, let it add them as they are, and only make the sums smaller.  */
void
widen_counts (linalg::GenericOp op)
{
    constexpr int64_t least_length = 32;

    if (op.getNumReductionLoops () != 1 || op.getNumDpsInits () != 1
        || !op.getNumParallelLoops () || !has_known_loops (op)
        || op.getStaticLoopRanges ()[get_dims (op).reduced[0]] < least_length)
        return;

    SmallVector<Operation *> sums;
    Value term = matchReduction (op.getRegionOutputArgs (), 0, sums);
    auto less = term ? term.getDefiningOp<arith::TruncIOp> () : nullptr;

    if (!less || !isa<arith::AddIOp> (sums[0])
        || !less.getIn ().getDefiningOp<math::CtPopOp> ())
        return;

    OpBuilder b (op);
    Location loc = op.getLoc ();
    Value out = op.getDpsInits ()[0];
    Type wide = less.getIn ().getType (), narrow = less.getType ();
    auto ty = cast<RankedTensorType> (out.getType ());

    Value zero = arith::ConstantOp::create (b, loc, b.getZeroAttr (wide));
    Value start = tensor::EmptyOp::create (b, loc, ty.getShape (), wide);

    start = linalg::FillOp::create (b, loc, zero, start).getResult (0);

    auto counts = linalg::GenericOp::create (
        b, loc, start.getType (), op.getDpsInputs (), start,
        op.getIndexingMapsArray (), op.getIteratorTypesArray (),
        [&] (OpBuilder &b, Location loc, ValueRange args)
        {
            IRMapping now;

            now.map (op.getBlock ()->getArguments (), args);

            for (Operation &x : op.getBlock ()->without_terminator ())
                if (&x != less && &x != sums[0])
                    b.clone (x, now);

            Value n = arith::AddIOp::create (b, loc, args.back (),
                                             now.lookup (less.getIn ()));

            linalg::YieldOp::create (b, loc, n);
        });

    /* Add what the memory had before, unless it was 0.  */
    AffineMap all = b.getMultiDimIdentityMap (ty.getRank ());
    auto fill = out.getDefiningOp<linalg::FillOp> ();
    bool isnew = fill && matchPattern (fill.getInputs ()[0], m_Zero ());

    SmallVector<utils::IteratorType> loops (ty.getRank (),
                                            utils::IteratorType::parallel);

    if (isnew)
        out = tensor::EmptyOp::create (b, loc, ty.getShape (), narrow);

    auto last = linalg::GenericOp::create (
        b, loc, ty, counts.getResult (0), out, ArrayRef{ all, all }, loops,
        [&] (OpBuilder &b, Location loc, ValueRange args)
        {
            Value n = arith::TruncIOp::create (b, loc, narrow, args[0]);

            if (!isnew)
                n = arith::AddIOp::create (b, loc, args[1], n);

            linalg::YieldOp::create (b, loc, n);
        });

    op->replaceAllUsesWith (last);
    op.erase ();
}

}

LogicalResult
count_bits (func::FuncOp func, const yo_target_t &)
{
    for (auto op : collect<linalg::GenericOp> (func))
        count_words (op);

    return success ();
}

LogicalResult
widen_sums (func::FuncOp func, const yo_target_t &)
{
    for (auto op : collect<linalg::GenericOp> (func))
        widen_counts (op);

    return success ();
}

}
