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

    /* The processor counts in 64 bits.  New sums stay like this, and only
       become smaller at the end.  */
    Value out = op.getDpsInits ()[0], start = out;
    Type word = b.getI64Type ();
    auto ty = cast<RankedTensorType> (out.getType ());
    auto fill = out.getDefiningOp<linalg::FillOp> ();
    bool iswide = fill && matchPattern (fill.getInputs ()[0], m_Zero ())
                  && ty.getElementType () != word;

    if (iswide)
    {
        Value zero = arith::ConstantIntOp::create (b, loc, 0, 64);

        start = tensor::EmptyOp::create (b, loc, ty.getShape (), word);
        start = linalg::FillOp::create (b, loc, zero, start).getResult (0);
    }

    Value counts
        = linalg::GenericOp::create (
              b, loc, start.getType (), inputs, start, maps,
              op.getIteratorTypesArray (),
              [&] (OpBuilder &b, Location loc, ValueRange args)
              {
                  IRMapping words;

                  words.map (op.getBlock ()->getArguments (), args);
                  build_logic (b, loc, *op.getBlock (), sums[0], words);

                  Value n = math::CtPopOp::create (b, loc, words.lookup (term));

                  n = convertScalarToDtype (b, loc, n, args.back ().getType (),
                                            /*isUnsignedCast=*/true);

                  n = arith::AddIOp::create (b, loc, args.back (), n);
                  linalg::YieldOp::create (b, loc, n);
              })
              .getResult (0);

    if (iswide)
        counts = copy_elements (
            b, loc, counts, b.getMultiDimIdentityMap (unsigned (ty.getRank ())),
            tensor::EmptyOp::create (b, loc, ty.getShape (),
                                     ty.getElementType ()),
            [&] (OpBuilder &b, Value n)
            {
                return convertScalarToDtype (b, loc, n, ty.getElementType (),
                                             /*isUnsignedCast=*/true);
            });

    op.getResult (0).replaceAllUsesWith (counts);
    op.erase ();
}

}

/* Count bits in words where FUNC adds single bits.  This never fails.  */
LogicalResult
count_bits (func::FuncOp func, const yo_target_t &)
{
    for (auto op : collect<linalg::GenericOp> (func))
        count_words (op);

    return success ();
}

/* Do nothing: the counts of FUNC are already as wide as they should be.  */
LogicalResult
widen_sums (func::FuncOp, const yo_target_t &)
{
    return success ();
}

}
