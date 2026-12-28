/* count.cc - Sums of single bits.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A sum of bits is a count of those that are 1, which a processor does for
   64 of them at once.  */

#include "ir/ir.h"
#include "llvm/Support/SwapByteOrder.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/pass.h"
#include "pass/shapes.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Return what OP adds to its result in each iteration, or null if it is
   not a plain sum of integers.  */
Value
get_addend (linalg::GenericOp op)
{
    Value old = op.getRegionOutputArgs ()[0];
    auto sum = op.getBlock ()
                   ->getTerminator ()
                   ->getOperand (0)
                   .getDefiningOp<arith::AddIOp> ();

    if (!sum || !old.hasOneUse ())
        return {};

    if (sum.getLhs () == old)
        return sum.getRhs ();

    return sum.getRhs () == old ? sum.getLhs () : Value ();
}

/* Return whether V is a bit, or a number that is 0 or 1, that logic
   computes from the arguments of its block.  Set HASONES if it needs the
   constant 1.  */
bool
is_logic (Value v, bool &has_ones)
{
    Operation *op = v.getDefiningOp ();
    bool is_bit = v.getType ().isInteger (1);

    if (!op)
        return is_bit;

    if (IntegerAttr attr; is_bit && matchPattern (v, m_Constant (&attr)))
    {
        has_ones |= !attr.getValue ().isZero ();

        return true;
    }

    if (isa<arith::ExtUIOp> (op))
        return op->getOperand (0).getType ().isInteger (1)
               && is_logic (op->getOperand (0), has_ones);

    return (isa<arith::MulIOp, arith::AndIOp> (op)
            || (is_bit && isa<arith::OrIOp, arith::XOrIOp> (op)))
           && is_logic (op->getOperand (0), has_ones)
           && is_logic (op->getOperand (1), has_ones);
}

/* Compute V, for which isLogic is true, for 64 bits at once.  WORDS has
   those that exist.  */
Value
build_logic (OpBuilder &b, Location loc, Value v,
             llvm::DenseMap<Value, Value> &words)
{
    if (Value old = words.lookup (v))
        return old;

    Operation *op = v.getDefiningOp ();
    Value out;

    if (IntegerAttr attr; matchPattern (v, m_Constant (&attr)))
    {
        out = arith::ConstantIntOp::create (
            b, loc, attr.getValue ().isZero () ? 0 : -1, 64);
    }
    else
    {
        Value x = build_logic (b, loc, op->getOperand (0), words);

        if (isa<arith::ExtUIOp> (op))
            return words[v] = x;

        Value y = build_logic (b, loc, op->getOperand (1), words);

        if (isa<arith::OrIOp> (op))
            out = arith::OrIOp::create (b, loc, x, y);
        else if (isa<arith::XOrIOp> (op))
            out = arith::XOrIOp::create (b, loc, x, y);
        else
            out = arith::AndIOp::create (b, loc, x, y);
    }

    return words[v] = out;
}

/* Products of matrices with single bits take words of 64 along the sum,
   whatever dimension that is.  */
LogicalResult
count_words (linalg::GenericOp op, PatternRewriter &b)
{
    /* Each bit has to be read so many times.  */
    constexpr int64_t least = 8;

    if (op.getNumReductionLoops () != 1 || op.getNumDpsInits () != 1
        || !op.hasPureTensorSemantics () || op.getNumDpsInputs () == 0
        || !llvm::sys::IsLittleEndianHost || !has_known_loops (op))
        return failure ();

    SmallVector<unsigned> reduced = get_dims (op).reduced;
    unsigned along = reduced[0];
    int64_t length = op.getStaticLoopRanges ()[along];

    if (length < 64)
        return failure ();

    /* Bits after the end are 0, and must not become 1.  */
    Value term = get_addend (op);
    bool has_ones = false;

    if (!term || !is_logic (term, has_ones) || (has_ones && length % 64))
        return failure ();

    AffineExpr dim = b.getAffineDimExpr (along);

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);
        auto ty = cast<RankedTensorType> (x->get ().getType ());

        if (!ty.getElementType ().isInteger (1)
            || !map.isProjectedPermutation () || !map.getResultPosition (dim)
            || ty.getShape ().back () % 64
            || get_num_iterations (op) / ty.getNumElements () < least)
            return failure ();
    }

    Location loc = op.getLoc ();
    SmallVector<Value> inputs;
    SmallVector<AffineMap> maps;

    for (OpOperand *x : op.getDpsInputOperands ())
    {
        AffineMap map = op.getMatchingIndexingMap (x);
        unsigned at = *map.getResultPosition (dim);
        auto ty = cast<RankedTensorType> (x->get ().getType ());
        SmallVector<int64_t> shape;
        SmallVector<AffineExpr> exprs;

        for (unsigned i = 0; i < map.getNumResults (); ++i)
        {
            if (i == at)
                continue;

            shape.push_back (ty.getDimSize (i));
            exprs.push_back (map.getResult (i));
        }

        shape.push_back (int64_t (llvm::divideCeil (length, 64)));
        exprs.push_back (dim);
        Value empty = tensor::EmptyOp::create (b, loc, shape, b.getI64Type ());

        inputs.push_back (
            WordsOp::create (b, loc, empty.getType (), x->get (), empty, at)
                .getResult ());

        maps.push_back (
            AffineMap::get (map.getNumDims (), 0, exprs, b.getContext ()));
    }

    maps.push_back (get_output_map (op));

    b.replaceOpWithNewOp<linalg::GenericOp> (
        op, op->getResultTypes (), inputs, op.getDpsInits (), maps,
        op.getIteratorTypesArray (),
        [&] (OpBuilder &b, Location loc, ValueRange args)
        {
            llvm::DenseMap<Value, Value> words;

            for (auto [bit, word] : llvm::zip (op.getRegionInputArgs (), args))
                words[bit] = word;

            Value bits = build_logic (b, loc, term, words);
            Value n = math::CtPopOp::create (b, loc, bits);
            unsigned width = term.getType ().getIntOrFloatBitWidth ();

            if (width < 64)
                n = arith::TruncIOp::create (b, loc, term.getType (), n);
            else if (width > 64)
                n = arith::ExtUIOp::create (b, loc, term.getType (), n);

            linalg::YieldOp::create (
                b, loc,
                arith::AddIOp::create (b, loc, args.back (), n).getResult ());
        });

    return success ();
}

/* Counts of bits are 64 bits wide in the processor.  Add them up like
   this, and only make the sums smaller.  */
LogicalResult
widen_counts (linalg::GenericOp op, PatternRewriter &b)
{
    constexpr int64_t least = 32;

    if (op.getNumReductionLoops () != 1 || op.getNumDpsInits () != 1
        || !op.getNumParallelLoops () || !op.hasPureTensorSemantics ()
        || !has_known_loops (op))
        return failure ();

    Value init = op.getDpsInits ()[0], term = get_addend (op);
    auto less = term ? term.getDefiningOp<arith::TruncIOp> () : nullptr;

    if (!less || !less.getIn ().getDefiningOp<math::CtPopOp> ()
        || !less.getIn ().getType ().isInteger (64))
        return failure ();

    SmallVector<unsigned> reduced = get_dims (op).reduced;
    AffineMap map = get_output_map (op);

    if (op.getStaticLoopRanges ()[reduced[0]] < least
        || reduced[0] != op.getNumLoops () - 1
        || map
               != b.getMultiDimIdentityMap (op.getNumLoops ())
                      .getMajorSubMap (op.getNumParallelLoops ()))
        return failure ();

    Location loc = op.getLoc ();
    auto ty = cast<RankedTensorType> (init.getType ());
    Value zero = arith::ConstantIntOp::create (b, loc, 0, 64);

    Value empty
        = tensor::EmptyOp::create (b, loc, ty.getShape (), b.getI64Type ());

    Value start = linalg::FillOp::create (b, loc, zero, empty).getResult (0);
    auto wide = linalg::GenericOp::create (
        b, loc, start.getType (), op.getDpsInputs (), start,
        op.getIndexingMapsArray (), op.getIteratorTypesArray (),
        [&] (OpBuilder &b, Location loc, ValueRange args)
        {
            IRMapping map;

            map.map (op.getBlock ()->getArguments (), args);
            Value old = op.getRegionOutputArgs ()[0];

            for (Operation &x : op.getBlock ()->without_terminator ())
            {
                if (&x != less && !llvm::is_contained (x.getOperands (), old))
                    b.clone (x, map);
            }

            Value v = map.lookup (less.getIn ());

            linalg::YieldOp::create (
                b, loc,
                arith::AddIOp::create (b, loc, args.back (), v).getResult ());
        });

    unsigned rank = unsigned (ty.getRank ());

    SmallVector<AffineMap> maps (2, b.getMultiDimIdentityMap (rank));
    SmallVector<utils::IteratorType> loops (rank,
                                            utils::IteratorType::parallel);

    auto fill = init.getDefiningOp<linalg::FillOp> ();
    bool is_new = fill && matchPattern (fill.getInputs ()[0], m_Zero ());
    Value out = is_new ? tensor::EmptyOp::create (b, loc, ty.getShape (),
                                                  ty.getElementType ())
                             .getResult ()
                       : init;

    b.replaceOpWithNewOp<linalg::GenericOp> (
        op, ty, wide.getResult (0), out, maps, loops,
        [&] (OpBuilder &b, Location loc, ValueRange args)
        {
            Value v = arith::TruncIOp::create (b, loc, ty.getElementType (),
                                               args[0]);

            if (!is_new)
                v = arith::AddIOp::create (b, loc, args[1], v);

            linalg::YieldOp::create (b, loc, v);
        });

    return success ();
}

}

LogicalResult
count_bits (func::FuncOp func, const yo_target_t &)
{
    RewritePatternSet set (func.getContext ());
    set.add (count_words);

    return applyPatternsGreedily (func, std::move (set));
}

LogicalResult
widen_sums (func::FuncOp func, const yo_target_t &)
{
    RewritePatternSet set (func.getContext ());
    set.add (widen_counts);

    return applyPatternsGreedily (func, std::move (set));
}

}
