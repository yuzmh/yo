/* vectors.cc - Vectors.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The first pass turns operations that were cut to the size of registers
   into operations on vectors with several dimensions, and keeps sums in
   registers while a loop runs.  The second one, after the tensors became
   memory, breaks these vectors into those that the processor has.  */

#include "ir/ir.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Hoisting.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Dialect/X86/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "pass/pass.h"
#include "pass/shapes.h"
#include "pass/tiling.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Turn OP into operations on vectors.  What cannot become a vector stays, and
   becomes loops later.  */
void
vectorize (IRRewriter &b, linalg::LinalgOp op)
{
    if (op.hasDynamicShape ())
        return;

    b.setInsertionPoint (op);

    /* Loops with one iteration would become lanes of their own, between those
       that belong together.  */
    if (auto generic = dyn_cast<linalg::GenericOp> (op.getOperation ()))
    {
        linalg::ControlDropUnitDims options;

        options.rankReductionStrategy = linalg::ControlDropUnitDims::
            RankReductionStrategy::ExtractInsertSlice;

        auto less = linalg::dropUnitDims (b, generic, options);

        if (succeeded (less) && less->resultOp != generic)
        {
            b.replaceOp (op, less->replacements);
            op = cast<linalg::LinalgOp> (less->resultOp.getOperation ());
        }
    }

    auto done = linalg::vectorize (b, op);

    if (succeeded (done))
        b.replaceOp (op, done->replacements);
}

/* Combine the lanes of each row on their own.  MLIR would turn the rows
   into columns first, which takes longer than the sums.  */
LogicalResult
reduce_rows (vector::MultiDimReductionOp op, PatternRewriter &b)
{
    VectorType ty = op.getSourceVectorType ();

    if (ty.getRank () != 2 || op.isReducedDim (0) || !op.isReducedDim (1))
        return failure ();

    Location loc = op.getLoc ();
    auto flags = op.getKind () == vector::CombiningKind::ADD
                         || op.getKind () == vector::CombiningKind::MUL
                     ? arith::FastMathFlags::reassoc
                     : arith::FastMathFlags::none;

    Value out = ub::PoisonOp::create (b, loc, op.getType ());

    for (int64_t row = 0; row < ty.getDimSize (0); row++)
    {
        Value lanes = vector::ExtractOp::create (b, loc, op.getSource (), row);
        Value start = vector::ExtractOp::create (b, loc, op.getAcc (), row);
        Value sum = vector::ReductionOp::create (b, loc, op.getKind (), lanes,
                                                 start, flags);

        out = vector::InsertOp::create (b, loc, sum, out, row);
    }

    b.replaceOp (op, out);

    return success ();
}

/* Return whether LOOP is so short that all iterations can follow one another,
   and compares its index.  Then most of these comparisons go away.  */
bool
is_decided (scf::ForOp loop)
{
    auto count = loop.getStaticTripCount ();

    return count && count->ule (64)
           && llvm::any_of (
               loop.getInductionVar ().getUsers (), [] (Operation *x)
               { return isa<arith::CmpIOp, vector::BroadcastOp> (x); });
}

/* Unroll the innermost sums that compare their index.  On a GPU, do a few
   iterations of the others at once, so that one instruction reads neighbors of
   all of them, and at least 128 bits.  */
void
unroll_sums (func::FuncOp func, bool is_gpu)
{
    auto is_innermost = [] (scf::ForOp loop)
    {
        return llvm::none_of (*loop.getBody (), [] (Operation &op)
                              { return op.getNumRegions (); });
    };

    for (auto loop : collect<scf::ForOp> (func, is_innermost))
    {
        unsigned bits = 32;

        if (!loop.getNumRegionIterArgs ()
            || !getConstantIntValue (loop.getStep ()))
            continue;

        if (is_decided (loop))
        {
            (void)loopUnrollFull (loop);
            continue;
        }

        if (!is_gpu)
            continue;

        for (Operation &op : *loop.getBody ())
        {
            if (isa<memref::LoadOp, vector::TransferReadOp> (op))
                bits = std::min (bits, getElementTypeOrSelf (op.getOperand (0))
                                           .getIntOrFloatBitWidth ());
        }

        uint64_t factor = 128 / std::max (bits, 8u);
        auto count = loop.getStaticTripCount ();

        if (!count || count->getZExtValue () >= factor)
            (void)loopUnrollByFactor (loop, factor);
    }
}

}

/* Turn the marked operations of FUNC into vectors with several dimensions.
   This fails if the rewrites do not come to an end.  */
LogicalResult
vectorize_loops (func::FuncOp func, const yo_target_t &)
{
    MLIRContext *c = func.getContext ();

    IRRewriter b (c);
    auto all = find_marked (func, mark::small);

    if (all.empty ())
        return success ();

    for (auto op : all)
    {
        op->removeAttr (mark::small);
        vectorize (b, op);
    }

    RewritePatternSet parts (c);
    tensor::populateFoldTensorSubsetIntoVectorTransferPatterns (parts);
    vector::TransferReadOp::getCanonicalizationPatterns (parts, c);
    vector::TransferWriteOp::getCanonicalizationPatterns (parts, c);

    if (failed (applyPatternsGreedily (func, std::move (parts))))
        return failure ();

    /* Keep sums in registers.  A distributed loop may have no iteration in
       this call.  Then it must not write, so that results stay inside.
       These loops do not start with a constant.  */
    func.walk (
        [&] (scf::ForOp loop)
        {
            moveLoopInvariantCode (loop);

            if (getConstantIntValue (loop.getLowerBound ()))
                hoistLoopInvariantSubsets (b, loop);
        });

    /* Conversions move before the copies of a number to all lanes, so that
       what is left are products.  */
    RewritePatternSet set (c);
    vector::MultiDimReductionOp::getCanonicalizationPatterns (set, c);
    vector::populateVectorTransferPermutationMapLoweringPatterns (set);
    vector::populateSinkVectorOpsPatterns (set);
    vector::populateVectorReductionToContractPatterns (set);

    return applyPatternsGreedily (func, std::move (set));
}

/* Break the vectors of FUNC into those that TARGET has.  This fails if the
   rewrites do not come to an end.  */
LogicalResult
split_vectors (func::FuncOp func, const yo_target_t &target)
{
    MLIRContext *c = func.getContext ();

    unroll_sums (func, target.isgpu);

    RewritePatternSet products (c);
    vector::populateVectorContractLoweringPatterns (
        products, vector::VectorContractLowering::OuterProduct);

    vector::populateVectorOuterProductLoweringPatterns (products);

    if (failed (applyPatternsGreedily (func, std::move (products))))
        return failure ();

    RewritePatternSet sums (c);
    sums.add (reduce_rows, /*benefit=*/10);
    auto inner = vector::VectorMultiReductionLowering::InnerParallel;

    vector::populateVectorMultiReductionReorderPatterns (sums, inner);
    vector::populateVectorMultiReductionFlatteningPatterns (sums, inner);
    vector::populateVectorMultiReductionUnrollingPatterns (sums, inner);
    vector::populateVectorTransferPermutationMapLoweringPatterns (sums);

    if (failed (applyPatternsGreedily (func, std::move (sums))))
        return failure ();

    RewritePatternSet set (c);
    VectorTransferToSCFOptions options;

    options.enableFullUnroll ();
    populateVectorToSCFConversionPatterns (set, options);
    vector::populateVectorTransferLoweringPatterns (set, 1);
    vector::populateVectorTransposeLoweringPatterns (
        set, vector::VectorTransposeLowering::Shuffle1D);

    vector::populateVectorStepLoweringPatterns (set);
    vector::populateVectorBroadcastLoweringPatterns (set);
    vector::populateVectorShapeCastLoweringPatterns (set);

    if (llvm::Triple (target.triple).isX86 ())
    {
        auto squares = x86::avx2::LoweringOptions ().setTransposeOptions (
            x86::avx2::TransposeLoweringOptions ().lower8x8xf32 ());

        x86::avx2::populateSpecializedTransposeLoweringPatterns (set, squares);
    }

    return applyPatternsGreedily (func, std::move (set));
}

}
