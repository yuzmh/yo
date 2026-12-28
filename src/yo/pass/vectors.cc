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
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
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
#include "mlir/Dialect/X86/X86Dialect.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "pass/pass.h"

using namespace mlir;

namespace yo
{

namespace
{

/* Remove the loops of OP with one iteration, and return what is left.
   They would become lanes of their own, between those that belong
   together.  */
linalg::LinalgOp
drop_unit_loops (IRRewriter &b, linalg::LinalgOp op)
{
    auto generic = dyn_cast<linalg::GenericOp> (op.getOperation ());

    if (!generic)
        return op;

    linalg::ControlDropUnitDims options;

    options.rankReductionStrategy = linalg::ControlDropUnitDims::
        RankReductionStrategy::ExtractInsertSlice;

    auto less = linalg::dropUnitDims (b, generic, options);

    if (failed (less) || less->resultOp == generic)
        return op;

    b.replaceOp (op, less->replacements);

    return cast<linalg::LinalgOp> (less->resultOp.getOperation ());
}

/* Combine the lanes of each row on their own.  MLIR would turn the rows
   into columns first, which takes longer than the sums.  */
LogicalResult
reduce_rows (vector::MultiDimReductionOp op, PatternRewriter &b)
{
    VectorType ty = op.getSourceVectorType ();
    auto to = dyn_cast<VectorType> (op.getDestType ());

    if (ty.getRank () != 2 || !to || to.getRank () != 1 || op.isReducedDim (0)
        || !op.isReducedDim (1) || ty.isScalable ())
        return failure ();

    Location loc = op.getLoc ();
    auto flags = op.getKind () == vector::CombiningKind::ADD
                         || op.getKind () == vector::CombiningKind::MUL
                     ? arith::FastMathFlags::reassoc
                     : arith::FastMathFlags::none;

    Value out = ub::PoisonOp::create (b, loc, to);

    for (int64_t row = 0; row < ty.getDimSize (0); ++row)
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

/* Read a number that all lanes have once.  */
LogicalResult
read_once (vector::TransferReadOp op, PatternRewriter &b)
{
    AffineMap map = op.getPermutationMap ();

    if (map.getNumResults () != 1
        || !isa<AffineConstantExpr> (map.getResult (0)) || op.getMask ()
        || op.hasOutOfBoundsDim ()
        || !isa<MemRefType> (op.getBase ().getType ()))
        return failure ();

    Value one = memref::LoadOp::create (b, op.getLoc (), op.getBase (),
                                        op.getIndices ());

    b.replaceOpWithNewOp<vector::BroadcastOp> (op, op.getVectorType (), one);

    return success ();
}

/* Do a few iterations of the innermost sums at once, so that one
   instruction reads neighbors of all of them, and at least 64 bits.  */
void
unroll_sums (func::FuncOp func)
{
    SmallVector<std::pair<scf::ForOp, uint64_t>> all;

    func.walk (
        [&] (scf::ForOp loop)
        {
            if (!loop.getNumRegionIterArgs ()
                || !getConstantIntValue (loop.getStep ())
                || llvm::any_of (*loop.getBody (), [] (Operation &op)
                                 { return op.getNumRegions () != 0; }))
                return;

            unsigned bits = 32;

            loop.walk (
                [&] (Operation *op)
                {
                    if (isa<memref::LoadOp, vector::TransferReadOp> (op))
                        bits = std::min (
                            bits, getElementTypeOrSelf (op->getOperand (0))
                                      .getIntOrFloatBitWidth ());
                });

            uint64_t factor = 64 / std::max (bits, 8u);
            auto count = loop.getStaticTripCount ();

            if (!count || count->getZExtValue () >= factor)
                all.push_back ({ loop, factor });
        });

    for (auto [loop, factor] : all)
        (void)loopUnrollByFactor (loop, factor);
}

}

LogicalResult
vectorize_loops (func::FuncOp func, const yo_target_t &)
{
    MLIRContext *c = func.getContext ();

    IRRewriter b (c);
    SmallVector<Operation *> all;

    func.walk (
        [&] (linalg::LinalgOp op)
        {
            if (op->hasAttr (mark::small))
                all.push_back (op);
        });

    if (all.empty ())
        return success ();

    /* What cannot become a vector stays, and becomes loops later.  */
    for (Operation *op : all)
    {
        op->removeAttr (mark::small);

        if (cast<linalg::LinalgOp> (op).hasDynamicShape ())
            continue;

        b.setInsertionPoint (op);
        linalg::LinalgOp less
            = drop_unit_loops (b, cast<linalg::LinalgOp> (op));

        auto done = linalg::vectorize (b, less);

        if (succeeded (done))
            b.replaceOp (less, done->replacements);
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

LogicalResult
split_vectors (func::FuncOp func, const yo_target_t &target)
{
    MLIRContext *c = func.getContext ();

    if (target.isgpu)
        unroll_sums (func);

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
    set.add (read_once, /*benefit=*/10);
    VectorTransferToSCFOptions options;

    options.enableFullUnroll ();
    populateVectorToSCFConversionPatterns (set, options);
    vector::populateVectorTransferLoweringPatterns (set, 1);
    vector::populateVectorTransposeLoweringPatterns (
        set, vector::VectorTransposeLowering::Shuffle1D);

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
