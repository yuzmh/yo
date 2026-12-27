/* Vectors.
   SPDX-License-Identifier: MIT

   The first pass turns operations that were cut to the size of registers into
   operations on vectors with several dimensions, and keeps sums in registers
   while a loop runs.  The second one, after the tensors became memory, breaks
   these vectors into those that the processor has.  */

#include "gen.h"

#include "ir.h"

#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Hoisting.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Dialect/X86/Transforms.h"
#include "mlir/Dialect/X86/X86Dialect.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"

using namespace mlir;

namespace yo {

namespace {

/* A sum of loops, of which all but one have a single iteration, is that loop.
   Without the others, MLIR can make vectors of OP.  */
void dropunits(linalg::LinalgOp op)
{
    auto generic = dyn_cast<linalg::GenericOp>(op.getOperation());
    if (!generic)
        return;

    Builder b(op.getContext());
    SmallVector<AffineExpr> dims;
    for (auto [i, n] : llvm::enumerate(op.getStaticLoopRanges()))
        dims.push_back(n == 1 ? b.getAffineConstantExpr(0)
                              : b.getAffineDimExpr(unsigned(i)));

    auto maps = llvm::map_to_vector(op.getIndexingMapsArray(), [&](AffineMap map) {
        SmallVector<AffineExpr> out;
        for (AffineExpr x : map.getResults()) {
            AffineExpr less = x.replaceDims(dims);
            out.push_back(!isa<AffineDimExpr>(x) && isa<AffineDimExpr>(less)
                              ? less : x);
        }
        return AffineMap::get(map.getNumDims(), 0, out, map.getContext());
    });
    generic.setIndexingMapsAttr(b.getAffineMapArrayAttr(maps));
}

struct Vectorize : PassWrapper<Vectorize, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Vectorize)

    StringRef getArgument() const final { return "yo-vector"; }
    StringRef getDescription() const final { return "Make vectors"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<vector::VectorDialect>();
    }

    void runOnOperation() final
    {
        func::FuncOp func = getOperation();
        MLIRContext *c = &getContext();
        IRRewriter b(c);
        SmallVector<Operation *> all;

        func.walk([&](linalg::LinalgOp op) {
            if (op->hasAttr(mark::small))
                all.push_back(op);
        });
        if (all.empty())
            return;

        /* What cannot become a vector stays, and becomes loops later.  */
        for (Operation *op : all) {
            op->removeAttr(mark::small);
            if (cast<linalg::LinalgOp>(op).hasDynamicShape())
                continue;
            dropunits(cast<linalg::LinalgOp>(op));
            b.setInsertionPoint(op);
            auto done = linalg::vectorize(b, op);
            if (succeeded(done))
                b.replaceOp(op, done->replacements);
        }

        RewritePatternSet set(c);
        tensor::populateFoldTensorSubsetIntoVectorTransferPatterns(set);
        vector::TransferReadOp::getCanonicalizationPatterns(set, c);
        vector::TransferWriteOp::getCanonicalizationPatterns(set, c);
        vector::MultiDimReductionOp::getCanonicalizationPatterns(set, c);
        /* Conversions move before the copies of a number to all lanes, so that
           what is left are products.  */
        vector::populateVectorTransferPermutationMapLoweringPatterns(set);
        vector::populateSinkVectorOpsPatterns(set);
        vector::populateVectorReductionToContractPatterns(set);
        if (failed(applyPatternsGreedily(func, std::move(set))))
            return signalPassFailure();

        /* A distributed loop may have no iteration in this call.  Then it must
           not write, so that results stay inside.  */
        func.walk([&](scf::ForOp loop) {
            moveLoopInvariantCode(loop);
            if (getConstantIntValue(loop.getLowerBound()) &&
                getConstantIntValue(loop.getUpperBound()))
                hoistLoopInvariantSubsets(b, loop);
        });
    }
};

struct Lanes : PassWrapper<Lanes, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Lanes)

    StringRef getArgument() const final { return "yo-lanes"; }
    StringRef getDescription() const final { return "Lower vectors"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<LLVM::LLVMDialect, ub::UBDialect, vector::VectorDialect,
                 x86::X86Dialect>();
    }

    void runOnOperation() final
    {
        func::FuncOp func = getOperation();
        MLIRContext *c = &getContext();

        RewritePatternSet products(c);
        vector::populateVectorContractLoweringPatterns(
            products, vector::VectorContractLowering::OuterProduct);
        vector::populateVectorOuterProductLoweringPatterns(products);
        if (failed(applyPatternsGreedily(func, std::move(products))))
            return signalPassFailure();

        RewritePatternSet sums(c);
        auto inner = vector::VectorMultiReductionLowering::InnerParallel;
        vector::populateVectorMultiReductionReorderPatterns(sums, inner);
        vector::populateVectorMultiReductionFlatteningPatterns(sums, inner);
        vector::populateVectorMultiReductionUnrollingPatterns(sums, inner);
        vector::populateVectorTransferPermutationMapLoweringPatterns(sums);
        if (failed(applyPatternsGreedily(func, std::move(sums))))
            return signalPassFailure();

        RewritePatternSet set(c);
        VectorTransferToSCFOptions options;
        options.enableFullUnroll();
        populateVectorToSCFConversionPatterns(set, options);
        vector::populateVectorTransferLoweringPatterns(set, 1);
        vector::populateVectorTransposeLoweringPatterns(
            set, vector::VectorTransposeLowering::Shuffle1D);
        vector::populateVectorBroadcastLoweringPatterns(set);
        vector::populateVectorShapeCastLoweringPatterns(set);

        auto squares = x86::avx2::LoweringOptions().setTransposeOptions(
            x86::avx2::TransposeLoweringOptions().lower8x8xf32());
        x86::avx2::populateSpecializedTransposeLoweringPatterns(set, squares);

        if (failed(applyPatternsGreedily(func, std::move(set))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> newvector()
{
    return std::make_unique<Vectorize>();
}

std::unique_ptr<Pass> newlanes()
{
    return std::make_unique<Lanes>();
}

} // namespace yo
