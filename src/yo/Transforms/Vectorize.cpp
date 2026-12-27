//===- Vectorize.cpp - Vectors --------------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The first pass turns operations that were cut to the size of registers into
// operations on vectors with several dimensions, and keeps sums in registers
// while a loop runs. The second one, after the tensors became memory, breaks
// these vectors into those that the processor has.
//
//===----------------------------------------------------------------------===//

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
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"

using namespace mlir;

namespace yo {

namespace {

/// A sum of loops, of which all but one have a single iteration, is that loop.
/// Without the others, MLIR can make vectors of \p Op.
void dropUnitDims(linalg::LinalgOp Op) {
  auto Generic = dyn_cast<linalg::GenericOp>(Op.getOperation());
  if (!Generic)
    return;

  Builder B(Op.getContext());
  SmallVector<AffineExpr> Dims;
  for (auto [I, N] : llvm::enumerate(Op.getStaticLoopRanges()))
    Dims.push_back(N == 1 ? B.getAffineConstantExpr(0)
                          : B.getAffineDimExpr(unsigned(I)));

  auto Maps =
      llvm::map_to_vector(Op.getIndexingMapsArray(), [&](AffineMap Map) {
        SmallVector<AffineExpr> Out;
        for (AffineExpr X : Map.getResults()) {
          AffineExpr Less = X.replaceDims(Dims);
          Out.push_back(
              !isa<AffineDimExpr>(X) && isa<AffineDimExpr>(Less) ? Less : X);
        }
        return AffineMap::get(Map.getNumDims(), 0, Out, Map.getContext());
      });
  Generic.setIndexingMapsAttr(B.getAffineMapArrayAttr(Maps));
}

struct VectorizeLoops
    : PassWrapper<VectorizeLoops, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorizeLoops)

  StringRef getArgument() const final { return "yo-vector"; }
  StringRef getDescription() const final { return "Make vectors"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<vector::VectorDialect>();
  }

  void runOnOperation() final {
    func::FuncOp Func = getOperation();
    MLIRContext *C = &getContext();
    IRRewriter B(C);
    SmallVector<Operation *> All;

    Func.walk([&](linalg::LinalgOp Op) {
      if (Op->hasAttr(mark::Small))
        All.push_back(Op);
    });
    if (All.empty())
      return;

    // What cannot become a vector stays, and becomes loops later.
    for (Operation *Op : All) {
      Op->removeAttr(mark::Small);
      if (cast<linalg::LinalgOp>(Op).hasDynamicShape())
        continue;
      dropUnitDims(cast<linalg::LinalgOp>(Op));
      B.setInsertionPoint(Op);
      auto Done = linalg::vectorize(B, Op);
      if (succeeded(Done))
        B.replaceOp(Op, Done->replacements);
    }

    RewritePatternSet Set(C);
    tensor::populateFoldTensorSubsetIntoVectorTransferPatterns(Set);
    vector::TransferReadOp::getCanonicalizationPatterns(Set, C);
    vector::TransferWriteOp::getCanonicalizationPatterns(Set, C);
    vector::MultiDimReductionOp::getCanonicalizationPatterns(Set, C);
    // Conversions move before the copies of a number to all lanes, so that what
    // is left are products.
    vector::populateVectorTransferPermutationMapLoweringPatterns(Set);
    vector::populateSinkVectorOpsPatterns(Set);
    vector::populateVectorReductionToContractPatterns(Set);
    if (failed(applyPatternsGreedily(Func, std::move(Set))))
      return signalPassFailure();

    // A distributed loop may have no iteration in this call. Then it must not
    // write, so that results stay inside.
    Func.walk([&](scf::ForOp Loop) {
      moveLoopInvariantCode(Loop);
      if (getConstantIntValue(Loop.getLowerBound()) &&
          getConstantIntValue(Loop.getUpperBound()))
        hoistLoopInvariantSubsets(B, Loop);
    });
  }
};

/// Combine the lanes of each row on their own. MLIR would turn the rows into
/// columns first, which takes longer than the sums.
struct ReduceRows : OpRewritePattern<vector::MultiDimReductionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::MultiDimReductionOp Op,
                                PatternRewriter &B) const final {
    VectorType Ty = Op.getSourceVectorType();
    auto To = dyn_cast<VectorType>(Op.getDestType());
    if (Ty.getRank() != 2 || !To || To.getRank() != 1 || Op.isReducedDim(0) ||
        !Op.isReducedDim(1) || Ty.isScalable())
      return failure();

    Location Loc = Op.getLoc();
    auto Flags = Op.getKind() == vector::CombiningKind::ADD ||
                         Op.getKind() == vector::CombiningKind::MUL
                     ? arith::FastMathFlags::reassoc
                     : arith::FastMathFlags::none;
    Value Out = ub::PoisonOp::create(B, Loc, To);
    for (int64_t Row = 0; Row < Ty.getDimSize(0); ++Row) {
      Value Lanes = vector::ExtractOp::create(B, Loc, Op.getSource(), Row);
      Value Start = vector::ExtractOp::create(B, Loc, Op.getAcc(), Row);
      Value Sum = vector::ReductionOp::create(B, Loc, Op.getKind(), Lanes,
                                              Start, Flags);
      Out = vector::InsertOp::create(B, Loc, Sum, Out, Row);
    }
    B.replaceOp(Op, Out);
    return success();
  }
};

struct SplitVectors : PassWrapper<SplitVectors, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SplitVectors)

  StringRef getArgument() const final { return "yo-lanes"; }
  StringRef getDescription() const final { return "Lower vectors"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<LLVM::LLVMDialect, ub::UBDialect, vector::VectorDialect,
             x86::X86Dialect>();
  }

  void runOnOperation() final {
    func::FuncOp Func = getOperation();
    MLIRContext *C = &getContext();

    RewritePatternSet Products(C);
    vector::populateVectorContractLoweringPatterns(
        Products, vector::VectorContractLowering::OuterProduct);
    vector::populateVectorOuterProductLoweringPatterns(Products);
    if (failed(applyPatternsGreedily(Func, std::move(Products))))
      return signalPassFailure();

    RewritePatternSet Sums(C);
    Sums.add<ReduceRows>(C, /*benefit=*/10);
    auto Inner = vector::VectorMultiReductionLowering::InnerParallel;
    vector::populateVectorMultiReductionReorderPatterns(Sums, Inner);
    vector::populateVectorMultiReductionFlatteningPatterns(Sums, Inner);
    vector::populateVectorMultiReductionUnrollingPatterns(Sums, Inner);
    vector::populateVectorTransferPermutationMapLoweringPatterns(Sums);
    if (failed(applyPatternsGreedily(Func, std::move(Sums))))
      return signalPassFailure();

    RewritePatternSet Set(C);
    VectorTransferToSCFOptions Options;
    Options.enableFullUnroll();
    populateVectorToSCFConversionPatterns(Set, Options);
    vector::populateVectorTransferLoweringPatterns(Set, 1);
    vector::populateVectorTransposeLoweringPatterns(
        Set, vector::VectorTransposeLowering::Shuffle1D);
    vector::populateVectorBroadcastLoweringPatterns(Set);
    vector::populateVectorShapeCastLoweringPatterns(Set);

    auto Squares = x86::avx2::LoweringOptions().setTransposeOptions(
        x86::avx2::TransposeLoweringOptions().lower8x8xf32());
    x86::avx2::populateSpecializedTransposeLoweringPatterns(Set, Squares);

    if (failed(applyPatternsGreedily(Func, std::move(Set))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createVectorizePass() {
  return std::make_unique<VectorizeLoops>();
}

std::unique_ptr<Pass> createSplitVectorsPass() {
  return std::make_unique<SplitVectors>();
}

} // namespace yo
