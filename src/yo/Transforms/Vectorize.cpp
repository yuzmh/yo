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
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "llvm/TargetParser/Triple.h"

using namespace mlir;

namespace yo {

namespace {

/// Remove the loops of \p Op with one iteration, and return what is left. They
/// would become lanes of their own, between those that belong together.
linalg::LinalgOp dropUnitLoops(IRRewriter &B, linalg::LinalgOp Op) {
  auto Generic = dyn_cast<linalg::GenericOp>(Op.getOperation());
  if (!Generic)
    return Op;
  linalg::ControlDropUnitDims Options;
  Options.rankReductionStrategy =
      linalg::ControlDropUnitDims::RankReductionStrategy::ExtractInsertSlice;
  auto Less = linalg::dropUnitDims(B, Generic, Options);
  if (failed(Less) || Less->resultOp == Generic)
    return Op;
  B.replaceOp(Op, Less->replacements);
  return cast<linalg::LinalgOp>(Less->resultOp.getOperation());
}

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

/// Read a number that all lanes have once.
struct ReadOnce : OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransferReadOp Op,
                                PatternRewriter &B) const final {
    AffineMap Map = Op.getPermutationMap();
    if (Map.getNumResults() != 1 ||
        !isa<AffineConstantExpr>(Map.getResult(0)) || Op.getMask() ||
        Op.hasOutOfBoundsDim() || !isa<MemRefType>(Op.getBase().getType()))
      return failure();
    Value One =
        memref::LoadOp::create(B, Op.getLoc(), Op.getBase(), Op.getIndices());
    B.replaceOpWithNewOp<vector::BroadcastOp>(Op, Op.getVectorType(), One);
    return success();
  }
};

/// Do a few iterations of the innermost sums at once, so that one instruction
/// reads neighbors of all of them, and at least 64 bits.
void unrollSums(func::FuncOp Func) {
  SmallVector<std::pair<scf::ForOp, uint64_t>> All;
  Func.walk([&](scf::ForOp Loop) {
    if (!Loop.getNumRegionIterArgs() || !getConstantIntValue(Loop.getStep()) ||
        llvm::any_of(*Loop.getBody(),
                     [](Operation &Op) { return Op.getNumRegions() != 0; }))
      return;
    unsigned Bits = 32;
    Loop.walk([&](Operation *Op) {
      if (isa<memref::LoadOp, vector::TransferReadOp>(Op))
        Bits = std::min(
            Bits,
            getElementTypeOrSelf(Op->getOperand(0)).getIntOrFloatBitWidth());
    });
    uint64_t Factor = 64 / std::max(Bits, 8u);
    auto Count = Loop.getStaticTripCount();
    if (!Count || Count->getZExtValue() >= Factor)
      All.push_back({Loop, Factor});
  });
  for (auto [Loop, Factor] : All)
    (void)loopUnrollByFactor(Loop, Factor);
}

} // namespace

LogicalResult vectorizeLoops(func::FuncOp Func, const TargetInfo &) {
  MLIRContext *C = Func.getContext();
  IRRewriter B(C);
  SmallVector<Operation *> All;

  Func.walk([&](linalg::LinalgOp Op) {
    if (Op->hasAttr(mark::Small))
      All.push_back(Op);
  });
  if (All.empty())
    return success();

  // What cannot become a vector stays, and becomes loops later.
  for (Operation *Op : All) {
    Op->removeAttr(mark::Small);
    if (cast<linalg::LinalgOp>(Op).hasDynamicShape())
      continue;
    B.setInsertionPoint(Op);
    linalg::LinalgOp Less = dropUnitLoops(B, cast<linalg::LinalgOp>(Op));
    auto Done = linalg::vectorize(B, Less);
    if (succeeded(Done))
      B.replaceOp(Less, Done->replacements);
  }

  RewritePatternSet Parts(C);
  tensor::populateFoldTensorSubsetIntoVectorTransferPatterns(Parts);
  vector::TransferReadOp::getCanonicalizationPatterns(Parts, C);
  vector::TransferWriteOp::getCanonicalizationPatterns(Parts, C);
  if (failed(applyPatternsGreedily(Func, std::move(Parts))))
    return failure();

  // Keep sums in registers. A distributed loop may have no iteration in this
  // call. Then it must not write, so that results stay inside. These loops do
  // not start with a constant.
  Func.walk([&](scf::ForOp Loop) {
    moveLoopInvariantCode(Loop);
    if (getConstantIntValue(Loop.getLowerBound()))
      hoistLoopInvariantSubsets(B, Loop);
  });

  // Conversions move before the copies of a number to all lanes, so that what
  // is left are products.
  RewritePatternSet Set(C);
  vector::MultiDimReductionOp::getCanonicalizationPatterns(Set, C);
  vector::populateVectorTransferPermutationMapLoweringPatterns(Set);
  vector::populateSinkVectorOpsPatterns(Set);
  vector::populateVectorReductionToContractPatterns(Set);
  return applyPatternsGreedily(Func, std::move(Set));
}

LogicalResult splitVectors(func::FuncOp Func, const TargetInfo &Target) {
  MLIRContext *C = Func.getContext();
  if (Target.IsGPU)
    unrollSums(Func);

  RewritePatternSet Products(C);
  vector::populateVectorContractLoweringPatterns(
      Products, vector::VectorContractLowering::OuterProduct);
  vector::populateVectorOuterProductLoweringPatterns(Products);
  if (failed(applyPatternsGreedily(Func, std::move(Products))))
    return failure();

  RewritePatternSet Sums(C);
  Sums.add<ReduceRows>(C, /*benefit=*/10);
  auto Inner = vector::VectorMultiReductionLowering::InnerParallel;
  vector::populateVectorMultiReductionReorderPatterns(Sums, Inner);
  vector::populateVectorMultiReductionFlatteningPatterns(Sums, Inner);
  vector::populateVectorMultiReductionUnrollingPatterns(Sums, Inner);
  vector::populateVectorTransferPermutationMapLoweringPatterns(Sums);
  if (failed(applyPatternsGreedily(Func, std::move(Sums))))
    return failure();

  RewritePatternSet Set(C);
  Set.add<ReadOnce>(C, /*benefit=*/10);
  VectorTransferToSCFOptions Options;
  Options.enableFullUnroll();
  populateVectorToSCFConversionPatterns(Set, Options);
  vector::populateVectorTransferLoweringPatterns(Set, 1);
  vector::populateVectorTransposeLoweringPatterns(
      Set, vector::VectorTransposeLowering::Shuffle1D);
  vector::populateVectorBroadcastLoweringPatterns(Set);
  vector::populateVectorShapeCastLoweringPatterns(Set);

  if (llvm::Triple(Target.Triple).isX86()) {
    auto Squares = x86::avx2::LoweringOptions().setTransposeOptions(
        x86::avx2::TransposeLoweringOptions().lower8x8xf32());
    x86::avx2::populateSpecializedTransposeLoweringPatterns(Set, Squares);
  }

  return applyPatternsGreedily(Func, std::move(Set));
}

} // namespace yo
