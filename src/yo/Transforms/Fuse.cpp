//===- Fuse.cpp - Join computations ---------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A tensor that is only read once does not need memory: its computation moves
// into the loops of its reader. MLIR does the rewrite, and this file decides
// when it pays.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/Shapes.h"
#include "yo/Transforms/Tiling.h"

using namespace mlir;

namespace yo {

namespace {

/// Return about how many cycles an element of \p Op takes to compute.
int64_t getCost(linalg::LinalgOp Op) {
  int64_t Cost = 0;

  for (Operation &X : Op.getBlock()->without_terminator()) {
    if (isa<math::MathDialect>(X.getDialect()) && !isa<math::AbsFOp>(X))
      Cost += 20;
    else if (isa<arith::DivFOp, arith::RemFOp, arith::DivSIOp, arith::DivUIOp,
                 arith::RemSIOp, arith::RemUIOp>(X))
      Cost += 10;
    else if (isa<tensor::ExtractOp>(X))
      Cost += 4;
    else
      Cost += 1;
  }

  return Cost;
}

/// Return about how many cycles of computation take as long as a store and a
/// load of an element of \p Op.
int64_t getMemoryCost(linalg::LinalgOp Op, bool IsGPU) {
  // A GPU has many more units for each byte of its memory. But few of them are
  // for long numbers, and reading several operands again takes as long.
  constexpr int64_t MostInputs = 2;
  if (IsGPU && Op.getNumDpsInputs() <= MostInputs &&
      getElementTypeOrSelf(Op.getDpsInits()[0]).getIntOrFloatBitWidth() <= 32)
    return 64;
  return 4;
}

/// Return whether the producer of \p Operand should move into its reader.
bool shouldFuse(OpOperand *Operand, bool IsGPU) {
  auto Maker = Operand->get().getDefiningOp<linalg::LinalgOp>();
  auto Reader = cast<linalg::LinalgOp>(Operand->getOwner());

  // More operands than this do not fit into the registers.
  constexpr int64_t Most = 12;

  if (!Maker || Maker.getNumDpsInputs() + Reader.getNumDpsInputs() > Most)
    return false;

  int64_t Uses = std::distance(Maker->use_begin(), Maker->use_end());
  int64_t Again =
      std::max(getNumIterations(Reader) / getNumIterations(Maker), int64_t(1));

  if (Uses * Again == 1)
    return true;

  // A product that reads each element many times would compute it as often in
  // its innermost loop, where only conversions are free.
  constexpr int64_t Many = 16;
  if (Again >= Many && Reader.getNumReductionLoops() &&
      llvm::any_of(Maker.getBlock()->without_terminator(), [](Operation &X) {
        return !isa<CastOpInterface, arith::ConstantOp>(X);
      }))
    return false;
  return getCost(Maker) <= getMemoryCost(Maker, IsGPU);
}

/// Sums over several axes of a product, which all operands have next to each
/// other, are one longer sum.
struct JoinSums : OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp Op,
                                PatternRewriter &B) const final {
    if (Op.getNumReductionLoops() < 2 || Op.getNumDpsInputs() < 2 ||
        Op.getNumDpsInits() != 1 || !Op.getNumParallelLoops() ||
        !Op.hasPureTensorSemantics() || !hasPlainBody(Op))
      return failure();
    SmallVector<unsigned> Reduced;
    Op.getReductionDims(Reduced);
    for (size_t I = 0; I + 1 < Reduced.size(); ++I) {
      ReassociationIndices Pair = {int64_t(Reduced[I]),
                                   int64_t(Reduced[I + 1])};
      if (Pair[1] != Pair[0] + 1 ||
          !linalg::areDimSequencesPreserved(Op.getIndexingMapsArray(), Pair))
        continue;
      auto Done = linalg::collapseOpIterationDims(Op, Pair, B);
      if (failed(Done))
        return failure();
      B.replaceOp(Op, Done->results);
      return success();
    }
    return failure();
  }
};

struct FuseLoops : PassWrapper<FuseLoops, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseLoops)

  TargetInfo Target;

  explicit FuseLoops(const TargetInfo &Target) : Target(Target) {}

  StringRef getArgument() const final { return "yo-fuse"; }
  StringRef getDescription() const final { return "Join computations"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<affine::AffineDialect, math::MathDialect>();
  }

  void runOnOperation() final {
    MLIRContext *C = &getContext();

    RewritePatternSet Join(C);
    auto ShouldFuse = [IsGPU = Target.IsGPU](OpOperand *X) {
      return shouldFuse(X, IsGPU);
    };
    linalg::populateElementwiseOpsFusionPatterns(Join, ShouldFuse);
    linalg::populateConstantFoldLinalgOperations(Join, ShouldFuse);
    linalg::populateInlineConstantOperandsPatterns(Join);
    linalg::GenericOp::getCanonicalizationPatterns(Join, C);
    tensor::ExtractSliceOp::getCanonicalizationPatterns(Join, C);
    tensor::ExtractOp::getCanonicalizationPatterns(Join, C);

    if (failed(applyPatternsGreedily(getOperation(), std::move(Join))))
      return signalPassFailure();
    if (Target.IsGPU)
      return;

    RewritePatternSet Sums(C);
    Sums.add<JoinSums>(C);
    if (failed(applyPatternsGreedily(getOperation(), std::move(Sums))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createFusePass(const TargetInfo &Target) {
  return std::make_unique<FuseLoops>(Target);
}

} // namespace yo
