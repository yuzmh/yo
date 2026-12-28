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
LogicalResult joinSums(linalg::GenericOp Op, PatternRewriter &B) {
  if (Op.getNumReductionLoops() < 2 || Op.getNumDpsInputs() < 2 ||
      Op.getNumDpsInits() != 1 || !Op.getNumParallelLoops() ||
      !Op.hasPureTensorSemantics() || !hasPlainBody(Op))
    return failure();
  SmallVector<unsigned> Reduced = getDims(Op).Reduced;
  for (size_t I = 0; I + 1 < Reduced.size(); ++I) {
    ReassociationIndices Pair = {int64_t(Reduced[I]), int64_t(Reduced[I + 1])};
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

/// A producer that moves into a loop leaves its result there, even if nobody
/// uses it. Its tensor becomes an operand, which another rule removes unless
/// only it tells the length of a loop.
LogicalResult dropResult(linalg::GenericOp Op, PatternRewriter &B) {
  auto Dead = llvm::find_if(Op.getDpsInitsMutable(), [&](OpOperand &X) {
    return Op.getTiedOpResult(&X).use_empty() &&
           Op.getMatchingBlockArgument(&X).use_empty();
  });
  if (Op.getNumResults() < 2 || Dead == Op.getDpsInitsMutable().end() ||
      !Op.hasPureTensorSemantics())
    return failure();

  const unsigned Inputs = unsigned(Op.getNumDpsInputs());
  const unsigned Old = Dead->getOperandNumber(), Number = Old - Inputs;
  SmallVector<Value> In(Op.getDpsInputs()), Out(Op.getDpsInits());
  SmallVector<AffineMap> Maps = Op.getIndexingMapsArray();
  In.push_back(Dead->get());
  Out.erase(Out.begin() + Number);
  std::rotate(Maps.begin() + Inputs, Maps.begin() + Old,
              Maps.begin() + Old + 1);
  auto New =
      linalg::GenericOp::create(B, Op.getLoc(), ValueRange(Out).getTypes(), In,
                                Out, Maps, Op.getIteratorTypesArray());
  New.getRegion().takeBody(Op.getRegion());
  Block *Body = New.getBlock();
  Body->insertArgument(Inputs, Body->getArgument(Old).getType(), Op.getLoc());
  Body->eraseArgument(Old + 1);
  Body->getTerminator()->eraseOperand(Number);

  // The dead result has no uses, so any value can stand for it.
  SmallVector<Value> Results(New.getResults());
  Results.insert(Results.begin() + Number, Dead->get());
  B.replaceOp(Op, Results);
  return success();
}

} // namespace

LogicalResult fuseLoops(func::FuncOp Func, const TargetInfo &Target) {
  MLIRContext *C = Func.getContext();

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

  if (failed(applyPatternsGreedily(Func, std::move(Join))))
    return failure();

  RewritePatternSet Rest(C);
  Rest.add(dropResult);
  linalg::populateEraseUnusedOperandsAndResultsPatterns(Rest);
  if (!Target.IsGPU)
    Rest.add(joinSums);
  return applyPatternsGreedily(Func, std::move(Rest));
}

} // namespace yo
