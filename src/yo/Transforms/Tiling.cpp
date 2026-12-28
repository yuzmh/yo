//===- Tiling.cpp - What both ways to cut loops share ---------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Transforms/Tiling.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "yo/Pipeline.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

int yo::getDimOf(AffineExpr Expr) {
  auto Dim = dyn_cast<AffineDimExpr>(Expr);

  return Dim ? int(Dim.getPosition()) : -1;
}

int yo::getLastDim(AffineMap Map) {
  return Map.getNumResults() ? getDimOf(Map.getResults().back()) : -1;
}

bool yo::isDenseAlong(AffineMap Map, int Dim) {
  return getLastDim(Map) == Dim &&
         llvm::none_of(Map.getResults().drop_back(), [&](AffineExpr X) {
           return X.isFunctionOfDim(unsigned(Dim));
         });
}

bool yo::hasDim(AffineMap Map, int Dim) {
  return Dim >= 0 && Map.isFunctionOfDim(unsigned(Dim));
}

unsigned yo::getBitWidth(Value V) {
  return getElementTypeOrSelf(V.getType()).getIntOrFloatBitWidth();
}

void yo::setUnits(func::FuncOp Func, int64_t Units) {
  Func->setAttr(mark::Units,
                Builder(Func.getContext()).getI64IntegerAttr(Units));
}

bool yo::isWholeBytes(LinalgOp Root, int64_t Elements) {
  Value Out = Root.getDpsInits()[0];
  unsigned Bits = getBitWidth(Out);
  return Bits >= 8 || (cast<ShapedType>(Out.getType()).hasStaticShape() &&
                       !Out.getDefiningOp<tensor::ExtractSliceOp>() &&
                       Elements * Bits % 8 == 0);
}

FailureOr<SmallVector<LoopLikeOpInterface>>
yo::tileTogether(IRRewriter &B, LinalgOp Op,
                 const scf::SCFTilingOptions &Options) {
  scf::SCFTileAndFuseOptions Both;
  Both.setTilingOptions(Options);
  B.setInsertionPoint(Op);
  auto Done = scf::tileConsumerAndFuseProducersUsingSCF(
      B, cast<TilingInterface>(Op.getOperation()), Both);
  if (failed(Done))
    return failure();
  for (OpResult V : Op->getResults())
    B.replaceAllUsesWith(V, Done->replacements.lookup(V));
  return SmallVector<LoopLikeOpInterface>(Done->loops);
}

bool yo::hasPlainBody(LinalgOp Op) {
  return llvm::none_of(*Op.getBlock(), [](Operation &X) {
    return isa<tensor::ExtractOp, linalg::IndexOp>(X) ||
           (isa<math::MathDialect>(X.getDialect()) &&
            !isa<math::AbsFOp, math::SqrtOp, math::CtPopOp>(X));
  });
}

bool yo::isPlain(LinalgOp Op) {
  return hasPlainBody(Op) && llvm::all_of(Op->getOperands(), [](Value V) {
           return getBitWidth(V) >= 8;
         });
}

LogicalResult yo::cleanTiles(func::FuncOp Func) {
  MLIRContext *C = Func.getContext();
  RewritePatternSet Set(C);

  linalg::populateLinalgTilingCanonicalizationPatterns(Set);
  scf::populateSCFForLoopCanonicalizationPatterns(Set);
  scf::ForOp::getCanonicalizationPatterns(Set, C);
  linalg::GenericOp::getCanonicalizationPatterns(Set, C);
  tensor::populateFoldTensorEmptyPatterns(Set);
  C->getLoadedDialect<tensor::TensorDialect>()->getCanonicalizationPatterns(
      Set);

  return applyPatternsGreedily(Func, std::move(Set));
}

void yo::markSmall(func::FuncOp Func) {
  constexpr int64_t Most = 256;

  Func.walk([&](LinalgOp Op) {
    int64_t Count = 1;
    for (int64_t N : Op.getStaticLoopRanges())
      Count = ShapedType::isDynamic(N) || Count > Most ? Most + 1 : Count * N;
    if (Count <= Most && isPlain(Op))
      Op->setAttr(mark::Small, UnitAttr::get(Func.getContext()));
  });
}

scf::ForOp yo::peelLoop(IRRewriter &B, scf::ForOp Loop) {
  scf::ForOp Rest;
  auto Step = getConstantIntValue(Loop.getStep());
  B.setInsertionPoint(Loop);
  if (failed(scf::peelForLoopAndSimplifyBounds(B, Loop, Rest)) || !Rest ||
      !Step)
    return Rest;

  // What is left over is shorter than a step, which MLIR cannot see any more.
  Rest.walk([&](affine::AffineApplyOp Size) {
    AffineMap Map = Size.getAffineMap();
    SmallVector<Value> Operands(Size.getMapOperands());
    if (Operands !=
            SmallVector<Value>{Rest.getInductionVar(), Rest.getUpperBound()} ||
        Map.getNumDims() != 1 ||
        Map.getResult(0) != B.getAffineSymbolExpr(0) - B.getAffineDimExpr(0))
      return;
    AffineExpr Results[] = {Map.getResult(0), B.getAffineConstantExpr(*Step)};
    B.setInsertionPoint(Size);
    B.replaceOpWithNewOp<affine::AffineMinOp>(
        Size, AffineMap::get(1, 1, Results, B.getContext()), Operands);
  });
  return Rest;
}

RankedTensorType yo::findRoom(ArrayRef<OpFoldResult> Shape, Type Element) {
  SmallVector<int64_t> Room;
  for (OpFoldResult Size : Shape) {
    auto Most = ValueBoundsConstraintSet::computeConstantBound(
        presburger::BoundType::UB, Size, /*stopCondition=*/nullptr,
        ValueBoundsOptions{/*closedUB=*/true});
    if (failed(Most) || *Most < 1)
      return {};
    Room.push_back(*Most);
  }
  return RankedTensorType::get(Room, Element);
}
