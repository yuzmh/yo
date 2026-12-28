//===- PackOperands.cpp - Copies for products -----------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A product reads its operands many times. So it pays to copy one that is not
// contiguous for vectors, or that is smaller than a byte.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/Shapes.h"
#include "yo/Transforms/Tiling.h"

using namespace mlir;

namespace yo {

namespace {

/// Return whether \p Op counts bits in long sums. These are as fast along the
/// operands, which then need no copy.
bool isLongCount(linalg::GenericOp Op) {
  constexpr int64_t LongSum = 8;
  if (Op.getBlock()->getOps<math::CtPopOp>().empty())
    return false;
  SmallVector<unsigned> Reduced;
  Op.getReductionDims(Reduced);
  SmallVector<int64_t> Sizes = getLoopSizes(Op);
  return llvm::any_of(Reduced,
                      [&](unsigned Dim) { return Sizes[Dim] > LongSum; });
}

/// A product reads its operands many times. So those that are packed get whole
/// bytes first, and those that are not contiguous for vectors are turned.
struct PrepareOperand : OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp Op,
                                PatternRewriter &B) const final {
    if (!Op.getNumReductionLoops() || Op.getNumDpsInits() != 1 ||
        !Op.hasPureTensorSemantics() || !hasPlainBody(Op) || isLongCount(Op))
      return failure();

    AffineMap Out = Op.getMatchingIndexingMap(Op.getDpsInitOperand(0));
    if (!Out.getNumResults() || !Out.isProjectedPermutation())
      return failure();
    unsigned Wide = Out.getDimPosition(Out.getNumResults() - 1);
    if (getLoopSizes(Op)[Wide] < 8)
      return failure();

    for (OpOperand *X : Op.getDpsInputOperands()) {
      if (succeeded(prepare(Op, X, Wide, B)))
        return success();
    }

    return failure();
  }

  LogicalResult prepare(linalg::GenericOp Op, OpOperand *X, unsigned Wide,
                        PatternRewriter &B) const;
};

/// Large products read one operand again for each block of rows. This one is
/// copied once, to panels as wide as the registers: its first dimensions count
/// them, and the last one is that of the vectors. All threads share the copy.
struct MakePanels : OpRewritePattern<linalg::GenericOp> {
  const TargetInfo &Target;

  MakePanels(MLIRContext *C, const TargetInfo &Target)
      : OpRewritePattern(C, /*benefit=*/3), Target(Target) {}

  LogicalResult matchAndRewrite(linalg::GenericOp Op,
                                PatternRewriter &B) const final;
};

LogicalResult MakePanels::matchAndRewrite(linalg::GenericOp Op,
                                          PatternRewriter &B) const {
  if (Op.getNumReductionLoops() != 1 || Op.getNumParallelLoops() < 2 ||
      Op.getNumDpsInits() != 1 || Op.getNumDpsInputs() != 2 ||
      !Op.hasPureTensorSemantics() || !hasPlainBody(Op) || isLongCount(Op) ||
      !hasKnownLoops(Op))
    return failure();
  AffineMap Out = Op.getMatchingIndexingMap(Op.getDpsInitOperand(0));
  if (!Out.isProjectedPermutation() ||
      Out.getNumResults() != Op.getNumParallelLoops())
    return failure();

  // The results have the rows first, and the vectors last.
  SmallVector<unsigned> Reduced;
  Op.getReductionDims(Reduced);
  unsigned Rank = Out.getNumResults(), Deep = Reduced[0];
  unsigned Tall = Out.getDimPosition(0), Wide = Out.getDimPosition(Rank - 1);
  SmallVector<int64_t> Sizes = Op.getStaticLoopRanges();
  int64_t Width =
      2 * Target.VectorBits /
      getElementTypeOrSelf(Op.getDpsInits()[0]).getIntOrFloatBitWidth();
  if (!Width || Sizes[Wide] % Width || Sizes[Wide] < 2 * Width)
    return failure();

  // One operand has the rows, and the other one all the rest.
  OpOperand *Shared = nullptr;
  for (OpOperand *X : Op.getDpsInputOperands()) {
    AffineMap Map = Op.getMatchingIndexingMap(X);
    bool HasRows = Map.isFunctionOfDim(Tall);
    if (!Map.isProjectedPermutation() || !Map.isFunctionOfDim(Deep) ||
        Map.getNumResults() != (HasRows ? 2 : Rank))
      return failure();
    if (HasRows)
      continue;
    if (Shared)
      return failure();
    Shared = X;
  }
  if (!Shared)
    return failure();
  auto Ty = cast<RankedTensorType>(Shared->get().getType());
  int64_t Bits = Ty.getElementTypeBitWidth();
  if (Bits < 8)
    return failure();

  // Rows and sums have to be long enough to pay for the copy. This takes less
  // if the operand does not fit into the second cache.
  int64_t Bytes = Ty.getNumElements() * Bits / 8, L2 = int64_t(Target.L2Bytes);
  int64_t Least = Bytes > L2 ? 96 : 192;
  if (Bytes < L2 / 2 || Sizes[Tall] < Least || Sizes[Deep] < Least)
    return failure();

  // The new loops: rows, what counts panels, vectors, and the sum. The last
  // of the panels and the vectors were one dimension.
  Location Loc = Op.getLoc();
  MLIRContext *C = B.getContext();
  unsigned NumLoops = Rank + 2;
  AffineExpr Panel = B.getAffineDimExpr(Rank - 1);
  AffineExpr Lane = B.getAffineDimExpr(Rank),
             Sum = B.getAffineDimExpr(Rank + 1);
  SmallVector<AffineExpr> Dims(Rank + 1);
  for (unsigned I = 0; I + 1 < Rank; ++I)
    Dims[Out.getDimPosition(I)] = B.getAffineDimExpr(I);
  Dims[Wide] = Panel * Width + Lane;
  Dims[Deep] = Sum;

  // The copy has the same loops without the rows, and the sum before the
  // vectors.
  SmallVector<int64_t> Shape;
  SmallVector<AffineExpr> To;
  for (unsigned I = 1; I + 1 < Rank; ++I) {
    Shape.push_back(Sizes[Out.getDimPosition(I)]);
    To.push_back(B.getAffineDimExpr(I));
  }
  Shape.append({Sizes[Wide] / Width, Sizes[Deep], Width});
  To.append({Panel, Sum, Lane});
  auto GetPlace = [&](AffineExpr Loop) {
    return B.getAffineDimExpr(unsigned(llvm::find(To, Loop) - To.begin()));
  };

  AffineMap Old = Op.getMatchingIndexingMap(Shared);
  SmallVector<int64_t> Cut;
  SmallVector<ReassociationIndices> Groups;
  SmallVector<AffineExpr> From;
  for (unsigned I = 0; I < Rank; ++I) {
    unsigned Dim = Old.getDimPosition(I);
    Groups.push_back({int64_t(Cut.size())});
    if (Dim == Wide) {
      Groups.back().push_back(int64_t(Cut.size()) + 1);
      Cut.append({Sizes[Wide] / Width, Width});
      From.append({GetPlace(Panel), GetPlace(Lane)});
      continue;
    }
    Cut.push_back(Sizes[Dim]);
    From.push_back(GetPlace(Dims[Dim]));
  }
  Type Element = Ty.getElementType();
  Value Parts = tensor::ExpandShapeOp::create(
      B, Loc, RankedTensorType::get(Cut, Element), Shared->get(), Groups);
  Value Empty = tensor::EmptyOp::create(B, Loc, Shape, Element);
  Value Panels = linalg::GenericOp::create(
                     B, Loc, Empty.getType(), Parts, Empty,
                     ArrayRef<AffineMap>{AffineMap::get(Rank + 1, 0, From, C),
                                         B.getMultiDimIdentityMap(Rank + 1)},
                     SmallVector<utils::IteratorType>(
                         Rank + 1, utils::IteratorType::parallel),
                     [](OpBuilder &B, Location Loc, ValueRange Args) {
                       linalg::YieldOp::create(B, Loc, Args[0]);
                     })
                     .getResult(0);

  SmallVector<Value> Inputs(Op.getDpsInputs());
  SmallVector<AffineMap> Maps;
  for (AffineMap Map : Op.getIndexingMapsArray())
    Maps.push_back(Map.replaceDimsAndSymbols(Dims, {}, NumLoops, 0));
  Inputs[Shared->getOperandNumber()] = Panels;
  Maps[Shared->getOperandNumber()] = AffineMap::get(NumLoops, 0, To, C);
  SmallVector<utils::IteratorType> Loops(NumLoops,
                                         utils::IteratorType::parallel);
  Loops.back() = utils::IteratorType::reduction;
  auto New = linalg::GenericOp::create(B, Loc, Op->getResultTypes(), Inputs,
                                       Op.getDpsInits(), Maps, Loops);
  B.inlineRegionBefore(Op.getRegion(), New.getRegion(),
                       New.getRegion().begin());
  B.replaceOp(Op, New);
  return success();
}

/// Return the only kind of conversion that uses \p V, or null. It has to make
/// whole bytes at least.
Operation *getOnlyExtension(Value V) {
  if (V.use_empty())
    return nullptr;
  Operation *First = *V.user_begin();

  return isa<arith::ExtSIOp, arith::ExtUIOp>(First) &&
                 llvm::all_of(V.getUsers(),
                              [&](Operation *User) {
                                return User->getName() == First->getName() &&
                                       User->getResult(0)
                                               .getType()
                                               .getIntOrFloatBitWidth() >= 8;
                              })
             ? First
             : nullptr;
}

LogicalResult PrepareOperand::prepare(linalg::GenericOp Op, OpOperand *X,
                                      unsigned Wide, PatternRewriter &B) const {
  // Each element has to be read so many times.
  constexpr int64_t Least = 8;

  AffineMap Map = Op.getMatchingIndexingMap(X);
  auto Ty = cast<RankedTensorType>(X->get().getType());
  if (!Map.isProjectedPermutation() || !Map.getNumResults() ||
      getNumIterations(Op) / getLikelyElements(Ty) < Least)
    return failure();

  bool Turned = Map.isFunctionOfDim(Wide) &&
                Map.getDimPosition(Map.getNumResults() - 1) != Wide;
  BlockArgument Arg = Op.getMatchingBlockArgument(X);
  Operation *Extend = getOnlyExtension(Arg);
  bool Packed = Ty.getElementTypeBitWidth() < 8 && Extend;
  if (!Turned && !Packed)
    return failure();
  if (Ty.getElementTypeBitWidth() < 8 && !Packed)
    return failure();

  // The dimensions of the new tensor, as numbers of the old ones.
  SmallVector<unsigned> Order;
  for (unsigned I = 0; I < Map.getNumResults(); I++) {
    if (!Turned || Map.getDimPosition(I) != Wide)
      Order.push_back(I);
  }
  if (Turned)
    Order.push_back(*Map.getResultPosition(B.getAffineDimExpr(Wide)));

  Type Element = Packed ? B.getI8Type() : Ty.getElementType();
  SmallVector<OpFoldResult> Old = findLengths(X->get()), Shape;
  if (Old.empty())
    return failure();
  SmallVector<AffineExpr> From(Order.size()), Exprs;
  for (auto [I, Dim] : llvm::enumerate(Order)) {
    Shape.push_back(Old[Dim]);
    From[Dim] = B.getAffineDimExpr(unsigned(I));
    Exprs.push_back(Map.getResult(Dim));
  }

  Location Loc = Op.getLoc();
  unsigned Rank = unsigned(Order.size());
  Value Empty = tensor::EmptyOp::create(B, Loc, Shape, Element);
  AffineMap Maps[] = {AffineMap::get(Rank, 0, From, B.getContext()),
                      B.getMultiDimIdentityMap(Rank)};
  SmallVector<utils::IteratorType> Loops(Rank, utils::IteratorType::parallel);
  auto Copy = linalg::GenericOp::create(
      B, Loc, Empty.getType(), X->get(), Empty, Maps, Loops,
      [&](OpBuilder &B, Location Loc, ValueRange Args) {
        Value V = Args[0];
        if (Packed && isa<arith::ExtSIOp>(Extend))
          V = arith::ExtSIOp::create(B, Loc, Element, V);
        else if (Packed)
          V = arith::ExtUIOp::create(B, Loc, Element, V);
        linalg::YieldOp::create(B, Loc, V);
      });

  unsigned Number = X->getOperandNumber();
  SmallVector<AffineMap> All = Op.getIndexingMapsArray();
  All[Number] = AffineMap::get(Map.getNumDims(), 0, Exprs, B.getContext());
  B.modifyOpInPlace(Op, [&] {
    X->set(Copy.getResult(0));
    Arg.setType(Element);
    Op.setIndexingMapsAttr(B.getAffineMapArrayAttr(All));
  });

  // A number that has its size already needs no conversion.
  for (Operation *User : llvm::to_vector(Arg.getUsers())) {
    if (Packed && User->getResult(0).getType() == Element)
      B.replaceOp(User, Arg);
  }

  return success();
}

struct PackOperands : PassWrapper<PackOperands, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PackOperands)

  TargetInfo Target;

  explicit PackOperands(const TargetInfo &Target) : Target(Target) {}

  StringRef getArgument() const final { return "yo-pack"; }
  StringRef getDescription() const final {
    return "Copy what products read often";
  }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<linalg::LinalgDialect, tensor::TensorDialect>();
  }

  void runOnOperation() final {
    RewritePatternSet Set(&getContext());
    Set.add<PrepareOperand>(&getContext());
    if (!Target.IsGPU)
      Set.add<MakePanels>(&getContext(), Target);

    if (failed(applyPatternsGreedily(getOperation(), std::move(Set))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createPackOperandsPass(const TargetInfo &Target) {
  return std::make_unique<PackOperands>(Target);
}

} // namespace yo
