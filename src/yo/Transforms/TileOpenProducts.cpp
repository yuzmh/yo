//===- TileOpenProducts.cpp - Products with dynamic lengths ---------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The blocks of results are those of TileProducts.cpp, but nobody knows how
// many of them are whole. So there is one block of a fixed size for all: at the
// ends of the rows and columns, it computes more than is needed, in memory of
// its own. Whether the operands are copied is decided while the step runs.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "yo/Transforms/Tiler.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

static Value getIndex(OpBuilder &B, Location Loc, int64_t N) {
  return arith::ConstantIndexOp::create(B, Loc, N);
}

/// Return the part of \p V with the lengths \p Sizes at \p Offsets.
static Value getPart(OpBuilder &B, Location Loc, Value V,
                     ArrayRef<OpFoldResult> Offsets,
                     ArrayRef<OpFoldResult> Sizes) {
  SmallVector<OpFoldResult> Ones(Sizes.size(), B.getIndexAttr(1));
  return tensor::ExtractSliceOp::create(B, Loc, V, Offsets, Sizes, Ones);
}

static Value setPart(OpBuilder &B, Location Loc, Value Part, Value V,
                     ArrayRef<OpFoldResult> Offsets,
                     ArrayRef<OpFoldResult> Sizes) {
  SmallVector<OpFoldResult> Ones(Sizes.size(), B.getIndexAttr(1));
  return tensor::InsertSliceOp::create(B, Loc, Part, V, Offsets, Sizes, Ones);
}

/// Copy \p V, which has the lengths \p Sizes, to the start of new memory of the
/// type \p Room, and return this.
static Value copyTo(OpBuilder &B, Location Loc, Value V,
                    ArrayRef<OpFoldResult> Sizes, RankedTensorType Room) {
  SmallVector<OpFoldResult> Zeros(Sizes.size(), B.getIndexAttr(0));
  Value All =
      bufferization::AllocTensorOp::create(B, Loc, Room, ValueRange(), Value());
  Value To = getPart(B, Loc, All, Zeros, Sizes);
  Value Copy = linalg::CopyOp::create(B, Loc, V, To).getResult(0);
  return setPart(B, Loc, Copy, All, Zeros, Sizes);
}

/// Return whether nobody knows if the blocks of \p K are whole, or if the last
/// ones are not and the operands are large enough for copies. Each operand must
/// have either the rows, the columns, or none of both.
bool Tiler::isOpen(const MicroKernel &K) {
  if (K.Tall < 0 || Core != Root || !K.Panels.empty() ||
      !isa<linalg::GenericOp>(Core.getOperation()) ||
      !Core.getMatchingIndexingMap(Core.getDpsInitOperand(0))
           .isProjectedPermutation())
    return false;

  int64_t Bytes = 1;
  bool IsLarge = false;
  for (OpOperand *X : Core.getDpsInputOperands()) {
    AffineMap Map = Core.getMatchingIndexingMap(X);
    if (!Map.isProjectedPermutation() || X->get() == Core.getDpsInits()[0] ||
        (hasDim(Map, K.Tall) && hasDim(Map, K.Wide)))
      return false;
    int64_t Size = getBitWidth(X->get()) / 8;
    Bytes = std::max(Bytes, Size);
    IsLarge |= hasDim(Map, K.Wide) && hasDim(Map, K.Deep) &&
               getLikelyElements(cast<ShapedType>(X->get().getType())) * Size >=
                   int64_t(Target.L1Bytes) * 2;
  }
  if (std::max(K.Most, K.Width) * K.Depth * Bytes > MaxStackBytes)
    return false;
  if (isDynamic(Core, K.Tall) || isDynamic(Core, K.Wide) ||
      isDynamic(Core, K.Deep))
    return true;
  return IsLarge && LoopNest(Core).Sizes[size_t(K.Wide)] % K.Width;
}

/// Return the operand \p X of the core with whole blocks of rows and columns.
/// It is a copy if a block is not whole, or if \p X is too large for the first
/// cache, where its rows are far from each other.
Value Tiler::packOpen(OpOperand *X, const MicroKernel &K) {
  AffineMap Map = Core.getMatchingIndexingMap(X);
  const bool IsWide = hasDim(Map, K.Wide);
  Value V = X->get();
  if (!IsWide && !hasDim(Map, K.Tall))
    return V;

  Location Loc = Core.getLoc();
  const unsigned Dim = unsigned(IsWide ? K.Wide : K.Tall);
  const unsigned At = *Map.getResultPosition(B.getAffineDimExpr(Dim));
  const int64_t Block = IsWide ? K.Width : K.Height;
  B.setInsertionPointAfterValue(V);
  SmallVector<OpFoldResult> Sizes = findLengths(V), Whole = Sizes;
  Type Element = getElementTypeOrSelf(V.getType());
  RankedTensorType Room = findRoom(Sizes, Element);
  SmallVector<int64_t> Shape(Room.getShape());
  Shape[At] = int64_t(llvm::alignTo(Shape[At], Block));
  Room = RankedTensorType::get(Shape, Element);

  AffineExpr N = B.getAffineDimExpr(0);
  Whole[At] = IsWide ? OpFoldResult(B.getIndexAttr(Block))
                     : affine::makeComposedFoldedAffineApply(
                           B, Loc, N.ceilDiv(Block) * Block, Sizes[At]);
  auto GetValue = [&](OpFoldResult Size) {
    return getValueOrCreateConstantIndexOp(B, Loc, Size);
  };
  Value IsWhole =
      arith::CmpIOp::create(B, Loc, arith::CmpIPredicate::eq,
                            GetValue(Sizes[At]), GetValue(Whole[At]));

  // Only a sum reads the same elements again.
  Value IsLarge = arith::ConstantIntOp::create(B, Loc, 0, 1);
  if (hasDim(Map, K.Deep)) {
    Value All = V;
    if (auto Part = V.getDefiningOp<tensor::ExtractSliceOp>())
      All = Part.getSource();
    Value Count = getIndex(B, Loc, 1);
    for (OpFoldResult Size : findLengths(All))
      Count = arith::MulIOp::create(B, Loc, Count, GetValue(Size));
    int64_t Most = int64_t(Target.L1Bytes) * 2 * 8 / getBitWidth(V);
    IsLarge = arith::CmpIOp::create(B, Loc, arith::CmpIPredicate::sge, Count,
                                    getIndex(B, Loc, Most));
  }

  // Copy the lengths Size of From to new memory, and give out whole blocks.
  // This is no operation on tensors, for which MLIR would have to prove that
  // nothing writes to the operand, and would forget that rows have no gaps.
  auto Blocks = cast<RankedTensorType>(
      tensor::ExtractSliceOp::inferResultType(Room, Whole));
  SmallVector<int64_t> Strides(Sizes.size(), ShapedType::kDynamic);
  Strides.back() = 1;
  auto Ty = MemRefType::get(
      Blocks.getShape(), Element,
      StridedLayoutAttr::get(B.getContext(), ShapedType::kDynamic, Strides));
  SmallVector<OpFoldResult> Zeros(Sizes.size(), B.getIndexAttr(0));
  SmallVector<OpFoldResult> Ones(Sizes.size(), B.getIndexAttr(1));
  auto Copy = [&](OpBuilder &B, Value From, ArrayRef<OpFoldResult> Size) {
    Value All = memref::AllocOp::create(
        B, Loc, MemRefType::get(Room.getShape(), Element));
    Value To = memref::SubViewOp::create(B, Loc, All, Zeros, Size, Ones);
    bufferization::MaterializeInDestinationOp::create(B, Loc, From, To)
        .setWritable(true);
    Value Part = memref::SubViewOp::create(B, Loc, All, Zeros, Whole, Ones);
    scf::YieldOp::create(B, Loc,
                         memref::CastOp::create(B, Loc, Ty, Part).getResult());
  };
  auto If = scf::IfOp::create(B, Loc, Ty, IsWhole, /*withElseRegion=*/true);

  // The lengths of whole blocks are known.
  OpBuilder Then = If.getThenBodyBuilder();
  Value Known = V;
  if (V.getType() != Blocks)
    Known = tensor::CastOp::create(Then, Loc, Blocks, V);
  auto Inner = scf::IfOp::create(Then, Loc, Ty, IsLarge, true);
  scf::YieldOp::create(Then, Loc, Inner.getResults());
  OpBuilder Large = Inner.getThenBodyBuilder();
  Copy(Large, Known, Whole);
  OpBuilder Small = Inner.getElseBodyBuilder();
  scf::YieldOp::create(Small, Loc,
                       bufferization::ToBufferOp::create(Small, Loc, Ty, Known,
                                                         /*read_only=*/true)
                           .getResult());

  OpBuilder Else = If.getElseBodyBuilder();
  Copy(Else, V, Sizes);
  return bufferization::ToTensorOp::create(B, Loc, Blocks, If.getResult(0),
                                           /*restrict=*/true);
}

/// Cut the core into blocks of rows, and let all of them have the same size.
void Tiler::cutOpen(const MicroKernel &K) {
  Location Loc = Core.getLoc();
  SmallVector<OpFoldResult> Lengths = findLoopLengths(Core);
  SmallVector<Value> Inputs;
  for (OpOperand *X : Core.getDpsInputOperands())
    Inputs.push_back(packOpen(X, K));

  B.setInsertionPoint(Core);
  AffineMap Out = Core.getMatchingIndexingMap(Core.getDpsInitOperand(0));
  Value Old = Core.getDpsInits()[0];
  SmallVector<OpFoldResult> Sizes = findLengths(Old), Whole = Sizes;
  SmallVector<OpFoldResult> Zeros(Sizes.size(), B.getIndexAttr(0));
  const unsigned Row =
      *Out.getResultPosition(B.getAffineDimExpr(unsigned(K.Tall)));
  const unsigned Column =
      *Out.getResultPosition(B.getAffineDimExpr(unsigned(K.Wide)));
  Whole[Row] = B.getIndexAttr(K.Height);
  Whole[Column] = B.getIndexAttr(K.Width);

  auto GetValue = [&](OpFoldResult Size) {
    return getValueOrCreateConstantIndexOp(B, Loc, Size);
  };
  Value Rows = GetValue(Lengths[size_t(K.Tall)]);
  Value Height = getIndex(B, Loc, K.Height);
  Value IsWide = arith::CmpIOp::create(B, Loc, arith::CmpIPredicate::eq,
                                       GetValue(Lengths[size_t(K.Wide)]),
                                       getIndex(B, Loc, K.Width));
  auto Loop =
      scf::ForOp::create(B, Loc, getIndex(B, Loc, 0), Rows, Height, Old);
  B.setInsertionPointToStart(Loop.getBody());
  Value I = Loop.getInductionVar(), All = Loop.getRegionIterArg(0);

  AffineExpr N, At;
  bindDims(B.getContext(), At);
  bindSymbols(B.getContext(), N);
  Sizes[Row] = affine::makeComposedFoldedAffineMin(
      B, Loc,
      AffineMap::get(1, 1, {B.getAffineConstantExpr(K.Height), N - At},
                     B.getContext()),
      {I, Rows});
  Value IsWhole = arith::CmpIOp::create(B, Loc, arith::CmpIPredicate::eq,
                                        GetValue(Sizes[Row]), Height);
  IsWhole = arith::AndIOp::create(B, Loc, IsWhole, IsWide);
  SmallVector<OpFoldResult> Offsets = Zeros;
  Offsets[Row] = I;

  // Compute a whole block of results on top of Start.
  auto Compute = [&](OpBuilder &B, Value Start) {
    SmallVector<Value> Parts;
    for (auto [X, V] : llvm::zip(Core.getDpsInputOperands(), Inputs)) {
      AffineMap Map = Core.getMatchingIndexingMap(X);
      auto Place = Map.getResultPosition(B.getAffineDimExpr(unsigned(K.Tall)));
      if (!Place) {
        Parts.push_back(V);
        continue;
      }
      SmallVector<OpFoldResult> From(Map.getNumResults(), B.getIndexAttr(0));
      SmallVector<OpFoldResult> Size = findLengths(X->get());
      From[*Place] = I;
      Size[*Place] = B.getIndexAttr(K.Height);
      Parts.push_back(getPart(B, Loc, V, From, Size));
    }
    Parts.push_back(Start);
    return clone(B, Core, Start.getType(), Parts)->getResult(0);
  };

  auto If = scf::IfOp::create(B, Loc, All.getType(), IsWhole, true);
  scf::YieldOp::create(B, Loc, If.getResults());
  OpBuilder Then = If.getThenBodyBuilder();
  Value Block = Compute(Then, getPart(Then, Loc, All, Offsets, Whole));
  scf::YieldOp::create(Then, Loc,
                       setPart(Then, Loc, Block, All, Offsets, Whole));

  OpBuilder Else = If.getElseBodyBuilder();
  Value Place = getPart(Else, Loc, All, Offsets, Sizes);
  SmallVector<int64_t> Shape;
  for (OpFoldResult Size : Whole)
    Shape.push_back(*getConstantIntValue(Size));
  auto Room = RankedTensorType::get(Shape, getElementTypeOrSelf(Old.getType()));
  Block = Compute(Else, copyTo(Else, Loc, Place, Sizes, Room));
  Value Used = getPart(Else, Loc, Block, Zeros, Sizes);
  Used = linalg::CopyOp::create(Else, Loc, Used, Place).getResult(0);
  scf::YieldOp::create(Else, Loc,
                       setPart(Else, Loc, Used, All, Offsets, Sizes));

  B.replaceOp(Core, Loop.getResults());
}

LogicalResult Tiler::runOpenKernel(const MicroKernel &K) {
  LoopNest Loops(Root);
  const size_t Rank = Loops.Sizes.size();
  const size_t Tall = size_t(K.Tall), Wide = size_t(K.Wide),
               Deep = size_t(K.Deep);

  const int64_t Depth =
      isDynamic(Root, K.Deep) || K.Depth < Loops.Sizes[Deep] ? K.Depth : 0;

  // Each unit makes copies of its own. So a core only gets a few of them, which
  // are as large as the caches allow.
  constexpr int64_t UnitsPerCore = 3;
  SmallVector<int64_t> Cut(Rank, 0), Order;
  for (unsigned Dim : Loops.Parallel) {
    if (Dim == Tall || Dim == Wide)
      continue;
    Cut[Dim] = Loops.Sizes[Dim] > 1;
    Order.push_back(Dim);
  }
  Order.append({K.Tall, K.Wide});
  for (unsigned Dim : Loops.Reduced)
    Order.push_back(Dim);
  // The launch joins small units.
  Cut[Tall] = isDynamic(Root, K.Tall) ? 2 * K.Height : K.Many;
  chooseSpread(Cut);
  Func->setAttr(mark::MostUnits,
                B.getI64IntegerAttr(UnitsPerCore * Target.NumCores));

  B.setInsertionPointToStart(&Func.getBody().front());
  Location Loc = Func.getLoc();
  SmallVector<OpFoldResult> Sizes = getAsIndexOpFoldResult(B.getContext(), Cut);
  if (Together && Spread == K.Tall) {
    AffineExpr Unit = B.getAffineDimExpr(0) * Grain;
    Sizes[Tall] = affine::makeComposedFoldedAffineMin(
        B, Loc,
        AffineMap::get(1, 0, {Unit, B.getAffineConstantExpr(K.Most)},
                       B.getContext()),
        {Together});
  }
  if (failed(tile(Root, Sizes, Order, true)))
    return failure();
  resolveLengths(Func);
  cutSpread();
  Spread = -1;
  if (failed(cleanTiles(Func)))
    return failure();

  llvm::fill(Cut, 0);
  Cut[Deep] = Depth;
  Cut[Wide] = K.Width;
  Order = {K.Deep, K.Wide};
  for (int64_t Dim = 0; Dim < int64_t(Rank); ++Dim) {
    if (Dim != K.Deep && Dim != K.Wide)
      Order.push_back(Dim);
  }
  if (failed(tileAll(IsCore, Cut, Order, false)))
    return failure();
  resolveLengths(Func);
  Func.walk([](LoopLikeOpInterface Loop) { moveLoopInvariantCode(Loop); });

  Func.walk([&](LinalgOp Op) {
    if (Op->hasAttr(IsCore))
      Core = Op;
  });
  cutOpen(K);
  if (failed(cleanTiles(Func)))
    return failure();

  SmallVector<int64_t> One(Rank, 0);
  Order.clear();
  for (unsigned Dim : Loops.Reduced) {
    One[Dim] = 1;
    Order.push_back(Dim);
  }
  for (unsigned Dim : Loops.Parallel)
    Order.push_back(Dim);
  if (failed(tileAll(IsCore, One, Order, false)))
    return failure();
  resolveLengths(Func);
  markSmall(Func);
  return success();
}
