//===- TileProducts.cpp - Blocks of matrix products -----------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A sum of products like a matrix product computes a block of results at once
// that fills the registers, and copies what it reads most often to memory
// without gaps.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "yo/Transforms/Tiler.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/// Return whether neighbors in the dimension \p Dim are neighbors in an operand
/// of \p Op with \p Map, at least while the reductions stand still.
static bool isDense(LinalgOp Op, AffineMap Map, int Dim) {
  SmallVector<unsigned> Reduced;
  Op.getReductionDims(Reduced);
  AffineExpr Zero = getAffineConstantExpr(0, Map.getContext());
  llvm::DenseMap<AffineExpr, AffineExpr> Still;
  for (unsigned X : Reduced)
    Still[getAffineDimExpr(X, Map.getContext())] = Zero;

  if (!Map.getNumResults() ||
      getDimOf(Map.getResults().back().replace(Still)) != Dim)
    return false;

  return llvm::none_of(Map.getResults().drop_back(), [&](AffineExpr X) {
    return X.isFunctionOfDim(unsigned(Dim));
  });
}

/// The results of a product with panels are at positions like 16 * d1 + d2.
/// Give them these two dimensions too, so that each loop has its own.
LogicalResult Tiler::splitPanels() {
  auto Op = dyn_cast_or_null<linalg::GenericOp>(Core.getOperation());
  if (!Op || Root != Core || !hasKnownLoops(Op))
    return success();
  AffineMap Map = Op.getMatchingIndexingMap(Op.getDpsInitOperand(0));
  unsigned Loops = Op.getNumLoops();
  if (!Map.getNumResults() || Map.isProjectedPermutation() ||
      Map.getNumResults() + 2 != Loops)
    return success();

  SmallVector<int64_t> Sizes = Op.getStaticLoopRanges();
  Location Loc = Op.getLoc();
  Value Out = Op.getDpsInits()[0];
  auto Fill = Out.getDefiningOp<linalg::FillOp>();
  if (Fill)
    Out = Fill.getOutputs()[0];
  auto Ty = cast<RankedTensorType>(Out.getType());
  auto Cut =
      RankedTensorType::get(ArrayRef(Sizes).drop_back(), Ty.getElementType());
  SmallVector<ReassociationIndices> Groups;
  for (int64_t I = 0; I < int64_t(Loops) - 2; ++I)
    Groups.push_back({I});
  Groups.back().push_back(int64_t(Loops) - 2);
  B.setInsertionPoint(Op);
  Value Parts = tensor::ExpandShapeOp::create(B, Loc, Cut, Out, Groups);
  if (Fill)
    Parts =
        linalg::FillOp::create(B, Loc, Fill.getInputs(), Parts).getResult(0);

  SmallVector<AffineMap> Maps = Op.getIndexingMapsArray();
  Maps.back() = B.getMultiDimIdentityMap(Loops).getMajorSubMap(Loops - 1);
  auto New = linalg::GenericOp::create(B, Loc, Cut, Op.getDpsInputs(), Parts,
                                       Maps, Op.getIteratorTypesArray());
  New.getRegion().takeBody(Op.getRegion());
  for (StringRef Name : {IsRoot, IsCore})
    New->setAttr(Name, B.getUnitAttr());
  B.replaceOpWithNewOp<tensor::CollapseShapeOp>(Op, Ty, New.getResult(0),
                                                Groups);
  if (Fill && Fill->use_empty())
    B.eraseOp(Fill);
  Root = Core = New;
  return success();
}

/// Return the dimensions that all operands with vectors have too, in front of
/// the sum, and that no other operand has.
SmallVector<int> Tiler::findPanels(const MicroKernel &K) {
  LoopNest Loops(Core);
  SmallVector<int> Out;
  if (Core != Root || Loops.Reduced.size() != 1)
    return Out;
  AffineExpr Deep = getAffineDimExpr(Loops.Reduced[0], B.getContext());
  for (unsigned Dim : Loops.Parallel) {
    if (int(Dim) == K.Wide || int(Dim) == K.Tall)
      continue;
    AffineExpr Expr = getAffineDimExpr(Dim, B.getContext());
    if (!llvm::all_of(Core.getDpsInputOperands(), [&](OpOperand *X) {
          AffineMap Map = Core.getMatchingIndexingMap(X);
          if (hasDim(Map, K.Wide) != hasDim(Map, int(Dim)))
            return false;
          auto At = Map.getResultPosition(Expr),
               Sum = Map.getResultPosition(Deep);
          return !hasDim(Map, K.Wide) || (At && Sum && *At < *Sum);
        }))
      return {};
    Out.push_back(int(Dim));
  }
  return Out;
}

/// Return the dimension that profits most from sharing loads, or -1.
int Tiler::findTall(int Wide) {
  LoopNest Loops(Core);
  int Best = -1;

  for (unsigned Dim : Loops.Parallel) {
    if (int(Dim) == Wide || Loops.Sizes[Dim] < 2)
      continue;

    bool Shares = llvm::any_of(Core.getDpsInputOperands(), [&](auto *X) {
      AffineMap Map = Core.getMatchingIndexingMap(X);
      return hasDim(Map, Wide) && !hasDim(Map, int(Dim));
    });
    if (Shares && (Best < 0 || Loops.Sizes[Dim] > Loops.Sizes[Best]))
      Best = int(Dim);
  }

  return Best;
}

/// Return whether the core walks down the long rows of a matrix, and reads each
/// element once.
bool Tiler::hasFarRows(const MicroKernel &K) {
  // Closer rows are in the same lines, or found by the processor.
  constexpr int64_t FarBytes = 256;

  return llvm::any_of(Core.getDpsInputOperands(), [&](OpOperand *X) {
    AffineMap Map = Core.getMatchingIndexingMap(X);
    auto Shape = cast<ShapedType>(X->get().getType()).getShape();

    return hasDim(Map, K.Wide) && hasDim(Map, K.Deep) &&
           !Map.getResults().back().isFunctionOfDim(unsigned(K.Deep)) &&
           getLikelySize(Shape.back()) * getBitWidth(X->get()) / 8 >= FarBytes;
  });
}

/// Choose how much of the reduction runs at once, so that the shared data stays
/// in the first cache.
void Tiler::setDepth(MicroKernel &K) {
  LoopNest Loops(Core);
  int64_t Lanes = Target.VectorBits / getBitWidth(Core.getDpsInits()[0]);
  int64_t Bytes = 1;

  for (OpOperand *X : Core.getDpsInputOperands()) {
    if (hasDim(Core.getMatchingIndexingMap(X), K.Wide))
      Bytes = std::max(Bytes, int64_t(getBitWidth(X->get()) / 8));
  }

  K.Deep = int(*llvm::max_element(Loops.Reduced, [&](unsigned X, unsigned Y) {
    return Loops.Sizes[X] < Loops.Sizes[Y];
  }));

  int64_t Size = Loops.Sizes[size_t(K.Deep)];
  K.Depth = Size;
  if (Root != Core)
    return;

  // Without shared data, some rows at once keep the results in registers while
  // the memory is read in its order.
  if (K.Tall < 0) {
    int64_t Rows = Target.NumRegisters / 2;
    if (!hasFarRows(K) || Size < 2 * Rows)
      return;
    K.Depth = Rows;
    K.Width = std::min(K.Width, 2 * Lanes);
    K.Many = llvm::divideCeil(Loops.Sizes[size_t(K.Wide)], Target.NumCores);
    K.Many = llvm::alignTo(
        std::min(K.Many, int64_t(Target.L1Bytes) / 2 / Bytes), K.Width);
    K.Pieces = true;
    return;
  }

  // Panels are read in their order, so that a part may come from the second
  // cache.
  int64_t PanelBytes = !K.Panels.empty() ? int64_t(Target.L1Bytes)
                                         : int64_t(Target.L1Bytes) * 3 / 4;
  int64_t Most = std::max<int64_t>(PanelBytes / Bytes / K.Width, 32);

  if (isDynamic(Core, K.Deep)) {
    K.Depth = Most;
    K.Pieces = true;
    return;
  }

  // Pieces of about the same length.
  K.Depth = Size <= Most ? Size
                         : llvm::divideCeil(Size, llvm::divideCeil(Size, Most));
  K.Pieces = K.Depth < Size;
}

/// Choose how many rows a unit of work has. Their data fills half of the second
/// cache at most, and each core gets the same number of units.
void Tiler::setMany(MicroKernel &K) {
  if (K.Tall < 0)
    return;

  int64_t Rows = LoopNest(Core).Sizes[size_t(K.Tall)], Row = 0;

  for (OpOperand *X : Core.getDpsInputOperands()) {
    if (hasDim(Core.getMatchingIndexingMap(X), K.Tall))
      Row += K.Depth * getBitWidth(X->get()) / 8;
  }

  int64_t Most = int64_t(Target.L2Bytes) / 2 / std::max<int64_t>(Row, 1);
  Most = std::max(Most - Most % K.Height, K.Height);
  K.Most = Most;
  int64_t Units = int64_t(llvm::divideCeil(Rows, Most));
  // Without copies of their own, short units cost nothing.
  if (!K.Panels.empty())
    Units = std::max(Units, std::min<int64_t>(Rows / 24, 3 * Target.NumCores));
  Units = llvm::alignTo(Units, Target.NumCores);

  K.Many = llvm::alignTo(llvm::divideCeil(Rows, Units), K.Height);

  // The launch joins small units.
  if (isDynamic(Core, K.Tall))
    K.Many = std::min(K.Many, 8 * K.Height);
}

std::optional<MicroKernel> Tiler::findKernel() {
  if (!Core || !isPlain(Core) || Core.getNumDpsInits() != 1)
    return std::nullopt;

  LoopNest Loops(Core);
  MicroKernel K;
  K.Wide = getLastDim(Core.getMatchingIndexingMap(Core.getDpsInitOperand(0)));
  if (K.Wide < 0 || Loops.Reduced.empty())
    return std::nullopt;

  // All operands are contiguous in the vector, or do not depend on it.
  bool Some = false;
  for (OpOperand *X : Core.getDpsInputOperands()) {
    AffineMap Map = Core.getMatchingIndexingMap(X);
    if (hasDim(Map, K.Wide) && !isDense(Core, Map, K.Wide))
      return std::nullopt;
    Some |= hasDim(Map, K.Wide);
  }

  int64_t Lanes = Target.VectorBits / getBitWidth(Core.getDpsInits()[0]);
  int64_t Size = Loops.Sizes[size_t(K.Wide)];
  if (!Some || Size < Lanes)
    return std::nullopt;

  K.Tall = findTall(K.Wide);

  // Results, a row of shared data for each vector, and one broadcast. Without
  // shared data, eight sums keep two units busy that take four cycles. LLVM
  // only keeps vectors in registers whose length is a power of two.
  int64_t Vectors = K.Tall < 0 ? 8 : 2;
  Vectors = llvm::bit_floor(uint64_t(std::min(Vectors, Size / Lanes)));
  K.Width = Vectors * Lanes;

  if (K.Tall >= 0) {
    int64_t Rows = Loops.Sizes[size_t(K.Tall)];
    int64_t Room = (int64_t(Target.NumRegisters) - Vectors - 1) / Vectors;

    K.Height = std::min(std::min<int64_t>(Room, 8), Rows);
  }

  if (K.Tall >= 0 && K.Width == Size)
    K.Panels = findPanels(K);
  setDepth(K);
  setMany(K);

  return K;
}

/// Return whether a copy of the operand \p X of the core makes the tiles
/// faster. It does if \p X is read a few times, and if its rows are far from
/// each other.
bool Tiler::isPacked(LinalgOp Op, OpOperand *X, const MicroKernel &K) {
  AffineMap Map = Op.getMatchingIndexingMap(X);
  auto Part = X->get().getDefiningOp<tensor::ExtractSliceOp>();

  if (!Part || !hasDim(Map, K.Deep) || Map.getNumResults() < 2 ||
      llvm::any_of(K.Panels, [&](int Dim) { return hasDim(Map, Dim); }))
    return false;

  int64_t Bytes =
      getLikelyElements(Part.getSourceType()) * getBitWidth(Part) / 8;
  if (Bytes < int64_t(Target.L1Bytes) * 2)
    return false;

  // The copy is on the stack.
  RankedTensorType Room =
      findRoom(findLengths(Part), Part.getType().getElementType());
  if (!Room || Room.getNumElements() * getBitWidth(Part) / 8 > MaxStackBytes)
    return false;

  // Either all rows of the tile share it, or all vectors do.
  bool Rows = !hasDim(Map, K.Tall) && getLastDim(Map) == K.Wide;
  bool Vectors = hasDim(Map, K.Tall) && !hasDim(Map, K.Wide);

  return Rows || Vectors;
}

/// Copy the shared data of each tile to memory without gaps.
void Tiler::pack(const MicroKernel &K) {
  if (K.Tall < 0 || K.Many < 3 * K.Height)
    return;

  // The parts leave the loops that they do not depend on, and their copies stay
  // next to them.
  Func.walk([](LoopLikeOpInterface Loop) { moveLoopInvariantCode(Loop); });

  Func.walk([&](LinalgOp Op) {
    if (!Op->hasAttr(IsCore))
      return;

    for (OpOperand *X : Op.getDpsInputOperands()) {
      if (!isPacked(Op, X, K))
        continue;

      Value Part = X->get();
      B.setInsertionPointAfterValue(Part);
      if (!cast<RankedTensorType>(Part.getType()).hasStaticShape()) {
        // The copy is the first part of memory that is always large enough.
        SmallVector<OpFoldResult> Sizes = findLengths(Part);
        RankedTensorType Room =
            findRoom(Sizes, getElementTypeOrSelf(Part.getType()));
        SmallVector<OpFoldResult> Zeros(Sizes.size(), B.getIndexAttr(0));
        SmallVector<OpFoldResult> Ones(Sizes.size(), B.getIndexAttr(1));
        Value All = bufferization::AllocTensorOp::create(B, Op.getLoc(), Room,
                                                         ValueRange(), Value());
        Value To = tensor::ExtractSliceOp::create(B, Op.getLoc(), All, Zeros,
                                                  Sizes, Ones);
        X->set(linalg::CopyOp::create(B, Op.getLoc(), Part, To).getResult(0));
        continue;
      }
      X->set(bufferization::AllocTensorOp::create(
          B, Op.getLoc(), cast<RankedTensorType>(Part.getType()), ValueRange(),
          Part));
    }
  });
}

LogicalResult Tiler::runKernel(MicroKernel K) {
  LoopNest Outer(Root), Inner(Core);
  size_t Rank = Outer.Sizes.size();
  SmallVector<int64_t> Sizes(Rank, 0), Order;

  // The dimensions of the core are those of the root, as the root reads it
  // element by element.
  for (unsigned Dim : Outer.Parallel) {
    bool Special = int(Dim) == K.Wide || int(Dim) == K.Tall ||
                   llvm::is_contained(K.Panels, int(Dim));
    Sizes[Dim] = !Special && Outer.Sizes[Dim] > 1;
    if (!Special)
      Order.push_back(Dim);
  }
  if (K.Tall >= 0) {
    Sizes[size_t(K.Tall)] = K.Many;
    Order.push_back(K.Tall);
  }
  llvm::append_range(Order, K.Panels);
  Order.push_back(K.Wide);
  for (unsigned Dim : Outer.Reduced)
    Order.push_back(Dim);

  // With pieces, the loop over them surrounds that of the vectors. Then only
  // larger parts of the vectors are distributed, or rows.
  if (!K.Pieces)
    Sizes[size_t(K.Wide)] = K.Width;
  else if (K.Tall < 0)
    Sizes[size_t(K.Wide)] = K.Many;

  chooseSpread(Sizes);
  // Threads share the rows, and each goes through all panels.
  for (int Dim : K.Panels)
    Sizes[size_t(Dim)] = !K.Pieces;

  if (failed(tileAll(IsRoot, Sizes, Order, true)) || failed(peelAll()))
    return failure();
  Spread = -1;

  if (K.Pieces) {
    SmallVector<int64_t> Cut(Rank, 0), First = {K.Deep};
    for (int Dim : K.Panels) {
      Cut[size_t(Dim)] = 1;
      First.push_back(Dim);
    }
    First.push_back(K.Wide);
    Cut[size_t(K.Deep)] = K.Depth;
    Cut[size_t(K.Wide)] = K.Width;
    for (int64_t Dim = 0; Dim < int64_t(Rank); Dim++) {
      if (!llvm::is_contained(First, Dim))
        First.push_back(Dim);
    }
    if (failed(tileAll(IsCore, Cut, First, false)) || failed(peelAll()))
      return failure();
  }

  pack(K);

  if (K.Tall >= 0 && K.Many > K.Height) {
    SmallVector<int64_t> Cut(Rank, 0);
    Cut[size_t(K.Tall)] = K.Height;
    if (failed(tileAll(K.Pieces ? IsCore : IsRoot, Cut, Order, !K.Pieces)) ||
        failed(peelAll()))
      return failure();
  }

  SmallVector<int64_t> One(Inner.Sizes.size(), 0), Last;
  for (unsigned Dim : Inner.Reduced) {
    One[Dim] = 1;
    Last.push_back(Dim);
  }
  for (unsigned Dim : Inner.Parallel)
    Last.push_back(Dim);
  if (failed(tileAll(IsCore, One, Last, false)))
    return failure();

  markSmall(Func);

  return success();
}
