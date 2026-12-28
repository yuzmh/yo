//===- TileLoops.cpp - Loops for a processor ------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// There are three shapes of loops:
//
//   - A sum of products like a matrix product computes a block of results at
//     once that fills the registers, and copies what it reads most often
//     to memory without gaps.
//   - A transposition goes through squares as large as a vector.
//   - Loops that read or write single bits, next to larger elements, take a
//   word
//     of bits at once.
//   - All others run element by element, and LLVM makes vectors of them.
//
// One of the parallel loops is distributed: the step only runs the units of
// work between its two last arguments.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/Shapes.h"
#include "yo/Transforms/Tiling.h"
#include "llvm/Support/MathExtras.h"

#include <numeric>

using namespace mlir;

namespace yo {

namespace {

using linalg::LinalgOp;

/// Names of attributes that are only used in this file.
constexpr llvm::StringLiteral IsRoot = "yo.root";
constexpr llvm::StringLiteral IsCore = "yo.core";
constexpr llvm::StringLiteral IsSpread = "yo.spread";
constexpr llvm::StringLiteral IsCut = "yo.done";

/// How many sums with a common operand are computed at once.
constexpr int64_t RowsAtOnce = 4;

/// The loops of an operation, as numbers of dimensions.
struct LoopNest {
  SmallVector<int64_t> Sizes;
  SmallVector<unsigned> Parallel;
  SmallVector<unsigned> Reduced;

  explicit LoopNest(LinalgOp Op) : Sizes(getLoopSizes(Op)) {
    Op.getParallelDims(Parallel);
    Op.getReductionDims(Reduced);
  }
};

/// How to cut the loops for registers. Dimensions are -1 if there are none.
struct MicroKernel {
  /// The dimension of vectors, and its elements at once.
  int Wide = -1;
  int64_t Width = 0;

  /// The dimensions that count panels of an operand that is copied already.
  SmallVector<int> Panels;

  /// The dimension that shares what it reads, its elements at once, and those
  /// for which the data stays in the cache.
  int Tall = -1;
  int64_t Height = 0;
  int64_t Many = 0;

  /// The largest reduction, and the length of its pieces.
  int Deep = -1;
  int64_t Depth = 0;

  /// Whether the pieces of the reduction run one after another, each for all
  /// vectors.
  bool Pieces = false;
};

/// Return whether the length of the loop \p Dim of \p Op is not known.
bool isDynamic(LinalgOp Op, int Dim) {
  return ShapedType::isDynamic(Op.getStaticLoopRanges()[size_t(Dim)]);
}

/// Return whether neighbors in the dimension \p Dim are neighbors in an operand
/// of \p Op with \p Map, at least while the reductions stand still.
bool isDense(LinalgOp Op, AffineMap Map, int Dim) {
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

class Tiler {
public:
  Tiler(func::FuncOp Func, const TargetInfo &Target)
      : Func(Func), Target(Target), B(Func.getContext()) {}

  LogicalResult run();

private:
  func::FuncOp Func;
  const TargetInfo &Target;
  IRRewriter B;
  Value Lo, Hi;

  /// How many units run as one, if lengths are dynamic.
  Value Together;

  /// The operation with the result, and the one that takes the time.
  LinalgOp Root, Core;

  /// The distributed dimension of a processor, and its elements in a unit.
  int Spread = -1;
  int64_t Grain = 1;

  LogicalResult splitPanels();
  std::optional<MicroKernel> findKernel();
  SmallVector<int> findPanels(const MicroKernel &K);
  int findTall(int Wide);
  bool hasFarRows(const MicroKernel &K);
  void setDepth(MicroKernel &K);
  void setMany(MicroKernel &K);
  bool isTransposed(int &Row, int &Column);

  void setUnits(int64_t Units);
  bool setOpenUnits(Value Length);
  void chooseSpread(ArrayRef<int64_t> Sizes);
  int64_t getOutputGap(int Dim);
  bool isWholeBytes(int64_t Elements);

  LogicalResult tile(LinalgOp Op, ArrayRef<int64_t> Sizes,
                     ArrayRef<int64_t> Order, bool Fuse);
  LogicalResult tileAll(StringRef Mark, ArrayRef<int64_t> Sizes,
                        ArrayRef<int64_t> Order, bool Fuse);
  LogicalResult peelAll();
  void cutSpread();

  bool isPacked(LinalgOp Op, OpOperand *X, const MicroKernel &K);
  void pack(const MicroKernel &K);
  LogicalResult runKernel(MicroKernel K);
  LogicalResult runSquares(int Row, int Column);
  int64_t findBits();
  LogicalResult runBits(int64_t Width);
  LogicalResult runElements();
  int findSharedRow();
  int64_t getRowsInCache(unsigned Row);
  LogicalResult runSums(unsigned Row);
  LogicalResult runRows(unsigned Rows);
};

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

/// Return whether the step reads the rows of a tensor for the columns of its
/// result.
bool Tiler::isTransposed(int &Row, int &Column) {
  if (Core || !isPlain(Root) ||
      Func.getBody().front().getOperations().size() > 6)
    return false;

  Column = getLastDim(Root.getMatchingIndexingMap(Root.getDpsInitOperand(0)));
  Row = -1;

  for (OpOperand *X : Root.getDpsInputOperands()) {
    AffineMap Map = Root.getMatchingIndexingMap(X);
    int Last = getLastDim(Map);
    if (Last >= 0 && Last != Column && hasDim(Map, Column))
      Row = Last;
  }

  LoopNest Loops(Root);

  return Row >= 0 && Column >= 0 && Loops.Sizes[size_t(Row)] >= 8 &&
         Loops.Sizes[size_t(Column)] >= 8;
}

void Tiler::setUnits(int64_t Units) {
  Func->setAttr(mark::Units, B.getI64IntegerAttr(Units));
}

/// Tell that a unit has Grain of the dynamic \p Length. Return false if that is
/// not an argument.
bool Tiler::setOpenUnits(Value Length) {
  auto Arg = dyn_cast<BlockArgument>(Length);
  if (!Arg || Arg.getOwner() != &Func.getBody().front())
    return false;
  setUnits(1);
  Func->setAttr(mark::UnitTerms,
                B.getDenseI64ArrayAttr({int64_t(Arg.getArgNumber()), Grain}));
  return true;
}

/// Return the distance in elements between results that are neighbors in the
/// dimension \p Dim.
int64_t Tiler::getOutputGap(int Dim) {
  Value Out = Root.getDpsInits()[0];
  AffineMap Map = Root.getMatchingIndexingMap(Root.getDpsInitOperand(0));
  ArrayRef<int64_t> Shape = cast<ShapedType>(Out.getType()).getShape();
  int64_t Gap = 1;

  // A part of a tensor has the distances of the whole.
  if (auto Part = Out.getDefiningOp<tensor::ExtractSliceOp>()) {
    llvm::SmallBitVector Dropped = Part.getDroppedDims();
    ArrayRef<int64_t> Whole = Part.getSourceType().getShape();
    SmallVector<int64_t> Gaps;

    for (size_t I = Whole.size(); I--;) {
      if (!Dropped[unsigned(I)])
        Gaps.insert(Gaps.begin(), Gap);
      Gap *= getLikelySize(Whole[I]);
    }
    for (auto [I, Expr] : llvm::enumerate(Map.getResults())) {
      if (getDimOf(Expr) == Dim)
        return Gaps[I];
    }
    return 1;
  }

  for (size_t I = Shape.size(); I--;) {
    if (getDimOf(Map.getResult(unsigned(I))) == Dim)
      return Gap;
    Gap *= getLikelySize(Shape[I]);
  }

  return 1;
}

/// Return whether units may begin at multiples of so many \p Elements of the
/// result: two of them must not write bits of the same byte.
bool Tiler::isWholeBytes(int64_t Elements) {
  Value Out = Root.getDpsInits()[0];
  unsigned Bits = getBitWidth(Out);

  if (Bits >= 8)
    return true;
  if (!cast<ShapedType>(Out.getType()).hasStaticShape())
    return false;
  if (Out.getDefiningOp<tensor::ExtractSliceOp>())
    return false;

  return Elements * Bits % 8 == 0;
}

/// Choose the distributed loop for tiles of \p Sizes, and the units of work.
void Tiler::chooseSpread(ArrayRef<int64_t> Sizes) {
  LoopNest Loops(Root);
  int64_t Work = Func->getAttrOfType<IntegerAttr>(mark::Work).getInt();
  int64_t Most = 0;

  // The first loop with enough tiles, or else that with the most.
  for (unsigned Dim : Loops.Parallel) {
    if (!Sizes[Dim])
      continue;
    int64_t Tiles = llvm::divideCeil(Loops.Sizes[Dim], Sizes[Dim]);
    if (Tiles > Most) {
      Most = Tiles;
      Spread = int(Dim);
    }
    if (Tiles >= 32)
      break;
  }

  if (Most < 2) {
    Spread = -1;
    return setUnits(1);
  }

  // A hundred units are enough for a good balance, and short ones would cost
  // more than their work.
  int64_t Size = Loops.Sizes[size_t(Spread)];
  int64_t Want = std::clamp<int64_t>(Work / 500, 1, 96);
  bool IsOpen = isDynamic(Root, Spread);
  Grain = (IsOpen ? 1 : llvm::divideCeil(Most, Want)) * Sizes[size_t(Spread)];

  for (int I = 0; I < 3 && !isWholeBytes(Grain * getOutputGap(Spread)); I++)
    Grain *= 2;
  if (!isWholeBytes(Grain * getOutputGap(Spread))) {
    if (IsOpen) {
      Spread = -1;
      return setUnits(1);
    }
    Grain = llvm::alignTo(Size, Sizes[size_t(Spread)]);
  }

  // Units along a row begin at a cache line: their vectors do not cross lines,
  // and two cores do not write the same one.
  unsigned Bits = getBitWidth(Root.getDpsInits()[0]);
  int64_t Line = Bits ? 512 / Bits : 1;
  if (getOutputGap(Spread) == 1 && (Grain > Line || IsOpen))
    Grain = llvm::alignTo(Grain, std::lcm(Line, Sizes[size_t(Spread)]));

  if (!IsOpen)
    return setUnits(int64_t(llvm::divideCeil(Size, Grain)));
  auto Length = dyn_cast<Value>(findLoopLengths(Root)[size_t(Spread)]);
  if (!Length || !setOpenUnits(Length)) {
    Spread = -1;
    setUnits(1);
  }
}

/// Cut the loops of \p Op into tiles of \p Sizes, where 0 keeps a loop. \p
/// Order lists the dimensions from the outermost loop. With \p Fuse, the
/// operations that \p Op reads from move into its loops.
LogicalResult Tiler::tile(LinalgOp Op, ArrayRef<int64_t> Sizes,
                          ArrayRef<int64_t> Order, bool Fuse) {
  auto Tiled = cast<TilingInterface>(Op.getOperation());
  scf::SCFTilingOptions Options;
  Options.setTileSizes(getAsIndexOpFoldResult(B.getContext(), Sizes));
  Options.setInterchange(Order);

  B.setInsertionPoint(Op);
  SmallVector<LoopLikeOpInterface> Loops;

  if (Fuse) {
    scf::SCFTileAndFuseOptions Both;
    Both.setTilingOptions(Options);
    auto Done = scf::tileConsumerAndFuseProducersUsingSCF(B, Tiled, Both);
    if (failed(Done))
      return failure();
    for (OpResult V : Op->getResults())
      B.replaceAllUsesWith(V, Done->replacements.lookup(V));
    Loops = Done->loops;
  } else {
    auto Done = scf::tileUsingSCF(B, Tiled, Options);
    if (failed(Done))
      return failure();
    B.replaceOp(Op, Done->replacements);
    Loops = Done->loops;
  }

  // The loops are in the order of Order, without those that stay.
  size_t Next = 0;
  for (int64_t Dim : Order) {
    if (!Sizes[size_t(Dim)] || Next == Loops.size())
      continue;
    if (Dim == Spread)
      Loops[Next]->setAttr(IsSpread, B.getUnitAttr());
    Next++;
  }

  return success();
}

/// Do the same for all operations with the attribute \p Mark.
LogicalResult Tiler::tileAll(StringRef Mark, ArrayRef<int64_t> Sizes,
                             ArrayRef<int64_t> Order, bool Fuse) {
  SmallVector<LinalgOp> All;
  Func.walk([&](LinalgOp Op) {
    if (Op->hasAttr(Mark))
      All.push_back(Op);
  });

  for (LinalgOp Op : All) {
    if (failed(tile(Op, Sizes, Order, Fuse)))
      return failure();
  }

  return success();
}

/// Give the last iteration of loops a copy of its own if it is smaller, so that
/// all tiles have a known size.
LogicalResult Tiler::peelAll() {
  SmallVector<scf::ForOp> All;
  // The distributed loop is already cut, and begins and ends between tiles.
  resolveLengths(Func);
  Func.walk([&](scf::ForOp Loop) {
    if (Loop->hasAttr(IsCut) || !getConstantIntValue(Loop.getLowerBound()))
      return;
    // Larger tiles may have any size, as they are cut again.
    constexpr int64_t MostOpen = 64;
    auto Step = getConstantIntValue(Loop.getStep());
    if (getConstantIntValue(Loop.getUpperBound()) ||
        (Step && *Step > 1 && *Step <= MostOpen))
      All.push_back(Loop);
  });

  for (scf::ForOp Loop : All)
    peelLoop(B, Loop);
  cutSpread();

  return cleanTiles(Func);
}

/// Limit the distributed loops to the units of this call.
void Tiler::cutSpread() {
  Func.walk([&](scf::ForOp Loop) {
    if (!Loop->removeAttr(IsSpread))
      return;

    Location Loc = Loop.getLoc();
    B.setInsertionPoint(Loop);

    // The index of a single iteration is known, but whether this call runs it
    // is not.
    auto Start = getConstantIntValue(Loop.getLowerBound());
    auto End = getConstantIntValue(Loop.getUpperBound());
    if (Start && End && *End - *Start <= *getConstantIntValue(Loop.getStep()))
      Loop.getInductionVar().replaceAllUsesWith(Loop.getLowerBound());

    Loop->setAttr(IsCut, B.getUnitAttr());
    Value Unit = arith::ConstantIndexOp::create(B, Loc, Grain);
    auto Flags = arith::IntegerOverflowFlags::nsw;
    if (Together)
      Unit = arith::MulIOp::create(B, Loc, Unit, Together, Flags);
    Value First = arith::MulIOp::create(B, Loc, Lo, Unit, Flags);
    Value Last = arith::MulIOp::create(B, Loc, Hi, Unit, Flags);

    Loop.setLowerBound(
        arith::MaxSIOp::create(B, Loc, Loop.getLowerBound(), First));
    Loop.setUpperBound(
        arith::MinSIOp::create(B, Loc, Loop.getUpperBound(), Last));
  });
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

LogicalResult Tiler::runSquares(int Row, int Column) {
  LoopNest Loops(Root);
  SmallVector<int64_t> Sizes(Loops.Sizes.size(), 0), Order;

  for (unsigned Dim : Loops.Parallel) {
    Sizes[Dim] = Loops.Sizes[Dim] > 1;
    if (int(Dim) != Row && int(Dim) != Column)
      Order.push_back(Dim);
  }
  Order.push_back(Row);
  Order.push_back(Column);

  // Squares of whole cache lines come first if the lines of a column do not
  // stay in a cache: then each line is read once.
  int64_t Line = 512 / std::max(getBitWidth(Root.getDpsInits()[0]), 8u);
  if (Line > 8 && Loops.Sizes[size_t(Row)] >= 2 * Line &&
      Loops.Sizes[size_t(Column)] * 64 > int64_t(Target.L1Bytes)) {
    Sizes[size_t(Row)] = Sizes[size_t(Column)] = Line;
    chooseSpread(Sizes);
    if (failed(tileAll(IsRoot, Sizes, Order, false)) || failed(peelAll()))
      return failure();
    Spread = -1;
    llvm::fill(Sizes, 0);
  }

  Sizes[size_t(Row)] = Sizes[size_t(Column)] = 8;
  if (!Func->hasAttr(mark::Units))
    chooseSpread(Sizes);
  if (failed(tileAll(IsRoot, Sizes, Order, false)) || failed(peelAll()))
    return failure();

  markSmall(Func);

  return success();
}

/// Return how many elements to compute at once if the step computes contiguous
/// bits from larger elements, or the other way round. LLVM would join and split
/// the bits one by one. Return 0 for other steps.
int64_t Tiler::findBits() {
  auto Op = dyn_cast<linalg::GenericOp>(Root.getOperation());
  if (!Op || Core || Op.getNumDpsInits() != 1 || !Op.getNumLoops() ||
      hasDynamicLengths(Func))
    return 0;
  for (Operation &X : *Op.getBlock()) {
    if (isa<tensor::ExtractOp, linalg::IndexOp>(X) ||
        isa<math::MathDialect>(X.getDialect()))
      return 0;
  }

  int Last = int(Op.getNumLoops()) - 1;
  unsigned Widest = 1;
  bool Some = false;
  for (OpOperand &X : Op->getOpOperands()) {
    AffineMap Map = Op.getMatchingIndexingMap(&X);
    unsigned Bits = getBitWidth(X.get());
    if (hasDim(Map, Last) && !isDenseAlong(Map, Last))
      return 0;
    Widest = std::max(Widest, Bits);
    if (Bits >= 8)
      continue;
    // Each row begins with a byte.
    auto Ty = dyn_cast<RankedTensorType>(X.get().getType());
    if (Bits != 1 || !Ty || !isa<BlockArgument>(X.get()) ||
        !hasDim(Map, Last) ||
        (Ty.getRank() > 1 && Ty.getShape().back() % 8 != 0))
      return 0;
    Some = true;
  }
  int64_t Width = Widest <= 32 ? 64 : 32;
  return Some && Widest >= 8 && Widest <= 64 &&
                 Op.getStaticLoopRanges()[size_t(Last)] >= Width
             ? Width
             : 0;
}

LogicalResult Tiler::runBits(int64_t Width) {
  LoopNest Loops(Root);
  SmallVector<int64_t> Sizes(Loops.Sizes.size(), 0), Order;
  for (unsigned Dim : Loops.Parallel) {
    Sizes[Dim] = Loops.Sizes[Dim] > 1;
    Order.push_back(Dim);
  }
  Sizes.back() = Width;

  chooseSpread(Sizes);
  if (failed(tileAll(IsRoot, Sizes, Order, false)) || failed(peelAll()))
    return failure();
  Func.walk([&](LinalgOp Op) { Op->setAttr(mark::Small, B.getUnitAttr()); });
  return success();
}

/// Run element by element.
LogicalResult Tiler::runElements() {
  LoopNest Loops(Root);
  SmallVector<int64_t> Sizes(Loops.Sizes.size(), 0), Order;

  for (unsigned Dim : Loops.Parallel) {
    Sizes[Dim] = Loops.Sizes[Dim] > 1;
    Order.push_back(Dim);
  }
  for (unsigned Dim : Loops.Reduced)
    Order.push_back(Dim);

  chooseSpread(Sizes);
  if (llvm::all_of(Sizes, [](int64_t N) { return N == 0; }))
    return success();
  if (failed(tileAll(IsRoot, Sizes, Order, true)))
    return failure();
  cutSpread();

  return success();
}

/// Return the dimension of the results if each is a sum along contiguous
/// operands, and some of these are the same for all results. Return -1 for
/// others.
int Tiler::findSharedRow() {
  constexpr int64_t LeastLength = 32;
  if (!Core)
    return -1;
  LoopNest Loops(Core);
  // The root may take each sum once.
  if ((Core != Root && Root.getNumLoops() != Loops.Parallel.size()) ||
      !isa<linalg::GenericOp>(Core.getOperation()) || !isPlain(Core) ||
      Core.getNumDpsInits() != 1 || Loops.Parallel.empty() ||
      Loops.Reduced.size() != 1 || Loops.Sizes[Loops.Reduced[0]] < LeastLength)
    return -1;

  int Row = int(Loops.Parallel.back()), Along = int(Loops.Reduced[0]);
  if (Core != Root && Along != int(Loops.Sizes.size()) - 1)
    return -1;
  bool IsShared = false;
  for (OpOperand *X : Core.getDpsInputOperands()) {
    AffineMap Map = Core.getMatchingIndexingMap(X);
    if (hasDim(Map, Along) && !isDenseAlong(Map, Along))
      return -1;
    IsShared |= hasDim(Map, Along) && !hasDim(Map, Row);
  }
  return IsShared && Loops.Sizes[size_t(Row)] >= RowsAtOnce ? Row : -1;
}

/// Return how many results along \p Row to compute before the next index of the
/// other loops, so that what these read again is still in a cache. Return 0 if
/// all of it fits, or if nothing is read again.
int64_t Tiler::getRowsInCache(unsigned Row) {
  LoopNest Loops(Core);
  int64_t Bytes = 0, Again = 1;
  for (unsigned Dim : Loops.Parallel)
    Again *= Dim == Row ? 1 : Loops.Sizes[Dim];
  for (OpOperand *X : Core.getDpsInputOperands()) {
    AffineMap Map = Core.getMatchingIndexingMap(X);
    if (!hasDim(Map, int(Row)))
      continue;
    if (llvm::any_of(Loops.Parallel, [&](unsigned Dim) {
          return Dim != Row && hasDim(Map, int(Dim));
        }))
      return 0;
    Bytes += Loops.Sizes[Loops.Reduced[0]] * getBitWidth(X->get()) / 8;
  }
  int64_t Size = Loops.Sizes[Row];
  if (!Bytes || Again < 8 || Spread == int(Row) ||
      Size * Bytes <= int64_t(Target.L1Bytes) / 2)
    return 0;

  // Long rows only fit into the second cache.
  int64_t Room = Target.L1Bytes / 2;
  if (Room / Bytes < 2 * RowsAtOnce)
    Room = Target.L2Bytes / 2;
  int64_t Block = std::max(Room / Bytes / RowsAtOnce, int64_t(1)) * RowsAtOnce;
  return Block < Size ? Block : 0;
}

/// Compute a few sums at once, which share what they read. The loop along the
/// operands is the outer one, and LLVM makes vectors of it.
LogicalResult Tiler::runSums(unsigned Row) {
  LoopNest Loops(Core);
  int64_t Lanes = Target.VectorBits / getBitWidth(Core.getDpsInits()[0]);
  size_t Rank = Root.getNumLoops();
  SmallVector<int64_t> Sizes(Rank, 0), Order;
  for (unsigned Dim : Loops.Parallel) {
    Sizes[Dim] = Dim == Row ? RowsAtOnce : Loops.Sizes[Dim] > 1;
    Order.push_back(Dim);
  }
  if (Core == Root)
    Order.push_back(Loops.Reduced[0]);

  chooseSpread(Sizes);
  if (int64_t Block = getRowsInCache(Row)) {
    SmallVector<int64_t> Outer(Rank, 0);
    Outer[Row] = Block;
    int Shared = std::exchange(Spread, -1);
    if (failed(tileAll(IsRoot, Outer, Order, true)) || failed(peelAll()))
      return failure();
    Spread = Shared;
  }
  if (failed(tileAll(IsRoot, Sizes, Order, true)) || failed(peelAll()))
    return failure();

  // Each lane has a sum of its own, and these are added at the end.
  Spread = -1;
  unsigned Along = Loops.Reduced[0];
  SmallVector<int64_t> Cut(Loops.Sizes.size(), 0);
  Cut[Along] = 2 * Lanes;
  scf::SCFTilingOptions Options;
  Options.setTileSizes(getAsIndexOpFoldResult(B.getContext(), Cut));
  Options.setReductionTilingStrategy(
      ReductionTilingStrategy::PartialReductionOuterReduction);
  Options.setReductionDims({Along});

  SmallVector<LinalgOp> All;
  Func.walk([&](LinalgOp Op) {
    if (Op->hasAttr(IsCore))
      All.push_back(Op);
  });
  for (LinalgOp Op : All) {
    // The sums of a part whose size is not known would have no place.
    if (llvm::any_of(Loops.Parallel,
                     [&](unsigned Dim) { return isDynamic(Op, int(Dim)); }))
      continue;
    B.setInsertionPoint(Op);
    auto Done =
        scf::tileUsingSCF(B, cast<TilingInterface>(Op.getOperation()), Options);
    if (failed(Done))
      return failure();
    B.replaceOp(Op, Done->replacements);
  }
  if (failed(peelAll()))
    return failure();
  markSmall(Func);
  return success();
}

/// Run all operations for one row after another.
LogicalResult Tiler::runRows(unsigned Rows) {
  LoopNest Loops(Root);
  SmallVector<int64_t> Sizes(Loops.Sizes.size(), 0);
  for (unsigned Dim = 0; Dim < Rows; ++Dim)
    Sizes[Dim] = Loops.Sizes[Dim] > 1;

  chooseSpread(Sizes);
  if (failed(tileAll(IsRoot, Sizes,
                     llvm::to_vector(llvm::seq<int64_t>(0, Sizes.size())),
                     true)))
    return failure();
  cutSpread();
  return cleanTiles(Func);
}

LogicalResult Tiler::run() {
  Location Loc = Func.getLoc();
  unsigned Count = Func.getNumArguments();
  Type Idx = B.getIndexType();

  if (hasDynamicLengths(Func)) {
    if (failed(Func.insertArgument(Count, Idx, {}, Loc)))
      return failure();
    Together = Func.getArgument(Count++);
    Func->setAttr(mark::UnitTerms, B.getDenseI64ArrayAttr({}));
  }
  if (failed(Func.insertArguments({Count, Count}, {Idx, Idx}, {{}, {}},
                                  {Loc, Loc})))
    return failure();
  Lo = Func.getArgument(Count);
  Hi = Func.getArgument(Count + 1);

  Func.walk([&](LinalgOp Op) {
    Root = Op;
    if (Op.getNumReductionLoops())
      Core = Op;
  });

  // Updates run one after another, unless each unit has its own part.
  if (!Root) {
    int64_t Units = 1;
    Func.walk([&](ScatterOp Op) {
      if (Op.hasOwnRows())
        Units = Op.getSizes()[0];
      if (ShapedType::isDynamic(Units))
        setOpenUnits(Op.getDynamic()[0]);
    });
    Func.walk([&](WordsOp Op) { Units = Op.getNumParts(); });
    if (!ShapedType::isDynamic(Units))
      setUnits(Units);
    return success();
  }

  Root->setAttr(IsRoot, B.getUnitAttr());
  if (Core)
    Core->setAttr(IsCore, B.getUnitAttr());

  int Row, Column;
  LogicalResult Done = Core ? splitPanels() : success();

  if (auto Rows = Func->getAttrOfType<IntegerAttr>(mark::Rows))
    Done = runRows(unsigned(Rows.getInt()));
  else if (auto Micro = findKernel())
    Done = runKernel(*Micro);
  else if (int Shared = findSharedRow(); Shared >= 0)
    Done = runSums(unsigned(Shared));
  else if (int64_t Width = findBits())
    Done = runBits(Width);
  else if (isTransposed(Row, Column))
    Done = runSquares(Row, Column);
  else
    Done = runElements();

  Func.walk([&](LinalgOp Op) {
    Op->removeAttr(IsRoot);
    Op->removeAttr(IsCore);
  });

  return Done;
}

struct TileLoops : PassWrapper<TileLoops, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLoops)

  TargetInfo Target;

  explicit TileLoops(const TargetInfo &Target) : Target(Target) {}

  StringRef getArgument() const final { return "yo-tile"; }
  StringRef getDescription() const final { return "Cut loops into tiles"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<affine::AffineDialect, bufferization::BufferizationDialect,
             scf::SCFDialect>();
  }

  void runOnOperation() final {
    if (getOperation()->hasAttr(mark::Step) &&
        failed(Tiler(getOperation(), Target).run()))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createTileLoopsPass(const TargetInfo &Target) {
  return std::make_unique<TileLoops>(Target);
}

} // namespace yo
