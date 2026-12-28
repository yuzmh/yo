//===- TileLoops.cpp - Loops for a processor ------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// There are these shapes of loops:
//
//   - Products like that of matrices, see TileProducts.cpp.
//   - Sums that share what they read, see TileSums.cpp.
//   - A transposition goes through squares as large as a vector.
//   - Loops that read or write single bits, next to larger elements, take a
//     word of bits at once.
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
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "yo/IR/YoDialect.h"
#include "yo/Transforms/Tiler.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/// The distributed loop, and one that is already limited to units.
static constexpr llvm::StringLiteral IsSpread = "yo.spread";
static constexpr llvm::StringLiteral IsCut = "yo.done";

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
LogicalResult Tiler::tile(LinalgOp Op, ArrayRef<OpFoldResult> Sizes,
                          ArrayRef<int64_t> Order, bool Fuse) {
  auto Tiled = cast<TilingInterface>(Op.getOperation());
  scf::SCFTilingOptions Options;
  Options.setTileSizes(Sizes);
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
    if (isConstantIntValue(Sizes[size_t(Dim)], 0) || Next == Loops.size())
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
    if (failed(tile(Op, getAsIndexOpFoldResult(B.getContext(), Sizes), Order,
                    Fuse)))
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
    if (failed(tileAll(IsRoot, Sizes, Order, false)))
      return failure();
    // Only the smaller squares need a known size.
    resolveLengths(Func);
    cutSpread();
    if (failed(cleanTiles(Func)))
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
    Done = isOpen(*Micro) ? runOpenKernel(*Micro) : runKernel(*Micro);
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

namespace {

struct TileLoopsPass : PassWrapper<TileLoopsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLoopsPass)

  TargetInfo Target;

  explicit TileLoopsPass(const TargetInfo &Target) : Target(Target) {}

  StringRef getArgument() const final { return "yo-tile"; }
  StringRef getDescription() const final { return "Cut loops into tiles"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<affine::AffineDialect, bufferization::BufferizationDialect,
             memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    if (getOperation()->hasAttr(mark::Step) &&
        failed(Tiler(getOperation(), Target).run()))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> yo::createTileLoopsPass(const TargetInfo &Target) {
  return std::make_unique<TileLoopsPass>(Target);
}
