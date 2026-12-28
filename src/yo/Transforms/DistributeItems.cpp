//===- DistributeItems.cpp - Work items of a GPU --------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// All parallel loops are distributed. A work item runs one unit, whose number
// is the last argument but one of the step.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/ItemTile.h"
#include "yo/Transforms/Shapes.h"
#include "yo/Transforms/Tiling.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace yo {

namespace {

using linalg::LinalgOp;

void setUnits(func::FuncOp Func, int64_t Units) {
  Func->setAttr(mark::Units,
                Builder(Func.getContext()).getI64IntegerAttr(Units));
}

/// Name of the attribute of the operation that reduces.
constexpr llvm::StringLiteral IsCore = "yo.core";

/// Return whether units may write so many \p Elements each without sharing a
/// byte.
bool isWholeBytes(LinalgOp Root, int64_t Elements) {
  Value Out = Root.getDpsInits()[0];

  return !Out.getDefiningOp<tensor::ExtractSliceOp>() &&
         Elements * getBitWidth(Out) % 8 == 0;
}

/// Cut the loops of \p Root into tiles of \p Sizes, together with all that it
/// reads from. \p Order lists the dimensions from the outermost loop.
LogicalResult cut(IRRewriter &B, LinalgOp Root, ArrayRef<int64_t> Sizes,
                  ArrayRef<int64_t> Order) {
  scf::SCFTileAndFuseOptions Options;
  Options.tilingOptions
      .setTileSizes(getAsIndexOpFoldResult(B.getContext(), Sizes))
      .setInterchange(Order);

  B.setInsertionPoint(Root);
  auto Done = scf::tileConsumerAndFuseProducersUsingSCF(
      B, cast<TilingInterface>(Root.getOperation()), Options);
  if (failed(Done))
    return failure();
  for (OpResult V : Root->getResults())
    B.replaceAllUsesWith(V, Done->replacements.lookup(V));

  return success();
}

/// Cut the sums of each core into single steps, whose results are in registers.
LogicalResult cutSums(IRRewriter &B, func::FuncOp Func) {
  SmallVector<LinalgOp> Cores;
  Func.walk([&](LinalgOp Op) {
    if (Op->removeAttr(IsCore))
      Cores.push_back(Op);
  });
  for (LinalgOp Core : Cores) {
    SmallVector<int64_t> Sizes;
    for (utils::IteratorType Kind : Core.getIteratorTypesArray())
      Sizes.push_back(Kind == utils::IteratorType::reduction);
    scf::SCFTilingOptions Options;
    Options.setTileSizes(getAsIndexOpFoldResult(B.getContext(), Sizes));
    B.setInsertionPoint(Core);
    auto Done = scf::tileUsingSCF(B, cast<TilingInterface>(Core.getOperation()),
                                  Options);
    if (failed(Done))
      return failure();
    B.replaceOp(Core, Done->replacements);
  }
  return success();
}

/// Return how many of \p Count tiles, but at most \p Most, lie next to each
/// other in a group. It is a power of two that leaves few items without work.
int64_t getItemsInRow(int64_t Count, int64_t Most) {
  int64_t N = Most;
  while (N > 1 && (int64_t(llvm::alignTo(Count, N)) - Count) * 4 > Count)
    N /= 2;
  return N;
}

/// A loop over tiles, and the number of the one that an item computes.
struct TileLoop {
  int64_t Size, Count;

  /// The iterations of the loop that is cut.
  OpFoldResult Length;
  Value Start;

  /// Whether some items have no tile, or a smaller one.
  bool IsPartial;

  /// Whether the last tile moves back to be whole, and so computes some results
  /// of its neighbor again.
  bool IsMoved;
};

/// Names of the attributes with the number of the tile loop that a loop is, and
/// of loops for a length that is shorter than a tile.
constexpr llvm::StringLiteral LoopNumber = "yo.loop";
constexpr llvm::StringLiteral IsShort = "yo.short";

/// Return whether two items may compute the same result. They may not if the
/// step works in place, or adds to its result.
bool canRepeat(func::FuncOp Func) {
  bool Good = true;
  Func.walk([&](LinalgOp Op) {
    OpOperand *Out = Op.getDpsInitOperand(0);
    AffineMap Map = Op.getMatchingIndexingMap(Out);
    if (isa<BlockArgument>(Out->get()))
      Good &= !Op.payloadUsesValueFromOperand(Out);
    for (OpOperand *X : Op.getDpsInputOperands())
      Good &=
          !isa<BlockArgument>(X->get()) || Op.getMatchingIndexingMap(X) != Map;
  });
  return Good;
}

/// Cuts the parallel loops of a step, so that each unit of work is one tile.
class ItemCutter {
public:
  /// \p Unit is the argument with the number of the unit.
  ItemCutter(func::FuncOp Func, LinalgOp Root, Value Unit)
      : Func(Func), Root(Root), Unit(Unit), B(Func.getContext()),
        Loc(Func.getLoc()) {}

  /// Cut the step for a GPU with \p Cores cores.
  LogicalResult run(int64_t Cores);

private:
  func::FuncOp Func;
  LinalgOp Root;
  Value Unit;
  IRRewriter B;
  Location Loc;

  ItemTile Tile;
  SmallVector<TileLoop> Loops;

  /// The number of the tile loop over each dimension, or -1.
  SmallVector<int> Numbers;

  static constexpr auto Flags = arith::IntegerOverflowFlags::nsw;

  Value getNumber(int64_t N) {
    return arith::ConstantIndexOp::create(B, Loc, N);
  }
  int64_t placeTiles();
  void splitEnds();
  void runOwnTile(scf::ForOp Loop, const TileLoop &Tile);
};

/// Compute from the number of the unit where its tile starts. Return how many
/// units there are, without dynamic lengths.
int64_t ItemCutter::placeTiles() {
  // The number of a unit has these digits, the lowest first. A group gets a
  // rectangle of tiles, and each wave a part of a row, so that the items of a
  // wave read from the same cache lines.
  SmallVector<std::pair<int, int64_t>> Digits;
  SmallVector<int64_t> Left;
  for (TileLoop &Loop : Loops)
    Left.push_back(Loop.Count);
  if (Tile.Tall >= 0) {
    int Wide = Numbers[size_t(Tile.Wide)], Tall = Numbers[size_t(Tile.Tall)];
    int64_t Row = getItemsInRow(Left[size_t(Wide)], Tile.Row);
    int64_t Rows = getItemsInRow(Left[size_t(Tall)], GroupSize / Row);
    for (auto [I, N] : {std::pair(Wide, Row), std::pair(Tall, Rows)}) {
      TileLoop &Loop = Loops[size_t(I)];
      Loop.IsPartial |= Loop.Count % N != 0;
      Digits.push_back({I, N});
      Left[size_t(I)] = int64_t(llvm::divideCeil(Loop.Count, N));
    }
  }
  size_t NumInner = Digits.size();
  for (size_t I = Loops.size(); I--;)
    Digits.push_back({int(I), Left[I]});

  B.setInsertionPointToStart(&Func.getBody().front());
  int64_t Units = 1;
  SmallVector<int64_t> Weights, Terms;
  for (TileLoop &Loop : Loops)
    Weights.push_back(Loop.Size);

  // What the digits so far count, as a number and as a value for the rest.
  Value Before;
  for (auto [Position, Digit] : llvm::enumerate(Digits)) {
    auto [I, N] = Digit;
    Value V = Unit;
    if (Units > 1)
      V = arith::DivUIOp::create(B, Loc, V, getNumber(Units));
    if (Before)
      V = arith::DivUIOp::create(B, Loc, V, Before);

    // How many tiles or groups of them a dynamic length has.
    Value Count;
    auto Length = dyn_cast<Value>(Loops[size_t(I)].Length);
    if (Position >= NumInner && Length) {
      int64_t Weight = Weights[size_t(I)];
      Count = arith::DivUIOp::create(
          B, Loc,
          arith::AddIOp::create(B, Loc, Length, getNumber(Weight - 1), Flags),
          getNumber(Weight));
      Terms.append(
          {int64_t(cast<BlockArgument>(Length).getArgNumber()), Weight});
      N = 1;
    }
    if (Position + 1 < Digits.size())
      V = arith::RemUIOp::create(B, Loc, V, Count ? Count : getNumber(N));
    V = arith::MulIOp::create(B, Loc, V, getNumber(Weights[size_t(I)]), Flags);
    Value &Start = Loops[size_t(I)].Start;
    Start = Start ? arith::AddIOp::create(B, Loc, Start, V, Flags) : V;
    Weights[size_t(I)] *= N;
    Units *= N;
    if (Count)
      Before =
          Before ? arith::MulIOp::create(B, Loc, Before, Count, Flags) : Count;
  }
  if (Func->hasAttr(mark::UnitTerms))
    Func->setAttr(mark::UnitTerms, B.getDenseI64ArrayAttr(Terms));
  return Units;
}

/// Let all tiles have a known size, also those at the end.
void ItemCutter::splitEnds() {
  // Smaller tiles at the end get loops of their own, so that all have a known
  // size. Inner loops come first, as the others are copied with them.
  SmallVector<scf::ForOp> Nest;
  Func.walk([&](scf::ForOp Loop) {
    if (Loop->hasAttr(LoopNumber))
      Nest.push_back(Loop);
  });
  for (scf::ForOp Loop : Nest) {
    const TileLoop &Tile =
        Loops[size_t(Loop->getAttrOfType<IntegerAttr>(LoopNumber).getInt())];
    scf::ForOp Rest = peelLoop(B, Loop);
    if (!Rest || !Tile.IsMoved)
      continue;
    if (getConstantIntValue(Tile.Length)) {
      B.replaceOp(Rest, Rest.getInitArgs());
      continue;
    }
    // Only one of both runs. The one for short lengths comes first, so that it
    // needs no registers while the other one runs.
    Rest->setAttr(IsShort, B.getUnitAttr());
    SmallVector<Value> Before(Loop.getInitArgs());
    B.replaceAllUsesWith(Rest.getResults(), Loop.getResults());
    Rest.getInitArgsMutable().assign(Before);
    Rest->moveBefore(Loop);
    Loop.getInitArgsMutable().assign(Rest.getResults());
  }
}

/// Let \p Loop run its part of the tile of the unit, which is at most one
/// iteration.
void ItemCutter::runOwnTile(scf::ForOp Loop, const TileLoop &Tile) {
  B.setInsertionPoint(Loop);
  Value First = Tile.Start;
  Value Last =
      arith::AddIOp::create(B, Loc, First, getNumber(Tile.Size), Flags);
  bool Short = bool(Loop->removeAttr(IsShort));
  if (Tile.IsMoved) {
    Value Length = getValueOrCreateConstantIndexOp(B, Loc, Tile.Length);
    auto Compare = [&](arith::CmpIPredicate Is, Value X, Value Y) -> Value {
      return arith::CmpIOp::create(B, Loc, Is, X, Y);
    };
    Value Fits =
        Compare(arith::CmpIPredicate::sge, Length, getNumber(Tile.Size));
    if (Short) {
      Last = arith::SelectOp::create(B, Loc, Fits, First, Length);
    } else {
      Value Runs = arith::AndIOp::create(
          B, Loc, Fits, Compare(arith::CmpIPredicate::slt, First, Length));
      First = arith::MinSIOp::create(
          B, Loc, First,
          arith::SubIOp::create(B, Loc, Length, getNumber(Tile.Size), Flags));
      Last = arith::AddIOp::create(B, Loc, First, getNumber(Tile.Size), Flags);
      Last = arith::SelectOp::create(B, Loc, Runs, Last, First);
    }
  } else if (Tile.IsPartial) {
    auto Begin = getConstantIntValue(Loop.getLowerBound());
    auto End = getConstantIntValue(Loop.getUpperBound());
    if (Begin && End && *End - *Begin <= Tile.Size)
      Loop.getInductionVar().replaceAllUsesWith(Loop.getLowerBound());
    First = arith::MaxSIOp::create(B, Loc, First, Loop.getLowerBound());
    Last = arith::MinSIOp::create(B, Loc, Last, Loop.getUpperBound());
  }
  Loop.setLowerBound(First);
  Loop.setUpperBound(Last);
}

LogicalResult ItemCutter::run(int64_t Cores) {
  SmallVector<int64_t> All = getLoopSizes(Root);
  SmallVector<OpFoldResult> Lengths = findLoopLengths(Root);
  SmallVector<unsigned> Parallel, Reduced;
  Root.getParallelDims(Parallel);
  Root.getReductionDims(Reduced);
  SmallVector<int64_t> Sizes(All.size(), 0), Order;
  unsigned Bits = getBitWidth(Root.getDpsInits()[0]);
  int Column =
      getLastDim(Root.getMatchingIndexingMap(Root.getDpsInitOperand(0)));

  for (unsigned Dim : Parallel) {
    Sizes[Dim] = All[Dim] > 1;
    Order.push_back(Dim);
  }
  for (unsigned Dim : Reduced)
    Order.push_back(Dim);
  if (llvm::none_of(Sizes, [](int64_t N) { return N; }))
    return setUnits(Func, 1), success();

  // An item writes whole bytes, or else one item writes all.
  bool Single = false;
  if (Bits < 8) {
    int64_t Together = 8 / Bits;
    Single = Column < 0 || !hasKnownLoops(Root) ||
             !isWholeBytes(Root, Together) || All[size_t(Column)] % Together ||
             All[size_t(Column)] == Together;
    if (!Single)
      Sizes[size_t(Column)] = Together;
  } else {
    Tile = findTile(Func, Root, Cores);
  }
  if (Tile.Tall >= 0) {
    Sizes[size_t(Tile.Wide)] = Tile.Width;
    Sizes[size_t(Tile.Tall)] = Tile.Height;
    if (LinalgOp Core = findCore(Func))
      Core->setAttr(IsCore, B.getUnitAttr());
  }

  // Without its length, a loop cannot be a part of the number of a unit.
  for (OpFoldResult Length : Lengths)
    Single |= getConstantIntValue(Length) == ShapedType::kDynamic;

  const bool CanMove = Tile.Tall >= 0 && canRepeat(Func);
  if (failed(cut(B, Root, Sizes, Order)))
    return failure();
  resolveLengths(Func);
  if (Single)
    return setUnits(Func, 1), success();

  // The loops are in the order of Order.
  Numbers.assign(All.size(), -1);
  for (int64_t Dim : Order) {
    int64_t Size = Sizes[size_t(Dim)], Length = All[size_t(Dim)];
    if (!Size)
      continue;
    Numbers[size_t(Dim)] = int(Loops.size());
    bool IsPartial =
        Length % Size != 0 || !getConstantIntValue(Lengths[size_t(Dim)]);
    Loops.push_back({Size, int64_t(llvm::divideCeil(Length, Size)),
                     Lengths[size_t(Dim)], Value(), IsPartial,
                     CanMove && IsPartial && Size > 1});
  }
  size_t Next = 0;
  Func.walk<WalkOrder::PreOrder>([&](scf::ForOp Loop) {
    if (Next < Loops.size())
      Loop->setAttr(LoopNumber, B.getI64IntegerAttr(int64_t(Next++)));
  });

  int64_t Units = placeTiles();
  splitEnds();
  Func.walk([&](scf::ForOp Loop) {
    if (auto Attr = dyn_cast_or_null<IntegerAttr>(Loop->removeAttr(LoopNumber)))
      runOwnTile(Loop, Loops[size_t(Attr.getInt())]);
  });
  setUnits(Func, Units);

  if (Tile.Tall < 0)
    return success();
  if (failed(cleanTiles(Func)) || failed(cutSums(B, Func)))
    return failure();
  markSmall(Func);
  return success();
}

struct DistributeItems
    : PassWrapper<DistributeItems, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DistributeItems)

  TargetInfo Target;

  explicit DistributeItems(const TargetInfo &Target) : Target(Target) {}

  StringRef getArgument() const final { return "yo-item"; }
  StringRef getDescription() const final { return "Make work items"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<affine::AffineDialect, scf::SCFDialect>();
  }

  void runOnOperation() final {
    func::FuncOp Func = getOperation();
    if (!Func->hasAttr(mark::Step))
      return;
    if (failed(run(Func)))
      return signalPassFailure();

    // An item only needs its own part of a temporary tensor.
    RewritePatternSet Set(&getContext());
    tensor::populateFoldTensorEmptyPatterns(Set);
    if (failed(applyPatternsGreedily(Func, std::move(Set))))
      signalPassFailure();
  }

  LogicalResult run(func::FuncOp Func);
};

/// Return how many updates of \p Op each item should do in memory of its group,
/// or 0 if they should go to the result at once. The items of a GPU wait for
/// each other if they change the same element, and memory of a group is close.
int64_t getBatch(ScatterOp Op, int64_t Cores) {
  constexpr int64_t MostBytes = 16 << 10, LeastBatch = 16;
  auto Ty = cast<ShapedType>(Op.getDest().getType());
  unsigned Bits = Ty.getElementTypeBitWidth();
  if (!Op.getKind() || *Op.getKind() == ReductionKind::Mul ||
      !Ty.hasStaticShape() || !Op.getDynamic().empty() ||
      (Bits != 32 && Bits != 64) ||
      Bits != Op.getType().getIntOrFloatBitWidth() ||
      Ty.getNumElements() * Bits / 8 > MostBytes)
    return 0;

  // Each element of the copy has to stand for a few updates.
  int64_t Updates = 1;
  for (int64_t N : Op.getSizes())
    Updates *= N;
  int64_t Batch = std::max(16 * Ty.getNumElements() / GroupSize, LeastBatch);
  return Updates / (Batch * GroupSize) >= 2 * Cores ? Batch : 0;
}

LogicalResult DistributeItems::run(func::FuncOp Func) {
  IRRewriter B(&getContext());
  unsigned Count = Func.getNumArguments();
  Type Idx = B.getIndexType();
  Location Loc = Func.getLoc();

  if (hasDynamicLengths(Func)) {
    if (failed(Func.insertArgument(Count++, Idx, {}, Loc)))
      return failure();
    Func->setAttr(mark::UnitTerms, B.getDenseI64ArrayAttr({}));
  }
  if (failed(Func.insertArguments({Count, Count}, {Idx, Idx}, {{}, {}},
                                  {Loc, Loc})))
    return failure();

  LinalgOp Root;
  Func.walk([&](LinalgOp Op) { Root = Op; });
  if (Root)
    return ItemCutter(Func, Root, Func.getArgument(Count))
        .run(std::max(Target.NumCores, 1u));

  // Each update is a unit.
  int64_t Units = 1;
  SmallVector<int64_t> Terms;
  Func.walk([&](ScatterOp Op) {
    for (OpFoldResult N : Op.getMixedSizes()) {
      if (auto Number = getConstantIntValue(N))
        Units *= *Number;
      else
        Terms.append(
            {int64_t(cast<BlockArgument>(cast<Value>(N)).getArgNumber()), 1});
    }
  });
  if (!Terms.empty())
    Func->setAttr(mark::UnitTerms, B.getDenseI64ArrayAttr(Terms));

  Func.walk([&](ScatterOp Op) {
    if (int64_t Batch = getBatch(Op, Target.NumCores)) {
      Func->setAttr(mark::Batch, B.getI64IntegerAttr(Batch));
      Units = int64_t(llvm::divideCeil(Units, Batch * GroupSize)) * GroupSize;
    }
  });
  return setUnits(Func, Units), success();
}

} // namespace

std::unique_ptr<Pass> createDistributeItemsPass(const TargetInfo &Target) {
  return std::make_unique<DistributeItems>(Target);
}

} // namespace yo
