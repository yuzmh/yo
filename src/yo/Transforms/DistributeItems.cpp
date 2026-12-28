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

/// The items that run in step at least.
constexpr int64_t WaveSize = 32;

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

/// The part of the result that one work item computes. Dimensions are -1 if
/// there are none, and then the item computes one element.
struct ItemTile {
  /// The dimension that is contiguous in the result.
  int Wide = -1;
  int64_t Width = 1;

  /// A dimension that shares what is read, or that is contiguous in an operand.
  int Tall = -1;
  int64_t Height = 1;

  /// The most items of a group that lie next to each other in a row.
  int64_t Row = 1;
};

/// Return the only operation of \p Func that reduces, or null.
LinalgOp findCore(func::FuncOp Func) {
  LinalgOp Core;
  bool Good = true;
  Func.walk([&](LinalgOp Op) {
    if (!Op.getNumReductionLoops())
      return;
    Good &= !Core;
    Core = Op;
  });
  return Good ? Core : LinalgOp();
}

/// Return the dimension of \p Root that stands for \p Dim of \p Core, or -1.
int getRootDim(LinalgOp Root, LinalgOp Core, unsigned Dim) {
  if (Root == Core)
    return int(Dim);
  auto At = Core.getMatchingIndexingMap(Core.getDpsInitOperand(0))
                .getResultPosition(getAffineDimExpr(Dim, Core.getContext()));
  if (!At)
    return -1;
  for (OpOperand *X : Root.getDpsInputOperands()) {
    if (X->get() == Core->getResult(0))
      return getDimOf(Root.getMatchingIndexingMap(X).getResult(*At));
  }
  return -1;
}

/// Choose the tile of an item. An element that is read serves several results,
/// and neighbors in memory are read at once.
ItemTile findTile(func::FuncOp Func, LinalgOp Root, int64_t Cores) {
  ItemTile None, Tile;
  LinalgOp Core = findCore(Func);
  bool Good = true;
  Func.walk([&](LinalgOp Op) {
    if (isa<linalg::FillOp>(Op))
      return;
    Good &= isPlain(Op) && Op.getNumDpsInits() == 1 &&
            (!Op.getNumReductionLoops() || Op == Core) &&
            llvm::all_of(Op.getIndexingMapsArray(), [](AffineMap Map) {
              return Map.isProjectedPermutation();
            });
  });
  if (!Good)
    return None;

  SmallVector<int64_t> Loops = getLoopSizes(Root);
  Tile.Wide =
      getLastDim(Root.getMatchingIndexingMap(Root.getDpsInitOperand(0)));
  if (Tile.Wide < 0)
    return None;

  if (!Core) {
    // The rows of an operand become columns.
    for (OpOperand *X : Root.getDpsInputOperands()) {
      AffineMap Map = Root.getMatchingIndexingMap(X);
      int Last = getLastDim(Map);
      if (Last >= 0 && Last != Tile.Wide && hasDim(Map, Tile.Wide))
        Tile.Tall = Last;
    }
    Tile.Width = 4;
    Tile.Height = 8;
    // Two items, or few more, write a line of the cache together.
    constexpr int64_t RowBits = 512;
    Tile.Row = std::max<int64_t>(
        RowBits / (Tile.Width * getBitWidth(Root.getDpsInits()[0])), 1);
  } else {
    if (llvm::any_of(Core.getDpsInputs(),
                     [](Value V) { return bool(V.getDefiningOp<LinalgOp>()); }))
      return None;
    SmallVector<unsigned> Parallel;
    Core.getParallelDims(Parallel);
    unsigned Wide = 0;
    for (unsigned Dim : Parallel) {
      if (getRootDim(Root, Core, Dim) == Tile.Wide)
        Wide = Dim;
    }
    for (unsigned Dim : Parallel) {
      int Out = getRootDim(Root, Core, Dim);
      if (Out < 0)
        return None;
      bool Shares = Dim != Wide &&
                    llvm::any_of(Core.getDpsInputOperands(), [&](OpOperand *X) {
                      AffineMap Map = Core.getMatchingIndexingMap(X);
                      return hasDim(Map, int(Wide)) && !hasDim(Map, int(Dim));
                    });
      if (Shares &&
          (Tile.Tall < 0 || Loops[size_t(Out)] > Loops[size_t(Tile.Tall)]))
        Tile.Tall = Out;
    }
    if (Tile.Tall < 0)
      return None;

    // Tiles save nothing if most of what they read is for one result only.
    // Then the items of a wave are better off with neighbors.
    int64_t Shared = 0, Own = 0;
    for (OpOperand *X : Core.getDpsInputOperands()) {
      AffineMap Map = Core.getMatchingIndexingMap(X);
      auto Has = [&](int Dim) {
        return llvm::any_of(Parallel, [&](unsigned I) {
          return getRootDim(Root, Core, I) == Dim && hasDim(Map, int(I));
        });
      };
      (Has(Tile.Wide) && Has(Tile.Tall) ? Own : Shared) +=
          getLikelyElements(cast<ShapedType>(X->get().getType()));
    }
    if (Own > Shared)
      return None;

    // The sums stay in registers of 32 bits, of which each item has 256.
    // Larger tiles read less, as long as enough items are left to fill the
    // units. The largest ones only leave room for few items at once, and so
    // need more to follow. Tall tiles are best, since the items of a wave share
    // what they read for each row.
    constexpr int64_t ItemsPerCore = 512, Large = 128, MostWidth = 8;
    // Lengths that are not known may turn out to be short.
    const int64_t Most = hasKnownLoops(Core) ? Large : 32;
    int64_t Results = 1;
    for (unsigned Dim : Parallel)
      Results *= getLoopSizes(Core)[Dim];
    int64_t Size =
        std::max(int64_t(getBitWidth(Core.getDpsInits()[0])) / 32, int64_t(1));
    for (;;) {
      int64_t Sums = 2 * Tile.Width * Tile.Height;
      bool IsLarge = Sums * Size >= Large;
      if (Sums * Size > Most ||
          Results / Sums < ItemsPerCore * Cores * (IsLarge ? 2 : 1))
        break;
      if (2 * Tile.Width <= Tile.Height && Tile.Width < MostWidth)
        Tile.Width *= 2;
      else
        Tile.Height *= 2;
    }
    Tile.Row = WaveSize;
  }

  if (Tile.Tall < 0 || Loops[size_t(Tile.Tall)] < 2 ||
      Loops[size_t(Tile.Wide)] < 2)
    return None;
  auto Limit = [&](int64_t Size, int Dim) {
    return std::min(Size, int64_t(llvm::bit_floor(uint64_t(Loops[Dim]))));
  };
  Tile.Width = Limit(Tile.Width, Tile.Wide);
  Tile.Height = Limit(Tile.Height, Tile.Tall);
  return Tile;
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

/// Cut the parallel loops of \p Root, so that each unit of work is one tile.
/// \p Lo is the number of the unit, and \p Cores those of the GPU.
LogicalResult cutLoops(IRRewriter &B, func::FuncOp Func, LinalgOp Root,
                       Value Lo, int64_t Cores) {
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
  ItemTile Tile;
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
  SmallVector<TileLoop> Loops;
  SmallVector<int> Numbers(All.size(), -1);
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

  Location Loc = Func.getLoc();
  auto Number = [&](int64_t N) -> Value {
    return arith::ConstantIndexOp::create(B, Loc, N);
  };
  auto Flags = arith::IntegerOverflowFlags::nsw;
  B.setInsertionPointToStart(&Func.getBody().front());
  int64_t Units = 1;
  SmallVector<int64_t> Weights, Terms;
  for (TileLoop &Loop : Loops)
    Weights.push_back(Loop.Size);

  // What the digits so far count, as a number and as a value for the rest.
  Value Before;
  for (auto [Position, Digit] : llvm::enumerate(Digits)) {
    auto [I, N] = Digit;
    Value V = Lo;
    if (Units > 1)
      V = arith::DivUIOp::create(B, Loc, V, Number(Units));
    if (Before)
      V = arith::DivUIOp::create(B, Loc, V, Before);

    // How many tiles or groups of them a dynamic length has.
    Value Count;
    auto Length = dyn_cast<Value>(Loops[size_t(I)].Length);
    if (Position >= NumInner && Length) {
      int64_t Weight = Weights[size_t(I)];
      Count = arith::DivUIOp::create(
          B, Loc,
          arith::AddIOp::create(B, Loc, Length, Number(Weight - 1), Flags),
          Number(Weight));
      Terms.append(
          {int64_t(cast<BlockArgument>(Length).getArgNumber()), Weight});
      N = 1;
    }
    if (Position + 1 < Digits.size())
      V = arith::RemUIOp::create(B, Loc, V, Count ? Count : Number(N));
    V = arith::MulIOp::create(B, Loc, V, Number(Weights[size_t(I)]), Flags);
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

  // Each loop now runs its part of the tile, which is at most one iteration.
  Func.walk([&](scf::ForOp Loop) {
    auto Attr = dyn_cast_or_null<IntegerAttr>(Loop->removeAttr(LoopNumber));
    if (!Attr)
      return;
    const TileLoop &Tile = Loops[size_t(Attr.getInt())];
    B.setInsertionPoint(Loop);
    Value First = Tile.Start;
    Value Last = arith::AddIOp::create(B, Loc, First, Number(Tile.Size), Flags);
    bool Short = bool(Loop->removeAttr(IsShort));
    if (Tile.IsMoved) {
      Value Length = getValueOrCreateConstantIndexOp(B, Loc, Tile.Length);
      auto Compare = [&](arith::CmpIPredicate Is, Value X, Value Y) -> Value {
        return arith::CmpIOp::create(B, Loc, Is, X, Y);
      };
      Value Fits =
          Compare(arith::CmpIPredicate::sge, Length, Number(Tile.Size));
      if (Short) {
        Last = arith::SelectOp::create(B, Loc, Fits, First, Length);
      } else {
        Value Runs = arith::AndIOp::create(
            B, Loc, Fits, Compare(arith::CmpIPredicate::slt, First, Length));
        First = arith::MinSIOp::create(
            B, Loc, First,
            arith::SubIOp::create(B, Loc, Length, Number(Tile.Size), Flags));
        Last = arith::AddIOp::create(B, Loc, First, Number(Tile.Size), Flags);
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
    return cutLoops(B, Func, Root, Func.getArgument(Count),
                    std::max(Target.NumCores, 1u));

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
