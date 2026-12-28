//===- TileSums.cpp - Sums that share what they read ----------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A few sums along the rows of a matrix run at once, so that what they all read
// is loaded once.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "yo/Transforms/Tiler.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/// How many sums are computed at once.
static constexpr int64_t RowsAtOnce = 4;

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
