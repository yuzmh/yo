//===- ItemTile.cpp - What a work item computes ---------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Transforms/ItemTile.h"
#include "yo/Pipeline.h"
#include "yo/Runtime/Device.h"
#include "yo/Transforms/Shapes.h"
#include "yo/Transforms/Tiling.h"
#include "llvm/ADT/bit.h"

using namespace mlir;
using namespace yo;
using linalg::LinalgOp;

/// The items that run in step at least.
static constexpr int64_t WaveSize = 32;

LinalgOp yo::findCore(func::FuncOp Func) {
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
static int getRootDim(LinalgOp Root, LinalgOp Core, unsigned Dim) {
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

ItemTile yo::findTile(func::FuncOp Func, LinalgOp Root, int64_t Cores) {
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
