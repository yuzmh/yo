//===- ItemTile.h - What a work item computes -----------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_TRANSFORMS_ITEMTILE_H
#define YO_TRANSFORMS_ITEMTILE_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

namespace yo {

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
mlir::linalg::LinalgOp findCore(mlir::func::FuncOp Func);

/// Choose the tile of an item for a GPU with \p Cores cores. An element that is
/// read serves several results, and neighbors in memory are read at once.
ItemTile findTile(mlir::func::FuncOp Func, mlir::linalg::LinalgOp Root,
                  int64_t Cores);

} // namespace yo

#endif // YO_TRANSFORMS_ITEMTILE_H
