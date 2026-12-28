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
struct item_tile {
  /// The dimension that is contiguous in the result.
  int wide = -1;
  int64_t width = 1;

  /// A dimension that shares what is read, or that is contiguous in an operand.
  int tall = -1;
  int64_t height = 1;

  /// The most items of a group that lie next to each other in a row.
  int64_t row = 1;
};

/// Return the only operation of \p Func that reduces, or null.
mlir::linalg::LinalgOp find_core(mlir::func::FuncOp func);

/// Choose the tile of an item for a GPU with \p Cores cores. An element that is
/// read serves several results, and neighbors in memory are read at once.
item_tile find_tile(mlir::func::FuncOp func, mlir::linalg::LinalgOp root,
                  int64_t cores);

} // namespace yo

#endif // YO_TRANSFORMS_ITEMTILE_H
