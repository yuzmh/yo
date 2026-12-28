//===- Tiling.h - What both ways to cut loops share -------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_TRANSFORMS_TILING_H
#define YO_TRANSFORMS_TILING_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"

namespace yo {

/// Return the number of the only dimension in \p Expr, or -1.
int get_dim_of(mlir::AffineExpr expr);

/// Return the dimension that is contiguous in an operand with \p Map, or -1.
int get_last_dim(mlir::AffineMap map);

/// Return whether only the last position of \p Map depends on \p Dim, and is
/// it.
bool is_dense_along(mlir::AffineMap map, int dim);

/// Return whether \p Map depends on \p Dim, which may be -1.
bool has_dim(mlir::AffineMap map, int dim);

/// Return the bits of an element of \p V.
unsigned get_bit_width(mlir::Value v);

/// Return whether MLIR can make vectors of the body of \p Op.
bool has_plain_body(mlir::linalg::LinalgOp op);

/// Return whether \p Op also has whole bytes only, so that its vectors are
/// good.
bool is_plain(mlir::linalg::LinalgOp op);

/// On the operation of linalg that takes the time of a step.
constexpr llvm::StringLiteral is_core = "yo.core";

/// Note that the step \p Func has so many \p Units of work.
void set_units(mlir::func::FuncOp func, int64_t units);

/// Return whether units may begin at multiples of so many \p Elements of the
/// result of \p Root: two of them must not write bits of the same byte.
bool is_whole_bytes(mlir::linalg::LinalgOp root, int64_t elements);

/// Cut the loops of \p Op as \p Options tell, together with all that it reads
/// from. Return the new loops.
mlir::FailureOr<llvm::SmallVector<mlir::LoopLikeOpInterface>>
tile_together(mlir::IRRewriter &b, mlir::linalg::LinalgOp op,
             const mlir::scf::SCFTilingOptions &options);

/// Simplify \p Func after its loops were cut.
llvm::LogicalResult clean_tiles(mlir::func::FuncOp func);

/// Mark the operations of \p Func that are small enough for registers.
void mark_small(mlir::func::FuncOp func);

/// Give the last iteration of \p Loop a copy of its own if it is smaller, so
/// that all others have a known size. Those sizes that stay dynamic keep their
/// upper bound.
mlir::scf::ForOp peel_loop(mlir::IRRewriter &b, mlir::scf::ForOp loop);

/// Return the type of the smallest tensor of a known size that has room for the
/// lengths \p Shape, or null if there is none.
mlir::RankedTensorType find_room(llvm::ArrayRef<mlir::OpFoldResult> shape,
                                mlir::Type element);

} // namespace yo

#endif // YO_TRANSFORMS_TILING_H
