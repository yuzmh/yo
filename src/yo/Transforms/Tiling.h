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
int getDimOf(mlir::AffineExpr Expr);

/// Return the dimension that is contiguous in an operand with \p Map, or -1.
int getLastDim(mlir::AffineMap Map);

/// Return whether only the last position of \p Map depends on \p Dim, and is
/// it.
bool isDenseAlong(mlir::AffineMap Map, int Dim);

/// Return whether \p Map depends on \p Dim, which may be -1.
bool hasDim(mlir::AffineMap Map, int Dim);

/// Return the bits of an element of \p V.
unsigned getBitWidth(mlir::Value V);

/// Return whether MLIR can make vectors of the body of \p Op.
bool hasPlainBody(mlir::linalg::LinalgOp Op);

/// Return whether \p Op also has whole bytes only, so that its vectors are
/// good.
bool isPlain(mlir::linalg::LinalgOp Op);

/// On the operation of linalg that takes the time of a step.
constexpr llvm::StringLiteral IsCore = "yo.core";

/// Note that the step \p Func has so many \p Units of work.
void setUnits(mlir::func::FuncOp Func, int64_t Units);

/// Return whether units may begin at multiples of so many \p Elements of the
/// result of \p Root: two of them must not write bits of the same byte.
bool isWholeBytes(mlir::linalg::LinalgOp Root, int64_t Elements);

/// Cut the loops of \p Op as \p Options tell, together with all that it reads
/// from. Return the new loops.
mlir::FailureOr<llvm::SmallVector<mlir::LoopLikeOpInterface>>
tileTogether(mlir::IRRewriter &B, mlir::linalg::LinalgOp Op,
             const mlir::scf::SCFTilingOptions &Options);

/// Simplify \p Func after its loops were cut.
llvm::LogicalResult cleanTiles(mlir::func::FuncOp Func);

/// Mark the operations of \p Func that are small enough for registers.
void markSmall(mlir::func::FuncOp Func);

/// Give the last iteration of \p Loop a copy of its own if it is smaller, so
/// that all others have a known size. Those sizes that stay dynamic keep their
/// upper bound.
mlir::scf::ForOp peelLoop(mlir::IRRewriter &B, mlir::scf::ForOp Loop);

/// Return the type of the smallest tensor of a known size that has room for the
/// lengths \p Shape, or null if there is none.
mlir::RankedTensorType findRoom(llvm::ArrayRef<mlir::OpFoldResult> Shape,
                                mlir::Type Element);

} // namespace yo

#endif // YO_TRANSFORMS_TILING_H
