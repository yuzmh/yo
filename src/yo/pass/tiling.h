/* tiling.h - What both ways to cut loops share.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#ifndef YO_PASS_TILING_H
#define YO_PASS_TILING_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"

namespace yo
{

/* Return the number of the only dimension in EXPR, or -1.  */
int get_dim_of (mlir::AffineExpr expr);

/* Return the dimension that is contiguous in an operand with MAP, or -1.  */
int get_last_dim (mlir::AffineMap map);

/* Return whether only the last position of MAP depends on DIM, and is it.  */
bool is_dense_along (mlir::AffineMap map, int dim);

/* Return whether MAP depends on DIM, which may be -1.  */
bool has_dim (mlir::AffineMap map, int dim);

/* Return the bits of an element of V.  */
unsigned get_bit_width (mlir::Value v);

/* Return whether MLIR can make vectors of the body of OP.  */
bool has_plain_body (mlir::linalg::LinalgOp op);

/* Return whether OP also has whole bytes only, so that its vectors are
   good.  */
bool is_plain (mlir::linalg::LinalgOp op);

/* The same, but the elements may depend on the indices of the loops.  */
bool can_be_vectors (mlir::linalg::LinalgOp op);

/* Return whether the few results of OP along the loop ROW read the same few
   elements, as in a scan.  Then they are best computed at once.  */
bool shares_reads (mlir::linalg::LinalgOp op, int row);

/* On the operation of linalg that takes the time of a step.  */
constexpr llvm::StringLiteral is_core = "yo.core";

/* Return the operations of linalg in FUNC that have the attribute NAME.  */
llvm::SmallVector<mlir::linalg::LinalgOp> find_marked (mlir::func::FuncOp func,
                                                       llvm::StringRef name);

/* Return whether units may begin at multiples of so many ELEMENTS of the
   result of ROOT: two of them must not write bits of the same byte.  */
bool is_whole_bytes (mlir::linalg::LinalgOp root, int64_t elements);

/* Cut the loops of OP as OPTIONS tell, and TOGETHER with all that it reads from
   or alone.  Return the new loops.  */
mlir::FailureOr<llvm::SmallVector<mlir::LoopLikeOpInterface>>
cut_loops (mlir::IRRewriter &b, mlir::linalg::LinalgOp op,
           const mlir::scf::SCFTilingOptions &options, bool together);

/* Simplify FUNC after its loops were cut.  */
llvm::LogicalResult clean_tiles (mlir::func::FuncOp func);

/* Mark the operations of FUNC that are small enough for registers.  */
void mark_small (mlir::func::FuncOp func);

/* Give the last iteration of LOOP a copy of its own if it is smaller, so
   that all others have a known size.  Those sizes that stay dynamic keep
   their upper bound.  */
mlir::scf::ForOp peel_loop (mlir::IRRewriter &b, mlir::scf::ForOp loop);

/* Return the type of the smallest tensor of a known size that has room for
   the lengths SHAPE, or null if there is none.  */
mlir::RankedTensorType find_room (llvm::ArrayRef<mlir::OpFoldResult> shape,
                                  mlir::Type element);

}

#endif /* YO_PASS_TILING_H */
