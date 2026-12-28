//===- Shapes.h - Lengths of tensors in steps -------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_TRANSFORMS_SHAPES_H
#define YO_TRANSFORMS_SHAPES_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "yo/Support/Size.h"

namespace yo {

/// What decisions about loops take for a length that is not known.
constexpr int64_t LikelySize = 1024;

inline int64_t getLikelySize(int64_t Size) {
  return isDynamicSize(Size) || mlir::ShapedType::isDynamic(Size) ? LikelySize
                                                                  : Size;
}

/// Return the constant position \p N.
inline mlir::Value getIndex(mlir::OpBuilder &B, mlir::Location Loc, int64_t N) {
  return mlir::arith::ConstantIndexOp::create(B, Loc, N);
}

/// Return the iterations of the loops of \p Op, or what is likely.
llvm::SmallVector<int64_t> getLoopSizes(mlir::linalg::LinalgOp Op);

/// The dimensions of the loops of an operation.
struct LoopDims {
  llvm::SmallVector<unsigned> Parallel, Reduced;
};
LoopDims getDims(mlir::linalg::LinalgOp Op);

/// Return where \p Op has its first result.
inline mlir::AffineMap getOutputMap(mlir::linalg::LinalgOp Op) {
  return Op.getMatchingIndexingMap(Op.getDpsInitOperand(0));
}

/// Return how often the body of \p Op runs, or what is likely.
int64_t getNumIterations(mlir::linalg::LinalgOp Op);

/// Return the elements of a tensor of type \p Ty, or what is likely.
int64_t getLikelyElements(mlir::ShapedType Ty);

/// Return whether all loops of \p Op have a known length.
bool hasKnownLoops(mlir::linalg::LinalgOp Op);

/// Note at the argument \p Arg of a function that it has the lengths \p Shape,
/// which are numbers or other arguments. Nothing is noted if all are known.
void setLengths(mlir::BlockArgument Arg,
                llvm::ArrayRef<mlir::OpFoldResult> Shape);

/// Return the lengths of the tensor or memory \p V, or nothing if one of them
/// cannot be found.
llvm::SmallVector<mlir::OpFoldResult> findLengths(mlir::Value V);

/// Return the iterations of the loops of \p Op. Those that cannot be found are
/// ShapedType::kDynamic.
llvm::SmallVector<mlir::OpFoldResult>
findLoopLengths(mlir::linalg::LinalgOp Op);

/// Return the dynamic length that the argument \p Arg of the kernel is, or 0 if
/// it is none.
int64_t getLengthOf(mlir::Value Arg);

/// Add an argument to the kernel \p Func for the length that follows from \p
/// Length as DerivedSize describes.
mlir::Value addDerivedLength(mlir::func::FuncOp Func, int64_t Length,
                             int64_t Divisor, int64_t Factor, int64_t Keep);

/// Return whether a tensor of the step \p Func has a dynamic length.
bool hasDynamicLengths(mlir::func::FuncOp Func);

/// Replace the operations of \p Func that ask for the length of a tensor.
void resolveLengths(mlir::func::FuncOp Func);

/// Return \p Out with the elements of \p From, which has its dimensions in the
/// order \p Map. \p Change computes with each element.
mlir::Value
copyElements(mlir::OpBuilder &B, mlir::Location Loc, mlir::Value From,
             mlir::AffineMap Map, mlir::Value Out,
             llvm::function_ref<mlir::Value(mlir::OpBuilder &, mlir::Value)>
                 Change = {});

} // namespace yo

#endif // YO_TRANSFORMS_SHAPES_H
