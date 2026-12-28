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
constexpr int64_t likely_size = 1024;

inline int64_t get_likely_size(int64_t size) {
  return isDynamicSize(size) || mlir::ShapedType::isDynamic(size) ? likely_size
                                                                  : size;
}

/// Return the constant position \p N.
inline mlir::Value get_index(mlir::OpBuilder &b, mlir::Location loc, int64_t n) {
  return mlir::arith::ConstantIndexOp::create(b, loc, n);
}

/// Return the iterations of the loops of \p Op, or what is likely.
llvm::SmallVector<int64_t> get_loop_sizes(mlir::linalg::LinalgOp op);

/// Return all operations OpT in \p Root for which \p Keep is true, so that
/// these can be replaced. Inner ones come first.
template <typename op_t>
llvm::SmallVector<op_t> collect(
    mlir::Operation *root,
    llvm::function_ref<bool(op_t)> keep = [](op_t) { return true; }) {
  llvm::SmallVector<op_t> all;
  root->walk([&](op_t op) {
    if (keep(op))
      all.push_back(op);
  });
  return all;
}

/// Return the part of \p V with the lengths \p Sizes at \p Offsets.
mlir::Value get_part(mlir::OpBuilder &b, mlir::Location loc, mlir::Value v,
                    llvm::ArrayRef<mlir::OpFoldResult> offsets,
                    llvm::ArrayRef<mlir::OpFoldResult> sizes);

/// Return \p V with \p Part at \p Offsets.
mlir::Value set_part(mlir::OpBuilder &b, mlir::Location loc, mlir::Value part,
                    mlir::Value v, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                    llvm::ArrayRef<mlir::OpFoldResult> sizes);

/// The dimensions of the loops of an operation.
struct loop_dims {
  llvm::SmallVector<unsigned> parallel, reduced;
};
loop_dims get_dims(mlir::linalg::LinalgOp op);

/// Return where \p Op has its first result.
inline mlir::AffineMap get_output_map(mlir::linalg::LinalgOp op) {
  return op.getMatchingIndexingMap(op.getDpsInitOperand(0));
}

/// Return how often the body of \p Op runs, or what is likely.
int64_t get_num_iterations(mlir::linalg::LinalgOp op);

/// Return the elements of a tensor of type \p Ty, or what is likely.
int64_t get_likely_elements(mlir::ShapedType ty);

/// Return whether all loops of \p Op have a known length.
bool has_known_loops(mlir::linalg::LinalgOp op);

/// Note at the argument \p Arg of a function that it has the lengths \p Shape,
/// which are numbers or other arguments. Nothing is noted if all are known.
void set_lengths(mlir::BlockArgument arg,
                llvm::ArrayRef<mlir::OpFoldResult> shape);

/// Return the lengths of the tensor or memory \p V, or nothing if one of them
/// cannot be found.
llvm::SmallVector<mlir::OpFoldResult> find_lengths(mlir::Value v);

/// Return the iterations of the loops of \p Op. Those that cannot be found are
/// ShapedType::kDynamic.
llvm::SmallVector<mlir::OpFoldResult>
find_loop_lengths(mlir::linalg::LinalgOp op);

/// Return the dynamic length that the argument \p Arg of the kernel is, or 0 if
/// it is none.
int64_t get_length_of(mlir::Value arg);

/// Add an argument to the kernel \p Func for the length that follows from \p
/// Length as DerivedSize describes.
mlir::Value add_derived_length(mlir::func::FuncOp func, int64_t length,
                             int64_t divisor, int64_t factor, int64_t keep);

/// Return whether a tensor of the step \p Func has a dynamic length.
bool has_dynamic_lengths(mlir::func::FuncOp func);

/// Replace the operations of \p Func that ask for the length of a tensor.
void resolve_lengths(mlir::func::FuncOp func);

/// Return \p Out with the elements of \p From, which has its dimensions in the
/// order \p Map. \p Change computes with each element.
mlir::Value
copy_elements(mlir::OpBuilder &b, mlir::Location loc, mlir::Value from,
             mlir::AffineMap map, mlir::Value out,
             llvm::function_ref<mlir::Value(mlir::OpBuilder &, mlir::Value)>
                 change = {});

} // namespace yo

#endif // YO_TRANSFORMS_SHAPES_H
