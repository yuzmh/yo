/* shapes.h - Lengths of tensors in steps.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#ifndef YO_PASS_SHAPES_H
#define YO_PASS_SHAPES_H

#include "core.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

namespace yo
{

/* What decisions about loops take for a length that is not known.  */
constexpr int64_t likely_size = 1024;

/* Return the length SIZE, or what is likely if it is dynamic.  */
inline int64_t
get_likely_size (int64_t size)
{
    return yo_isdyn (size) || mlir::ShapedType::isDynamic (size) ? likely_size
                                                                 : size;
}

/* Return the constant position N.  */
inline mlir::Value
get_index (mlir::OpBuilder &b, mlir::Location loc, int64_t n)
{
    return mlir::arith::ConstantIndexOp::create (b, loc, n);
}

/* Return the iterations of the loops of OP, or what is likely.  */
llvm::SmallVector<int64_t> get_loop_sizes (mlir::linalg::LinalgOp op);

/* Return all operations op_t in ROOT for which KEEP is true, so that these
   can be replaced.  Inner ones come first.  */
template <typename op_t>
llvm::SmallVector<op_t>
collect (
    mlir::Operation *root,
    llvm::function_ref<bool (op_t)> keep = [] (op_t) { return true; })
{
    llvm::SmallVector<op_t> all;

    root->walk (
        [&] (op_t op)
        {
            if (keep (op))
                all.push_back (op);
        });

    return all;
}

/* Return the part of V with the lengths SIZES at OFFSETS.  */
mlir::Value get_part (mlir::OpBuilder &b, mlir::Location loc, mlir::Value v,
                      llvm::ArrayRef<mlir::OpFoldResult> offsets,
                      llvm::ArrayRef<mlir::OpFoldResult> sizes);

/* Return V with PART at OFFSETS.  */
mlir::Value set_part (mlir::OpBuilder &b, mlir::Location loc, mlir::Value part,
                      mlir::Value v, llvm::ArrayRef<mlir::OpFoldResult> offsets,
                      llvm::ArrayRef<mlir::OpFoldResult> sizes);

/* The dimensions of the loops of an operation.  */
struct loop_dims
{
    llvm::SmallVector<unsigned> parallel, reduced;
};

typedef struct loop_dims loop_dims_t;

/* Return which loops of OP are parallel and which reduce.  */
loop_dims_t get_dims (mlir::linalg::LinalgOp op);

/* Return where OP has its first result.  */
inline mlir::AffineMap
get_output_map (mlir::linalg::LinalgOp op)
{
    return op.getMatchingIndexingMap (op.getDpsInitOperand (0));
}

/* Return how often the body of OP runs, or what is likely.  */
int64_t get_num_iterations (mlir::linalg::LinalgOp op);

/* Return the elements of a tensor of type TY, or what is likely.  */
int64_t get_likely_elements (mlir::ShapedType ty);

/* Return whether all loops of OP have a known length.  */
bool has_known_loops (mlir::linalg::LinalgOp op);

/* Note at the argument ARG of a function that it has the lengths SHAPE,
   which are numbers or other arguments.  Nothing is noted if all are
   known.  */
void set_lengths (mlir::BlockArgument arg,
                  llvm::ArrayRef<mlir::OpFoldResult> shape);

/* Return the lengths of the tensor or memory V, or nothing if one of them
   cannot be found.  */
llvm::SmallVector<mlir::OpFoldResult> find_lengths (mlir::Value v);

/* Return the iterations of the loops of OP.  Those that cannot be found
   are ShapedType::kDynamic.  */
llvm::SmallVector<mlir::OpFoldResult>
find_loop_lengths (mlir::linalg::LinalgOp op);

/* Return the dynamic length that the argument ARG of the kernel is, or 0
   if it is none.  */
int64_t get_length_of (mlir::Value arg);

/* Add an argument to the kernel FUNC for the dynamic length
   LENGTH / DIVISOR * FACTOR + LENGTH * KEEP, and return it.  */
mlir::Value add_derived_length (mlir::func::FuncOp func, int64_t length,
                                int64_t divisor, int64_t factor, int64_t keep);

/* Add a number to the arguments of FUNC, as the last one.  */
mlir::BlockArgument add_number (mlir::func::FuncOp func);

/* Return how many iterations the loops DIMS of those with the lengths SIZES
   have together.  */
int64_t count_iterations (llvm::ArrayRef<int64_t> sizes,
                          llvm::ArrayRef<unsigned> dims);

/* Return whether a tensor of the step FUNC has a dynamic length.  */
bool has_dynamic_lengths (mlir::func::FuncOp func);

/* Replace the operations of FUNC that ask for the length of a tensor.  */
void resolve_lengths (mlir::func::FuncOp func);

/* Return OUT with the elements of FROM, which has its dimensions in the
   order MAP.  CHANGE computes with each element.  */
mlir::Value copy_elements (
    mlir::OpBuilder &b, mlir::Location loc, mlir::Value from,
    mlir::AffineMap map, mlir::Value out,
    llvm::function_ref<mlir::Value (mlir::OpBuilder &, mlir::Value)> change
    = {});

/* Return a new tensor of the lengths SHAPE that has VALUE everywhere.  */
mlir::Value make_filled (mlir::OpBuilder &b, mlir::Location loc,
                         llvm::ArrayRef<mlir::OpFoldResult> shape,
                         mlir::TypedAttr value);

/* A sum, or another reduction: ADD combines each TERM with the result, and
   NEUTRAL changes nothing.  */
struct sum
{
    mlir::Operation *add;
    mlir::Value term;
    mlir::TypedAttr neutral;
};

typedef struct sum sum_t;

/* Return the only sum of OP on tensors, or nothing if it is something else.  */
std::optional<sum_t> match_sum (mlir::linalg::GenericOp op);

}

#endif /* YO_PASS_SHAPES_H */
