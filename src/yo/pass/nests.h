/* nests.h - Loops that compute scalars.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#ifndef YO_PASS_NESTS_H
#define YO_PASS_NESTS_H

#include "ir/ir.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AffineMap.h"

namespace yo
{

/* What became of the values of a kernel.  Scalars from yo.reduce are here
   with the tensor of their results over the axes that are left.  */
using known_values = llvm::DenseMap<mlir::Value, mlir::Value>;

/* The lengths that a kernel uses.  Each dynamic one is an argument of it.  */
struct length_table
{
    mlir::func::FuncOp func;
    mlir::OpBuilder &b;
    llvm::SmallVector<int64_t> order = {};

    /* Return the length SIZE as a number or as an argument, and those of
       SHAPE.  */
    mlir::OpFoldResult get (int64_t size);
    llvm::SmallVector<mlir::OpFoldResult> get (llvm::ArrayRef<int64_t> shape);

    /* Return the lengths that are arguments, in their order.  */
    llvm::ArrayRef<int64_t>
    get_order () const
    {
        return order;
    }
};

typedef struct length_table length_table_t;

/* Return the tensor type T with elements as in memory.  */
mlir::RankedTensorType get_stored_tensor (mlir::Type t);

/* Return the lengths of the dimensions over the axes AXES.  */
llvm::SmallVector<int64_t> get_axis_lengths (llvm::ArrayRef<AxisOp> axes);

/* Return the axes that are left of the reduction V, in the order in which
   its user has them, so that nobody has to transpose the results.  */
llvm::SmallVector<mlir::Value> get_layout (mlir::Value v);

/* Return the operations that make the axes VALUES.  */
llvm::SmallVector<AxisOp> to_axes (mlir::ValueRange values);

/* Permit another order for the sum or product that computes V.  */
void relax (mlir::Value v);

/* Repeats the computation of scalars in the body of a loop.  IDX returns
   the index of an axis, and DONE has the values that exist already, with
   plain types.  */
struct cloner
{
    mlir::OpBuilder &b;
    const known_values &known;
    length_table_t &lengths;
    llvm::function_ref<mlir::Value (AxisOp)> idx;
    known_values done = known_values ();

    /* Return V, computed at the place of the builder.  */
    mlir::Value clone (mlir::Value v);
};

typedef struct cloner cloner_t;

/* Builds the linalg.generic for one scalar and its loops.  */
struct nest_builder
{
    mlir::OpBuilder &b;
    mlir::Location loc;
    const known_values &known;
    length_table_t &lengths;
    llvm::ArrayRef<AxisOp> loops;

    /* The elements that are operands, and where they come from.  */
    llvm::SmallVector<mlir::Value> loads = {};
    llvm::SmallVector<mlir::Value> inputs = {};
    llvm::SmallVector<mlir::AffineMap> maps = {};
    llvm::SmallPtrSet<mlir::Operation *, 16> seen = {};

    /* Return the loops of V over OUT, whose dimensions are the first loops.
       With KIND, the other loops combine V into OUT.  */
    mlir::Value build (mlir::Value v, mlir::Value out,
                       std::optional<ReductionKind> kind);
};

typedef struct nest_builder nest_builder_t;

}

#endif /* YO_PASS_NESTS_H */
