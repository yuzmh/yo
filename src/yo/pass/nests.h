/* nests.h - Loops that compute scalars.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#ifndef YO_TRANSFORMS_NESTS_H
#define YO_TRANSFORMS_NESTS_H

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
class length_table
{
  public:
    length_table (mlir::func::FuncOp func, mlir::OpBuilder &b)
        : func (func), b (b)
    {
    }

    /* Return the length SIZE as a number or as an argument.  */
    mlir::OpFoldResult
    get (int64_t size)
    {
        if (!yo_isdyn (size))
            return b.getIndexAttr (size);

        mlir::Value &v = values[size];

        if (!v)
        {
            mlir::Block &entry = func.getBody ().front ();

            v = entry.addArgument (b.getIndexType (), func.getLoc ());
            order.push_back (size);
        }

        return v;
    }

    llvm::SmallVector<mlir::OpFoldResult>
    get (llvm::ArrayRef<int64_t> shape)
    {
        return llvm::map_to_vector (shape, [&] (int64_t n) { return get (n); });
    }

    /* Return the lengths that are arguments, in their order.  */
    llvm::ArrayRef<int64_t>
    get_order () const
    {
        return order;
    }

  private:
    mlir::func::FuncOp func;
    mlir::OpBuilder &b;
    llvm::DenseMap<int64_t, mlir::Value> values;
    llvm::SmallVector<int64_t> order;
};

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

/* Repeats the computation of scalars in the body of a loop.  */
class cloner
{
  public:
    /* The values that exist already, with plain types.  */
    llvm::DenseMap<mlir::Value, mlir::Value> done;

    /* IDX returns the index of an axis.  */
    cloner (mlir::OpBuilder &b, const known_values &known,
            length_table &lengths, llvm::function_ref<mlir::Value (AxisOp)> idx)
        : b (b), known (known), lengths (lengths), idx (idx)
    {
    }

    mlir::Value clone (mlir::Value v);

  private:
    mlir::OpBuilder &b;
    const known_values &known;
    length_table &lengths;
    llvm::function_ref<mlir::Value (AxisOp)> idx;

    mlir::Value number (ConstOp op);
    mlir::Value load (mlir::Value source, mlir::ValueRange positions,
                      mlir::Type ty);
};

/* Builds the linalg.generic for one scalar and its loops.  */
class nest_builder
{
  public:
    nest_builder (mlir::OpBuilder &b, mlir::Location loc,
                  const known_values &known, length_table &lengths,
                  llvm::ArrayRef<AxisOp> loops)
        : b (b), loc (loc), known (known), lengths (lengths), loops (loops)
    {
    }

    /* Return the loops of V over OUT, whose dimensions are the first loops.
       With KIND, the other loops combine V into OUT.  */
    mlir::Value build (mlir::Value v, mlir::Value out,
                       std::optional<ReductionKind> kind);

  private:
    mlir::OpBuilder &b;
    mlir::Location loc;
    const known_values &known;
    length_table &lengths;
    llvm::ArrayRef<AxisOp> loops;

    llvm::SmallVector<mlir::Value> loads;
    llvm::SmallVector<mlir::Value> inputs;
    llvm::SmallVector<mlir::AffineMap> maps;
    llvm::SmallPtrSet<mlir::Operation *, 16> seen;

    std::optional<unsigned> get_number_of (AxisOp axis) const;
    std::optional<mlir::AffineExpr> get_expr (mlir::Value v) const;
    void collect (mlir::Value v);
    bool add_load (mlir::Value v, mlir::Value source,
                   llvm::ArrayRef<int64_t> shape, mlir::ValueRange positions);

    void add_shape (unsigned rank);
    mlir::Value body (mlir::OpBuilder &b, mlir::ValueRange args, mlir::Value v,
                      std::optional<ReductionKind> kind) const;
};

}

#endif /* YO_TRANSFORMS_NESTS_H */
