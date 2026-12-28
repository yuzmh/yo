//===- Nests.h - Loops that compute scalars -------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_TRANSFORMS_NESTS_H
#define YO_TRANSFORMS_NESTS_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AffineMap.h"
#include "yo/IR/YoDialect.h"
#include "yo/Support/Size.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace yo {

/// What became of the values of a kernel. Scalars from yo.reduce are here with
/// the tensor of their results over the axes that are left.
using KnownValues = llvm::DenseMap<mlir::Value, mlir::Value>;

/// The lengths that a kernel uses. Each dynamic one is an argument of it.
class LengthTable {
public:
  LengthTable(mlir::func::FuncOp Func, mlir::OpBuilder &B) : Func(Func), B(B) {}

  /// Return the length \p Size as a number or as an argument.
  mlir::OpFoldResult get(int64_t Size) {
    if (!isDynamicSize(Size))
      return B.getIndexAttr(Size);
    mlir::Value &V = Values[Size];
    if (!V) {
      mlir::Block &Entry = Func.getBody().front();
      V = Entry.addArgument(B.getIndexType(), Func.getLoc());
      Order.push_back(Size);
    }
    return V;
  }

  llvm::SmallVector<mlir::OpFoldResult> get(llvm::ArrayRef<int64_t> Shape) {
    return llvm::map_to_vector(Shape, [&](int64_t N) { return get(N); });
  }

  /// Return the lengths that are arguments, in their order.
  llvm::ArrayRef<int64_t> getOrder() const { return Order; }

private:
  mlir::func::FuncOp Func;
  mlir::OpBuilder &B;
  llvm::DenseMap<int64_t, mlir::Value> Values;
  llvm::SmallVector<int64_t> Order;
};

/// Return the tensor type \p T with elements as in memory.
mlir::RankedTensorType getStoredTensor(mlir::Type T);

/// Return the lengths of the dimensions over the axes \p Axes.
llvm::SmallVector<int64_t> getAxisLengths(llvm::ArrayRef<AxisOp> Axes);

/// Return the axes that are left of the reduction \p V, in the order in which
/// its user has them, so that nobody has to transpose the results.
llvm::SmallVector<mlir::Value> getLayout(mlir::Value V);

/// Return the operations that make the axes \p Values.
llvm::SmallVector<AxisOp> toAxes(mlir::ValueRange Values);

/// Permit another order for the sum or product that computes \p V.
void relax(mlir::Value V);

/// Repeats the computation of scalars in the body of a loop.
class Cloner {
public:
  /// The values that exist already, with plain types.
  llvm::DenseMap<mlir::Value, mlir::Value> Done;

  /// \p Idx returns the index of an axis.
  Cloner(mlir::OpBuilder &B, const KnownValues &Known, LengthTable &Lengths,
         llvm::function_ref<mlir::Value(AxisOp)> Idx)
      : B(B), Known(Known), Lengths(Lengths), Idx(Idx) {}

  mlir::Value clone(mlir::Value V);

private:
  mlir::OpBuilder &B;
  const KnownValues &Known;
  LengthTable &Lengths;
  llvm::function_ref<mlir::Value(AxisOp)> Idx;

  mlir::Value number(ConstOp Op);
  mlir::Value load(mlir::Value Source, mlir::ValueRange Positions,
                   mlir::Type Ty);
};

/// Builds the linalg.generic for one scalar and its loops.
class NestBuilder {
public:
  NestBuilder(mlir::OpBuilder &B, mlir::Location Loc, const KnownValues &Known,
              LengthTable &Lengths, llvm::ArrayRef<AxisOp> Loops)
      : B(B), Loc(Loc), Known(Known), Lengths(Lengths), Loops(Loops) {}

  /// Return the loops of \p V over \p Out, whose dimensions are the first
  /// loops. With \p Kind, the other loops combine \p V into \p Out.
  mlir::Value build(mlir::Value V, mlir::Value Out,
                    std::optional<ReductionKind> Kind);

private:
  mlir::OpBuilder &B;
  mlir::Location Loc;
  const KnownValues &Known;
  LengthTable &Lengths;
  llvm::ArrayRef<AxisOp> Loops;

  llvm::SmallVector<mlir::Value> Loads;
  llvm::SmallVector<mlir::Value> Inputs;
  llvm::SmallVector<mlir::AffineMap> Maps;
  llvm::SmallPtrSet<mlir::Operation *, 16> Seen;

  std::optional<unsigned> getNumberOf(AxisOp Axis) const;
  std::optional<mlir::AffineExpr> getExpr(mlir::Value V) const;
  void collect(mlir::Value V);
  bool addLoad(mlir::Value V, mlir::Value Source, llvm::ArrayRef<int64_t> Shape,
               mlir::ValueRange Positions);
  void addShape(unsigned Rank);
  mlir::Value body(mlir::OpBuilder &B, mlir::ValueRange Args, mlir::Value V,
                   std::optional<ReductionKind> Kind) const;
};

} // namespace yo

#endif // YO_TRANSFORMS_NESTS_H
