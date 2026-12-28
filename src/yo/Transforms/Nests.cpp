//===- Nests.cpp - Loops that compute scalars -----------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Elements at positions that are sums of axes, like "2 * axis + other + shift",
// become operands of the linalg.generic, so that MLIR knows all about their
// access. Other positions become tensor.extract in the body.
//
//===----------------------------------------------------------------------===//

#include "yo/Transforms/Nests.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "yo/Support/Size.h"
#include "yo/Transforms/Shapes.h"
#include "llvm/ADT/SmallBitVector.h"

using namespace mlir;
using namespace yo;

RankedTensorType yo::getStoredTensor(Type T) {
  auto Shaped = cast<RankedTensorType>(T);

  return RankedTensorType::get(Shaped.getShape(),
                               getStoredType(Shaped.getElementType()));
}

SmallVector<int64_t> yo::getAxisLengths(ArrayRef<AxisOp> Axes) {
  return llvm::map_to_vector(
      Axes, [](AxisOp Axis) { return int64_t(Axis.getSize()); });
}

/// Return the positions of the first tensor that \p V becomes a part of.
static ValueRange getPlace(Value V) {
  for (Operation *User : V.getUsers()) {
    if (auto Store = dyn_cast<StoreOp>(User))
      return Store.getIndices();
    if (auto Bind = dyn_cast<BindOp>(User))
      return Bind.getAxes();
    if (isa<Elementwise>(User)) {
      ValueRange Found = getPlace(User->getResult(0));
      if (!Found.empty())
        return Found;
    }
  }

  return {};
}

SmallVector<Value> yo::getLayout(Value V) {
  AxisList Axes = getAxes(V);
  SmallVector<Value> Out;

  for (Value Idx : getPlace(V)) {
    auto Spot = getAxisOffset(Idx);
    if (Spot && Spot->Axis && llvm::is_contained(Axes, Spot->Axis) &&
        !llvm::is_contained(Out, Spot->Axis.getResult()))
      Out.push_back(Spot->Axis);
  }
  for (AxisOp Axis : Axes) {
    if (!llvm::is_contained(Out, Axis.getResult()))
      Out.push_back(Axis);
  }

  return Out;
}

SmallVector<AxisOp> yo::toAxes(ValueRange Values) {
  return llvm::map_to_vector(Values,
                             [](Value V) { return V.getDefiningOp<AxisOp>(); });
}

Value Cloner::number(ConstOp Op) {
  TypedAttr Val = Op.getValue();

  if (auto Integer = dyn_cast<IntegerAttr>(Val))
    Val = IntegerAttr::get(getSignlessType(Op.getType()), Integer.getValue());
  else if (isSmallFloat(Op.getType()))
    Val = IntegerAttr::get(getSignlessType(Op.getType()),
                           cast<FloatAttr>(Val).getValue().bitcastToAPInt());

  return arith::ConstantOp::create(B, Op.getLoc(), Val);
}

/// Return the element of \p Source at \p Positions, which has type \p Ty.
Value Cloner::load(Value Source, ValueRange Positions, Type Ty) {
  SmallVector<Value> At;
  for (Value V : Positions)
    At.push_back(clone(V));

  Value V = tensor::ExtractOp::create(B, Source.getLoc(), Source, At);

  return convertFromMemory(B, V, Ty);
}

Value Cloner::clone(Value V) {
  if (Value Old = Done.lookup(V))
    return Old;

  Operation *Op = V.getDefiningOp();
  Value Out;

  if (!Op) {
    // The number of an iteration.
    Out = Known.lookup(V);
  } else if (auto Axis = dyn_cast<AxisOp>(Op)) {
    Out = Idx(Axis);
  } else if (auto Size = dyn_cast<SizeOp>(Op)) {
    Out = cast<Value>(Lengths.get(int64_t(Size.getSize())));
  } else if (auto Constant = dyn_cast<ConstOp>(Op)) {
    Out = number(Constant);
  } else if (auto Element = dyn_cast<LoadOp>(Op)) {
    Out = load(Known.lookup(Element.getSource()), Element.getIndices(),
               V.getType());
  } else if (isa<ReduceOp>(Op)) {
    Out = load(Known.lookup(V), getLayout(V), V.getType());
  } else {
    SmallVector<Value> In;
    for (Value Operand : Op->getOperands())
      In.push_back(clone(Operand));
    Out = cast<Elementwise>(Op).emit(B, In);
  }

  return Done[V] = Out;
}

std::optional<unsigned> NestBuilder::getNumberOf(AxisOp Axis) const {
  const auto *It = llvm::find(Loops, Axis);
  if (It == Loops.end())
    return std::nullopt;

  return unsigned(It - Loops.begin());
}

/// Return the position \p V as a sum of loops that starts at 0, without its
/// constant part. There is none if \p V falls while a loop grows, or has
/// another form.
std::optional<AffineExpr> NestBuilder::getExpr(Value V) const {
  if (auto Spot = getAxisOffset(V)) {
    if (!Spot->Axis)
      return B.getAffineConstantExpr(0);
    if (auto Number = getNumberOf(Spot->Axis))
      return B.getAffineDimExpr(*Number);
    return std::nullopt;
  }

  Operation *Op = V.getDefiningOp();
  if (!isa_and_nonnull<AddOp, SubOp, MulOp>(Op))
    return std::nullopt;

  Value Left = Op->getOperand(0), Right = Op->getOperand(1);
  auto X = getExpr(Left), Y = getExpr(Right);
  if (!X || !Y)
    return std::nullopt;
  if (isa<AddOp>(Op))
    return *X + *Y;

  auto Fixed = [](Value V) -> std::optional<int64_t> {
    auto Span = getIndexRange(V);
    return Span && Span->Lo == Span->Hi ? std::optional(Span->Lo)
                                        : std::nullopt;
  };
  if (isa<SubOp>(Op))
    return Fixed(Right) ? X : std::nullopt;

  // The constant part of the other factor is left out, too.
  if (auto Times = Fixed(Right); Times && *Times > 0)
    return *X * *Times;
  if (auto Times = Fixed(Left); Times && *Times > 0)
    return *Y * *Times;

  return std::nullopt;
}

/// Find the elements that \p V is computed from.
void NestBuilder::collect(Value V) {
  Operation *Op = V.getDefiningOp();

  if (!Op || isa<ShapedType>(V.getType()) || !Seen.insert(Op).second)
    return;

  if (isa<ReduceOp>(Op)) {
    SmallVector<Value> Layout = getLayout(V);
    addLoad(V, Known.lookup(V), getAxisLengths(toAxes(Layout)), Layout);
    return;
  }

  if (auto Load = dyn_cast<LoadOp>(Op)) {
    if (addLoad(V, Known.lookup(Load.getSource()),
                getLengths(Load.getSource().getType()), Load.getIndices()))
      return;
  }

  for (Value Operand : Op->getOperands())
    collect(Operand);
}

/// Make the element \p V of \p Source, which has the lengths \p Shape, an
/// operand, if its positions permit it.
bool NestBuilder::addLoad(Value V, Value Source, ArrayRef<int64_t> Shape,
                          ValueRange Positions) {
  auto Ty = cast<RankedTensorType>(Source.getType());
  SmallVector<OpFoldResult> Offsets, Sizes;
  SmallVector<OpFoldResult> Strides(Positions.size(), B.getIndexAttr(1));
  SmallVector<int64_t> Kept;
  SmallVector<AffineExpr> Exprs;

  for (Value Position : Positions) {
    auto Expr = getExpr(Position);
    auto Span = getIndexRange(Position);
    if (!Expr || !Span)
      return false;

    int64_t Size = Span->Hi - Span->Lo + 1;
    Offsets.push_back(B.getIndexAttr(Span->Lo));
    Sizes.push_back(Lengths.get(Size));

    if (!isa<AffineConstantExpr>(*Expr)) {
      Kept.push_back(Size);
      Exprs.push_back(*Expr);
    }
  }

  if (ArrayRef<int64_t>(Kept) != Shape) {
    auto Part = getStoredTensor(getTensorType(Kept, Ty.getElementType()));
    Source = tensor::ExtractSliceOp::create(B, Loc, Part, Source, Offsets,
                                            Sizes, Strides);
  }

  Loads.push_back(V);
  Inputs.push_back(Source);
  Maps.push_back(
      AffineMap::get(unsigned(Loops.size()), 0, Exprs, B.getContext()));

  return true;
}

/// Linalg takes the length of each loop from an operand. Add one without use
/// for the loops that no operand has.
void NestBuilder::addShape(unsigned Rank) {
  llvm::SmallBitVector Have(unsigned(Loops.size()));
  Have.set(0, Rank);

  for (AffineMap Map : Maps) {
    for (AffineExpr Expr : Map.getResults()) {
      if (auto Dim = dyn_cast<AffineDimExpr>(Expr))
        Have.set(Dim.getPosition());
    }
  }

  SmallVector<int64_t> Shape;
  SmallVector<AffineExpr> Exprs;

  for (auto [I, Axis] : llvm::enumerate(Loops)) {
    if (Have[unsigned(I)])
      continue;
    Shape.push_back(int64_t(AxisOp(Axis).getSize()));
    Exprs.push_back(B.getAffineDimExpr(unsigned(I)));
  }

  if (Shape.empty())
    return;

  Inputs.push_back(
      tensor::EmptyOp::create(B, Loc, Lengths.get(Shape), B.getI8Type()));
  Maps.push_back(
      AffineMap::get(unsigned(Loops.size()), 0, Exprs, B.getContext()));
}

void yo::relax(Value V) {
  auto Op = V.getDefiningOp<arith::ArithFastMathInterface>();
  if (!Op)
    return;

  auto Flags = arith::FastMathFlags::contract | arith::FastMathFlags::reassoc;
  // The two zeros are equal for Yo.
  if (isa<arith::MaximumFOp, arith::MinimumFOp>(Op))
    Flags = Flags | arith::FastMathFlags::nsz;
  Op->setAttr(Op.getFastMathAttrName(),
              arith::FastMathFlagsAttr::get(V.getContext(), Flags));
}

Value NestBuilder::body(OpBuilder &B, ValueRange Args, Value V,
                        std::optional<ReductionKind> Kind) const {
  auto Idx = [&](AxisOp Axis) -> Value {
    return linalg::IndexOp::create(B, Loc, *getNumberOf(Axis));
  };
  Cloner Cloner(B, Known, Lengths, Idx);

  for (auto [Load, Arg] : llvm::zip(Loads, Args))
    Cloner.Done[Load] = convertFromMemory(B, Arg, Load.getType());

  Value X = Cloner.clone(V);
  if (!Kind)
    return convertToMemory(B, X, V.getType());

  Value Old = convertFromMemory(B, Args.back(), V.getType());
  X = arith::getReductionOp(getArithKind(*Kind, V.getType()), B, Loc, Old, X);
  relax(X);

  return convertToMemory(B, X, V.getType());
}

Value NestBuilder::build(Value V, Value Out,
                         std::optional<ReductionKind> Kind) {
  unsigned Rank = unsigned(cast<ShapedType>(Out.getType()).getRank());

  collect(V);
  addShape(Rank);

  SmallVector<AffineExpr> First;
  for (unsigned I = 0; I < Rank; I++)
    First.push_back(B.getAffineDimExpr(I));
  Maps.push_back(
      AffineMap::get(unsigned(Loops.size()), 0, First, B.getContext()));

  SmallVector<utils::IteratorType> Iterators(Loops.size(),
                                             utils::IteratorType::reduction);
  std::fill_n(Iterators.begin(), Rank, utils::IteratorType::parallel);

  auto Make = [&](OpBuilder &Inner, Location, ValueRange Args) {
    linalg::YieldOp::create(Inner, Loc, body(Inner, Args, V, Kind));
  };

  return linalg::GenericOp::create(B, Loc, Out.getType(), Inputs, Out, Maps,
                                   Iterators, Make)
      .getResult(0);
}
