//===- Tensor.cpp - Operations on symbolic values -------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yopi/Tensor.h"
#include "yopi/Function.h"
#include "yopi/Impl.h"
#include "yopi/Support/Error.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace yopi;
using namespace yopi::detail;

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

Value TensorImpl::getWhole() const {
  return Place >= 0 && !IsElement ? Fn->Places[size_t(Place)].Now : Val;
}

Value TensorImpl::getValue() const {
  Value V = getWhole();

  // A tensor with a single element is used like a scalar.
  auto Ty = dyn_cast<ShapedType>(V.getType());
  if (Ty && Ty.getRank() == 0)
    return LoadOp::create(Fn->Builder, V.getLoc(), V, ValueRange{});
  return V;
}

ArrayRef<int64_t> TensorImpl::getShape() const {
  auto Ty = dyn_cast<ShapedType>(getWhole().getType());
  return Ty ? Ty.getShape() : ArrayRef<int64_t>();
}

ElementType Tensor::getType() const { return Impl ? Impl->Ty : ElementType(); }

int Tensor::getRank() const {
  return Impl ? int(Impl->getShape().size()) : -1;
}

int64_t Tensor::getDim(int I) const {
  if (I < 0 || I >= getRank())
    return -1;
  return Impl->getShape()[size_t(I)];
}

FunctionImpl *yopi::getCommonFunction(ListRef<Tensor> In) {
  for (Tensor T : In) {
    if (!T)
      return nullptr;
  }

  FunctionImpl *F = In[0].getImpl()->Fn;
  if (!F->isOpen())
    return nullptr;

  Region *Here = F->Builder.getInsertionBlock()->getParent();
  for (Tensor T : In) {
    if (T.getImpl()->Fn != F) {
      F->setFault("a value belongs to another function");
      return nullptr;
    }
    if (!T.getImpl()->getWhole().getParentRegion()->isAncestor(Here)) {
      F->setFault("a value of a loop is used after the end of the loop");
      return nullptr;
    }
  }
  return F;
}

/// Append the values of \p Positions in \p F to \p Out.
static bool addPositions(FunctionImpl *F, ListRef<Tensor> Positions,
                         SmallVectorImpl<Value> &Out) {
  if (!Positions.empty() && getCommonFunction(Positions) != F)
    return false;

  for (Tensor T : Positions) {
    if (!T.getType().isPosition()) {
      F->setFault("a position needs the type of an index; cast it");
      return false;
    }
    Out.push_back(T.getImpl()->getValue());
  }
  return true;
}

Tensor Tensor::at(ListRef<Tensor> Positions) const {
  FunctionImpl *F = getCommonFunction({*this});
  SmallVector<Value> At;
  if (!F || !addPositions(F, Positions, At))
    return {};
  if (size_t(getRank()) != Positions.size() || Positions.empty())
    return F->setFault("the tensor needs %d positions, not %zu", getRank(),
                       Positions.size());

  Value V = LoadOp::create(F->Builder, F->getLoc(), Impl->getValue(), At);
  Tensor Out = F->createChecked(Impl->Ty, V);
  if (Out && Impl->Place >= 0) {
    Out.Impl->Place = Impl->Place;
    Out.Impl->IsElement = true;
    Out.Impl->Positions = std::move(At);
  }
  return Out;
}

/// Return the number that \p Attr has for the type of \p Like.
static Tensor createNumber(Tensor Like,
                           llvm::function_ref<TypedAttr(Type)> GetAttr) {
  FunctionImpl *F = getCommonFunction({Like});
  if (!F)
    return {};

  // At the start, a constant can be used everywhere.
  OpBuilder B = OpBuilder::atBlockBegin(F->Body);
  Type Ty = convertType(&F->Ctx.MLIRCtx, Like.getType());
  return F->createTensor(Like.getType(),
                         ConstOp::create(B, F->getLoc(), GetAttr(Ty)));
}

Tensor Tensor::getInt(int64_t V) const {
  return createNumber(*this, [&](Type Ty) -> TypedAttr {
    if (isa<FloatType>(Ty))
      return FloatAttr::get(Ty, double(V));
    if (isa<IndexType>(Ty))
      return IntegerAttr::get(Ty, V);
    return IntegerAttr::get(Ty, APInt(64, uint64_t(V), /*isSigned=*/true)
                                    .sextOrTrunc(Ty.getIntOrFloatBitWidth()));
  });
}

Tensor Tensor::getFloat(double V) const {
  if (Impl && !Impl->Ty.isFloat())
    return Impl->Fn->setFault("a number with a fraction needs a type of floats");
  return createNumber(*this,
                      [&](Type Ty) { return FloatAttr::get(Ty, V); });
}

//===----------------------------------------------------------------------===//
// Operations on elements
//===----------------------------------------------------------------------===//

/// Return whether the values \p In can be the operands of one operation.
static bool areCompatible(FunctionImpl &F, ArrayRef<Value> In) {
  RankedTensorType Shaped;
  for (Value V : In) {
    auto Ty = dyn_cast<RankedTensorType>(V.getType());
    if (Ty && Shaped && Ty.getShape() != Shaped.getShape()) {
      F.setFault("two tensors have different shapes");
      return false;
    }
    if (Ty)
      Shaped = Ty;
  }

  for (Value V : In) {
    if (Shaped && !isa<ShapedType>(V.getType()) && !getAxes(V).empty()) {
      F.setFault("a scalar that depends on axes is used with a tensor; use an "
                 "element of the tensor");
      return false;
    }
  }
  return true;
}

/// Return the tensor with the shape of \p Like that contains the scalar \p V
/// everywhere.
static Value spread(FunctionImpl &F, Value V, RankedTensorType Like) {
  OpBuilder B = OpBuilder::atBlockBegin(F.Body);
  SmallVector<Value> Axes;
  for (int64_t N : Like.getShape())
    Axes.push_back(
        AxisOp::create(B, V.getLoc(), F.Ctx.NumAxes++, uint64_t(N)));
  return BindOp::create(F.Builder, V.getLoc(), Like.clone(V.getType()), V,
                        Axes);
}

/// Add the operation \p Name of the dialect with the operands \p In. Return its
/// result with the element type \p Ty.
static Tensor createOp(FunctionImpl &F, StringRef Name, ElementType Ty,
                       ValueRange In) {
  Type ResultTy = convertType(&F.Ctx.MLIRCtx, Ty);
  for (Value V : In) {
    if (auto Shaped = dyn_cast<ShapedType>(V.getType()))
      ResultTy = Shaped.clone(convertType(&F.Ctx.MLIRCtx, Ty));
  }

  OperationState State(F.getLoc(), Name, In, ResultTy);
  return F.createChecked(Ty, F.Builder.create(State)->getResult(0));
}

/// The same with three operands. A tensor among them gives all its shape.
static Tensor createTernary(FunctionImpl &F, StringRef Name, ElementType Ty,
                            ArrayRef<Tensor> Operands) {
  SmallVector<Value, 3> In;
  RankedTensorType Shaped;
  for (Tensor T : Operands) {
    In.push_back(T.getImpl()->getValue());
    if (auto Whole = dyn_cast<RankedTensorType>(In.back().getType()))
      Shaped = Whole;
  }
  if (!areCompatible(F, In))
    return {};

  for (Value &V : In) {
    if (Shaped && !isa<ShapedType>(V.getType()))
      V = spread(F, V, Shaped);
  }
  return createOp(F, Name, Ty, In);
}

Tensor yopi::unary(UnaryOp Op, Tensor A) {
  // In the order of UnaryOp.
  static const char *const Names[] = {"yopi.neg", "yopi.not", "yopi.abs", "yopi.popcount", "yopi.sqrt", "yopi.exp", "yopi.log", "yopi.sin", "yopi.cos", "yopi.tanh", "yopi.floor", "yopi.ceil", "yopi.round", "yopi.trunc", "yopi.rsqrt", "yopi.cbrt", "yopi.exp2", "yopi.expm1", "yopi.log2", "yopi.log10", "yopi.log1p", "yopi.tan", "yopi.asin", "yopi.acos", "yopi.atan", "yopi.sinh", "yopi.cosh", "yopi.asinh", "yopi.acosh", "yopi.atanh", "yopi.erf", "yopi.erfc", "yopi.clz", "yopi.ctz", "yopi.isnan", "yopi.isinf", "yopi.isfinite"};

  FunctionImpl *F = getCommonFunction({A});
  if (!F)
    return {};
  if (size_t(Op) >= std::size(Names))
    return F->setFault("there is no unary operation %d", int(Op));

  return createOp(*F, Names[size_t(Op)], Op >= UnaryOp::IsNaN ? Bool : A.getType(),
                  A.getImpl()->getValue());
}

Tensor yopi::binary(BinaryOp Op, Tensor A, Tensor B) {
  // In the order of BinaryOp.
  static const char *const Names[] = {"yopi.add", "yopi.mul", "yopi.min", "yopi.max", "yopi.and", "yopi.or", "yopi.xor", "yopi.sub", "yopi.div", "yopi.rem", "yopi.shl", "yopi.shr", "yopi.mulhi", "yopi.pow", "yopi.atan2", "yopi.copysign", "yopi.eq", "yopi.ne", "yopi.lt", "yopi.le"};

  FunctionImpl *F = getCommonFunction({A, B});
  if (!F)
    return {};
  if (size_t(Op) >= std::size(Names))
    return F->setFault("there is no binary operation %d", int(Op));
  if (A.getType() != B.getType())
    return F->setFault("two operands have different types; cast one of them");

  Value In[] = {A.getImpl()->getValue(), B.getImpl()->getValue()};
  if (!areCompatible(*F, In))
    return {};
  return createOp(*F, Names[size_t(Op)], Op >= BinaryOp::Eq ? Bool : A.getType(),
                  In);
}

Tensor yopi::select(Tensor Condition, Tensor A, Tensor B) {
  FunctionImpl *F = getCommonFunction({Condition, A, B});
  if (!F)
    return {};
  if (Condition.getType() != Bool || A.getType() != B.getType())
    return F->setFault("a selection needs a Bool and two equal types");
  return createTernary(*F, "yopi.select", A.getType(), {Condition, A, B});
}

Tensor yopi::fma(Tensor A, Tensor B, Tensor C) {
  FunctionImpl *F = getCommonFunction({A, B, C});
  if (!F)
    return {};
  if (!A.getType().isFloat() || A.getType() != B.getType() ||
      A.getType() != C.getType())
    return F->setFault("a fused product needs three floats of one type");
  return createTernary(*F, "yopi.fma", A.getType(), {A, B, C});
}

Tensor yopi::cast(Tensor A, ElementType Ty) {
  FunctionImpl *F = getCommonFunction({A});
  if (!F)
    return {};
  if (!getStorageBits(Ty))
    return F->setFault("0x%x is not a type of elements", Ty.getRaw());
  return createOp(*F, "yopi.cast", Ty, A.getImpl()->getValue());
}

Tensor yopi::bitCast(Tensor A, ElementType Ty) {
  FunctionImpl *F = getCommonFunction({A});
  if (!F)
    return {};
  if (!getStorageBits(Ty) || Ty.getWidth() != A.getType().getWidth())
    return F->setFault("a cast of bits needs a type of the same width");
  if (Ty.isPosition() || A.getType().isPosition())
    return F->setFault("the bits of a position cannot be used; cast it");
  return createOp(*F, "yopi.bits", Ty, A.getImpl()->getValue());
}

//===----------------------------------------------------------------------===//
// Axes
//===----------------------------------------------------------------------===//

Tensor yopi::bind(Tensor V, ListRef<Tensor> Axes) {
  FunctionImpl *F = getCommonFunction({V});
  SmallVector<Value> At;
  if (!F || !addPositions(F, Axes, At))
    return {};
  if (V.getRank() != 0)
    return F->setFault("only a scalar can be bound to axes");

  SmallVector<int64_t> Shape;
  for (Value X : At) {
    auto Axis = X.getDefiningOp<AxisOp>();
    if (!Axis)
      return F->setFault("a value can only be bound to axes");
    Shape.push_back(int64_t(Axis.getSize()));
  }

  Value Scalar = V.getImpl()->getValue();
  for (AxisOp Axis : getAxes(Scalar)) {
    if (!llvm::is_contained(At, Axis.getResult()))
      return F->setFault("the value depends on an axis that is not bound");
  }

  auto Ty = RankedTensorType::get(Shape, Scalar.getType());
  return F->createChecked(
      V.getType(), BindOp::create(F->Builder, Scalar.getLoc(), Ty, Scalar, At));
}

/// Return \p Op as an operation that reductions can use on numbers of \p Ty.
static std::optional<ReductionKind> getReductionKind(BinaryOp Op,
                                                     ElementType Ty) {
  static_assert(int(BinaryOp::Add) == int(ReductionKind::Add) &&
                int(BinaryOp::Mul) == int(ReductionKind::Mul) &&
                int(BinaryOp::Min) == int(ReductionKind::Min) &&
                int(BinaryOp::Max) == int(ReductionKind::Max) &&
                int(BinaryOp::And) == int(ReductionKind::And) &&
                int(BinaryOp::Or) == int(ReductionKind::Or) &&
                int(BinaryOp::Xor) == int(ReductionKind::Xor));

  if (unsigned(Op) > unsigned(BinaryOp::Xor) || Ty.isPosition() ||
      (Ty.isFloat() && Op >= BinaryOp::And))
    return std::nullopt;
  return ReductionKind(Op);
}

Tensor yopi::reduce(BinaryOp Op, Tensor V, ListRef<Tensor> Axes) {
  FunctionImpl *F = getCommonFunction({V});
  SmallVector<Value> At;
  if (!F || !addPositions(F, Axes, At))
    return {};
  if (V.getRank() != 0)
    return F->setFault("a reduction needs a scalar; use an element of the "
                       "tensor");

  auto Kind = getReductionKind(Op, V.getType());
  if (!Kind)
    return F->setFault("a reduction does not exist for its type");
  return F->createChecked(V.getType(),
                          ReduceOp::create(F->Builder, F->getLoc(), *Kind,
                                           V.getImpl()->getValue(), At));
}

//===----------------------------------------------------------------------===//
// Stores
//===----------------------------------------------------------------------===//

/// Return whether all axes of \p V are in the positions \p At.
static bool isCovered(Value V, ArrayRef<Value> At) {
  llvm::SmallPtrSet<Operation *, 8> Have;
  for (Value I : At) {
    for (AxisOp Axis : getAxes(I))
      Have.insert(Axis);
  }
  return llvm::all_of(getAxes(V),
                      [&](AxisOp Axis) { return Have.contains(Axis); });
}

/// Return the function of \p Place and \p V if they fit.
static FunctionImpl *getForStore(Tensor Place, Tensor V) {
  // The mistake that made one of them null also belongs to the other.
  if (!Place != !V) {
    std::string Text = getLastError();
    (Place ? Place : V)
        .getImpl()
        ->Fn->setFault("%s", Text.empty() ? "a store needs a place and a value"
                                          : Text.c_str());
  }

  if (!Place || !V)
    return nullptr;
  FunctionImpl *F = getCommonFunction({Place, V});
  if (!F)
    return nullptr;
  if (!F->IsKernel || Place.getImpl()->Place < 0) {
    F->setFault("only the memory of a kernel can be changed");
    return nullptr;
  }
  if (Place.getType() != V.getType()) {
    F->setFault("a value has another type than its memory; cast it");
    return nullptr;
  }
  return F;
}

/// Store the tensor or scalar \p V into the whole of \p Place.
static void storeWhole(FunctionImpl &F, MemoryPlace &Place, Value V) {
  auto Want = cast<RankedTensorType>(Place.Now.getType());
  auto Have = dyn_cast<RankedTensorType>(V.getType());

  if (Have && Have.getShape() != Want.getShape())
    F.setFault("the value and its memory have different shapes");
  else if (!Have && !getAxes(V).empty())
    F.setFault("the value depends on an axis that the place does not have");
  else
    Place.Now = Have ? V : spread(F, V, Want);
}

void yopi::store(Tensor Place, Tensor V) {
  FunctionImpl *F = getForStore(Place, V);
  if (!F)
    return;

  TensorImpl &To = *Place.getImpl();
  MemoryPlace &Memory = F->Places[size_t(To.Place)];
  Value Val = V.getImpl()->getValue();
  if (!To.IsElement)
    return storeWhole(*F, Memory, Val);

  if (isa<ShapedType>(Val.getType())) {
    F->setFault("a tensor does not fit into one element");
    return;
  }
  if (!isCovered(Val, To.Positions)) {
    F->setFault("the value depends on an axis that the place does not have; "
                "use a reduction or an update");
    return;
  }

  OpBuilder &B = F->Builder;
  Value Next = isDistinct(To.Positions)
                   ? Value(StoreOp::create(B, F->getLoc(), Val, Memory.Now,
                                           To.Positions))
                   : Value(UpdateOp::create(B, F->getLoc(), nullptr, Val,
                                            Memory.Now, To.Positions));
  if (F->createChecked(To.Ty, Next))
    Memory.Now = Next;
}

void yopi::update(BinaryOp Op, Tensor Place, Tensor V) {
  FunctionImpl *F = getForStore(Place, V);
  if (!F)
    return;

  auto Kind = getReductionKind(Op, Place.getType());
  if (!Kind) {
    F->setFault("an update does not exist for its type");
    return;
  }

  TensorImpl &To = *Place.getImpl();
  Value Val = V.getImpl()->getValue();
  if (isa<ShapedType>(Val.getType())) {
    F->setFault("an update needs a scalar; use an element of the tensor");
    return;
  }

  OpBuilder &B = F->Builder;
  MemoryPlace &Memory = F->Places[size_t(To.Place)];
  Value Next;

  // Without collisions, this is a load and a store.
  if (isDistinct(To.Positions) && isCovered(Val, To.Positions)) {
    Value Old = LoadOp::create(B, F->getLoc(), Memory.Now, To.Positions);
    Tensor Sum = binary(Op, F->createTensor(To.Ty, Old), V);
    Next = StoreOp::create(B, F->getLoc(), Sum.getImpl()->Val, Memory.Now,
                           To.Positions);
  } else {
    Next = UpdateOp::create(B, F->getLoc(),
                            ReductionKindAttr::get(B.getContext(), *Kind), Val,
                            Memory.Now, To.Positions);
  }
  if (F->createChecked(To.Ty, Next))
    Memory.Now = Next;
}
