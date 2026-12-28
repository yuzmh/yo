//===- Tensor.cpp - Operations on symbolic values -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Tensor.h"
#include "yo/Function.h"
#include "yo/Impl.h"
#include "yo/Support/Size.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace yo;
using namespace yo::detail;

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
  Type Ty = getWhole().getType();
  return isa<ShapedType>(Ty) ? get_lengths(Ty) : ArrayRef<int64_t>();
}

ElementType Tensor::getType() const { return Impl ? Impl->Ty : ElementType(); }

int Tensor::getRank() const { return Impl ? int(Impl->getShape().size()) : -1; }

int64_t Tensor::getDim(int I) const {
  if (I < 0 || I >= getRank())
    return -1;
  return Impl->getShape()[size_t(I)];
}

ListRef<int64_t> Tensor::getShape() const {
  if (!Impl)
    return {};
  ArrayRef<int64_t> Shape = Impl->getShape();
  return {Shape.data(), Shape.size()};
}

int64_t Tensor::getNumElements() const {
  return Impl ? yo::getNumElements(Impl->getShape()) : 0;
}

FunctionImpl *yo::getCommonFunction(ListRef<Tensor> In) {
  for (Tensor T : In) {
    if (!T)
      return nullptr;
  }

  FunctionImpl *F = In[0].getImpl()->Fn;
  if (!F->isOpen())
    return nullptr;

  Region *Here = F->Builder.getInsertionBlock()->getParent();
  for (Tensor T : In) {
    if (T.getImpl()->Fn != F)
      return F->setFault("a value belongs to another function");
    if (!T.getImpl()->getWhole().getParentRegion()->isAncestor(Here))
      return F->setFault(
          "a value of a loop or a condition is used after its end");
  }
  return F;
}

/// Append the values of \p Positions in \p F to \p Out.
static bool addPositions(FunctionImpl *F, ListRef<Tensor> Positions,
                         SmallVectorImpl<Value> &Out) {
  if (!Positions.empty() && getCommonFunction(Positions) != F)
    return false;

  for (Tensor T : Positions) {
    if (!T.getType().isPosition())
      return F->setFault("a position needs the type of an index; cast it");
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

  for (auto [V, Size] : llvm::zip(At, Impl->getShape())) {
    auto Range = get_index_range(V);
    if (Range && (isDynamicSize(Range->hi) || isDynamicSize(Size)) &&
        !llvm::is_contained(F->Limits, std::pair(Range->hi, Size)))
      F->Limits.push_back({Range->hi, Size});
  }

  Value V = LoadOp::create(F->Builder, F->getLoc(), Impl->getValue(), At);
  Tensor Out = F->createChecked(Impl->Ty, V);
  if (Out && Impl->Place >= 0) {
    Out.Impl->Place = Impl->Place;
    Out.Impl->IsElement = true;
    Out.Impl->Positions = std::move(At);
  }
  return Out;
}

/// Return the integer \p V with type \p Ty in \p F.
static Tensor createInt(FunctionImpl &F, ElementType Ty, int64_t V) {
  Type T = convertType(&F.Ctx.MLIRCtx, Ty);
  if (!T)
    return F.setFault("0x%x is not a type of elements", Ty.getRaw());

  TypedAttr Attr;
  if (isa<FloatType>(T))
    Attr = FloatAttr::get(T, double(V));
  else if (isa<IndexType>(T))
    Attr = IntegerAttr::get(T, V);
  else
    Attr = IntegerAttr::get(T, APInt(64, uint64_t(V), /*is_signed=*/true)
                                   .sextOrTrunc(T.getIntOrFloatBitWidth()));
  OpBuilder B = F.getStart();
  return F.createTensor(Ty, ConstOp::create(B, F.getLoc(), Attr));
}

/// Return the float \p V with type \p Ty in \p F.
static Tensor createFloat(FunctionImpl &F, ElementType Ty, double V) {
  auto T = dyn_cast_or_null<FloatType>(convertType(&F.Ctx.MLIRCtx, Ty));
  if (!T)
    return F.setFault("a number with a fraction needs a type of floats");
  OpBuilder B = F.getStart();
  return F.createTensor(Ty,
                        ConstOp::create(B, F.getLoc(), FloatAttr::get(T, V)));
}

Tensor Tensor::getInt(int64_t V) const {
  FunctionImpl *F = getCommonFunction({*this});
  return F ? createInt(*F, Impl->Ty, V) : Tensor();
}

Tensor Tensor::getFloat(double V) const {
  FunctionImpl *F = getCommonFunction({*this});
  return F ? createFloat(*F, Impl->Ty, V) : Tensor();
}

Tensor Function::getInt(ElementType Ty, int64_t V) {
  return Impl && Impl->isOpen() ? createInt(*Impl, Ty, V) : Tensor();
}

Tensor Function::getFloat(ElementType Ty, double V) {
  return Impl && Impl->isOpen() ? createFloat(*Impl, Ty, V) : Tensor();
}

//===----------------------------------------------------------------------===//
// Operations on elements
//===----------------------------------------------------------------------===//

/// Return whether the values \p In can be the operands of one operation.
static bool areCompatible(FunctionImpl &F, ArrayRef<Value> In) {
  RankedTensorType Shaped;
  for (Value V : In) {
    auto Ty = dyn_cast<RankedTensorType>(V.getType());
    if (Ty && Shaped && get_lengths(Ty) != get_lengths(Shaped))
      return F.setFault("two tensors have different shapes");
    if (Ty)
      Shaped = Ty;
  }

  for (Value V : In) {
    if (Shaped && !isa<ShapedType>(V.getType()) && !get_axes(V).empty())
      return F.setFault(
          "a scalar that depends on axes is used with a tensor; use an "
          "element of the tensor");
  }
  return true;
}

/// Return the tensor with the shape of \p Like that contains the scalar \p V
/// everywhere.
static Value spread(FunctionImpl &F, Value V, RankedTensorType Like) {
  OpBuilder B = F.getStart();
  SmallVector<Value> Axes;
  for (int64_t N : get_lengths(Like))
    Axes.push_back(AxisOp::create(B, V.getLoc(), F.Ctx.NumAxes++, uint64_t(N)));
  return BindOp::create(F.Builder, V.getLoc(), Like.clone(V.getType()), V,
                        Axes);
}

/// Add the operation \p Name of the dialect with the operands \p In. Return its
/// result with the element type \p Ty.
static Tensor createOp(FunctionImpl &F, StringRef Name, ElementType Ty,
                       ValueRange In) {
  Type ResultTy = convertType(&F.Ctx.MLIRCtx, Ty);
  for (Value V : In) {
    if (auto Shaped = dyn_cast<ShapedType>(V.getType())) {
      ResultTy = Shaped.clone(ResultTy);
      break;
    }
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

Tensor yo::unary(UnaryOp Op, Tensor A) {
  // In the order of UnaryOp.
  static const char *const Names[] = {
      "yo.neg",     "yo.not",   "yo.abs",   "yo.popcnt", "yo.sqrt",  "yo.exp",
      "yo.log",     "yo.sin",   "yo.cos",   "yo.tanh",   "yo.floor", "yo.ceil",
      "yo.round",   "yo.trunc", "yo.rsqrt", "yo.cbrt",   "yo.exp2",  "yo.expm1",
      "yo.log2",    "yo.log10", "yo.log1p", "yo.tan",    "yo.asin",  "yo.acos",
      "yo.atan",    "yo.sinh",  "yo.cosh",  "yo.asinh",  "yo.acosh", "yo.atanh",
      "yo.erf",     "yo.erfc",  "yo.clz",   "yo.ctz",    "yo.isnan", "yo.isinf",
      "yo.isfinite"};

  FunctionImpl *F = getCommonFunction({A});
  if (!F)
    return {};
  if (size_t(Op) >= std::size(Names))
    return F->setFault("there is no unary operation %d", int(Op));

  return createOp(*F, Names[size_t(Op)],
                  Op >= UnaryOp::IsNaN ? Bool : A.getType(),
                  A.getImpl()->getValue());
}

Tensor yo::binary(BinaryOp Op, Tensor A, Tensor B) {
  // In the order of BinaryOp.
  static const char *const Names[] = {
      "yo.add",      "yo.mul", "yo.min",   "yo.max", "yo.and",
      "yo.or",       "yo.xor", "yo.sub",   "yo.div", "yo.rem",
      "yo.shl",      "yo.shr", "yo.mulhi", "yo.pow", "yo.atan2",
      "yo.copysign", "yo.eq",  "yo.ne",    "yo.lt",  "yo.le"};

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
  return createOp(*F, Names[size_t(Op)],
                  Op >= BinaryOp::Eq ? Bool : A.getType(), In);
}

Tensor yo::select(Tensor Condition, Tensor A, Tensor B) {
  FunctionImpl *F = getCommonFunction({Condition, A, B});
  if (!F)
    return {};
  if (Condition.getType() != Bool || A.getType() != B.getType())
    return F->setFault("a selection needs a Bool and two equal types");
  return createTernary(*F, "yo.select", A.getType(), {Condition, A, B});
}

Tensor yo::fma(Tensor A, Tensor B, Tensor C) {
  FunctionImpl *F = getCommonFunction({A, B, C});
  if (!F)
    return {};
  if (!A.getType().isFloat() || A.getType() != B.getType() ||
      A.getType() != C.getType())
    return F->setFault("a fused product needs three floats of one type");
  return createTernary(*F, "yo.fma", A.getType(), {A, B, C});
}

Tensor yo::cast(Tensor A, ElementType Ty) {
  FunctionImpl *F = getCommonFunction({A});
  if (!F)
    return {};
  if (!getStorageBits(Ty))
    return F->setFault("0x%x is not a type of elements", Ty.getRaw());
  return createOp(*F, "yo.cast", Ty, A.getImpl()->getValue());
}

Tensor yo::bitCast(Tensor A, ElementType Ty) {
  FunctionImpl *F = getCommonFunction({A});
  if (!F)
    return {};
  if (!getStorageBits(Ty) || Ty.getWidth() != A.getType().getWidth())
    return F->setFault("a cast of bits needs a type of the same width");
  if (Ty.isPosition() || A.getType().isPosition())
    return F->setFault("the bits of a position cannot be used; cast it");
  return createOp(*F, "yo.bits", Ty, A.getImpl()->getValue());
}

//===----------------------------------------------------------------------===//
// Axes
//===----------------------------------------------------------------------===//

Tensor yo::bind(Tensor V, ListRef<Tensor> Axes) {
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
  for (AxisOp Axis : get_axes(Scalar)) {
    if (!llvm::is_contained(At, Axis.getResult()))
      return F->setFault("the value depends on an axis that is not bound");
  }

  auto Ty = get_tensor_type(Shape, Scalar.getType());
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

Tensor yo::reduce(BinaryOp Op, Tensor V, ListRef<Tensor> Axes) {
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
    for (AxisOp Axis : get_axes(I))
      Have.insert(Axis);
  }
  return llvm::all_of(get_axes(V),
                      [&](AxisOp Axis) { return Have.contains(Axis); });
}

/// Return the function of \p Place and \p V if they fit.
static FunctionImpl *getForStore(Tensor Place, Tensor V) {
  if (!Place || !V) {
    // A mistake that made one of them null is known already.
    if (Tensor Other = Place ? Place : V;
        Other && Other.getImpl()->Fn->Fault.empty())
      Other.getImpl()->Fn->setFault("a store needs a place and a value");
    return nullptr;
  }
  FunctionImpl *F = getCommonFunction({Place, V});
  if (!F)
    return nullptr;
  if (!F->IsKernel || Place.getImpl()->Place < 0)
    return F->setFault("only the memory of a kernel can be changed");
  if (Place.getType() != V.getType())
    return F->setFault("a value has another type than its memory; cast it");
  return F;
}

/// Store the tensor or scalar \p V into the whole of \p Place.
static void storeWhole(FunctionImpl &F, MemoryPlace &Place, Value V) {
  auto Want = cast<RankedTensorType>(Place.Now.getType());
  auto Have = dyn_cast<RankedTensorType>(V.getType());

  if (Have && get_lengths(Have) != get_lengths(Want))
    F.setFault("the value and its memory have different shapes");
  else if (!Have && !get_axes(V).empty())
    F.setFault("the value depends on an axis that the place does not have");
  else if (!Have)
    Place.Now = spread(F, V, Want);
  else if (llvm::any_of(F.Places,
                        [&](const MemoryPlace &P) { return P.Now == V; }))
    Place.Now = CopyOp::create(F.Builder, F.getLoc(), V);
  else
    Place.Now = V;
}

Value yo::getCondition(FunctionImpl &F, Tensor Cond) {
  if (!Cond || getCommonFunction({Cond}) != &F) {
    if (F.Fault.empty())
      F.setFault("a condition is null, or belongs to another function");
    return {};
  }
  Value V = Cond.getImpl()->getValue();
  if (Cond.getType() != Bool || isa<ShapedType>(V.getType()))
    return F.setFault("a condition needs to be a single Bool");
  return V;
}

/// Store \p V into \p Place, or combine both by \p Op. With \p Condition, only
/// do so where it is true.
static void change(std::optional<BinaryOp> Op, const Tensor *Condition,
                   Tensor Place, Tensor V) {
  FunctionImpl *F = getForStore(Place, V);
  if (!F)
    return;

  auto Kind = Op ? getReductionKind(*Op, Place.getType()) : std::nullopt;
  if (Op && !Kind)
    return void(F->setFault("an update does not exist for its type"));

  TensorImpl &To = *Place.getImpl();
  MemoryPlace &Memory = F->Places[size_t(To.Place)];
  if (!To.IsElement && Op && Place.getRank())
    return void(
        F->setFault("an update needs an element of memory; add its position"));
  if (!To.IsElement && !Op) {
    if (Condition)
      V = select(*Condition, V, Place);
    if (V)
      storeWhole(*F, Memory, V.getImpl()->getValue());
    return;
  }

  Value Val = V.getImpl()->getValue(), Mask;
  if (isa<ShapedType>(Val.getType()))
    return void(F->setFault(
        "a tensor does not fit into one element; use an element of it"));
  if (Condition && !(Mask = getCondition(*F, *Condition)))
    return;
  const bool IsCovered =
      isCovered(Val, To.Positions) && (!Mask || isCovered(Mask, To.Positions));
  if (!Op && !IsCovered)
    return void(F->setFault(
        "the value depends on an axis that the place does not have; use a "
        "reduction or an update"));

  OpBuilder &B = F->Builder;
  Value Next;
  if (IsCovered && is_distinct(To.Positions)) {
    // Each index has a place of its own, so this is a load and a store.
    if (Op || Mask) {
      Tensor Old = F->createTensor(
          To.Ty, LoadOp::create(B, F->getLoc(), Memory.Now, To.Positions));
      Tensor New = Op ? binary(*Op, Old, V) : V;
      if (Mask)
        New = select(*Condition, New, Old);
      if (!New)
        return;
      Val = New.getImpl()->Val;
    }
    Next = StoreOp::create(B, F->getLoc(), Val, Memory.Now, To.Positions);
  } else {
    auto Attr = Kind ? ReductionKindAttr::get(B.getContext(), *Kind)
                     : ReductionKindAttr();
    Next = UpdateOp::create(B, F->getLoc(), Memory.Now.getType(), Attr, Val,
                            Memory.Now, To.Positions, Mask);
  }
  if (F->createChecked(To.Ty, Next))
    Memory.Now = Next;
}

void yo::store(Tensor Place, Tensor V) { change({}, nullptr, Place, V); }

void yo::storeIf(Tensor Condition, Tensor Place, Tensor V) {
  change({}, &Condition, Place, V);
}

void yo::update(BinaryOp Op, Tensor Place, Tensor V) {
  change(Op, nullptr, Place, V);
}

void yo::updateIf(BinaryOp Op, Tensor Condition, Tensor Place, Tensor V) {
  change(Op, &Condition, Place, V);
}
