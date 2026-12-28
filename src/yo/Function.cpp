//===- Function.cpp - Functions, kernels and their loops ------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Function.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "yo/Impl.h"
#include "yo/Support/Error.h"
#include "yo/Support/Size.h"
#include "llvm/ADT/SmallBitVector.h"
#include <cstdarg>
#include <cstring>

using namespace mlir;
using namespace yo;
using namespace yo::detail;

//===----------------------------------------------------------------------===//
// FunctionImpl
//===----------------------------------------------------------------------===//

FunctionImpl::FunctionImpl(ContextImpl &Ctx, bool IsKernel)
    : Ctx(Ctx), IsKernel(IsKernel), Builder(Ctx.Module->getBodyRegion()) {
  // The function is the last one of the context while this runs.
  std::string Name =
      (IsKernel ? "kern" : "def") + std::to_string(Ctx.Functions.size());
  Location Loc = Builder.getUnknownLoc();

  Builder.setInsertionPointToEnd(Ctx.Module->getBody());
  if (IsKernel)
    Func = KernOp::create(Builder, Loc, Name);
  else
    Func = DefOp::create(Builder, Loc, Name);

  Body = &Func.getFunctionBody().front();
  Builder.setInsertionPointToEnd(Body);
}

Tensor FunctionImpl::setFault(const char *Format, ...) {
  va_list Args;
  va_start(Args, Format);
  (void)reportErrorV(Format, Args);
  va_end(Args);

  // Later mistakes often follow from the first.
  if (Fault.empty())
    Fault = getLastError();
  return {};
}

Tensor FunctionImpl::createTensor(ElementType Ty, Value V) {
  TensorImpl &T = Values.emplace_back();
  T.Fn = this;
  T.Ty = Ty;
  T.Val = V;
  return Tensor(&T);
}

Tensor FunctionImpl::createPlace(ElementType Ty, Value V) {
  Places.push_back({Ty, V});
  Tensor T = createTensor(Ty, V);
  T.getImpl()->Place = int(Places.size()) - 1;
  return T;
}

Tensor FunctionImpl::createChecked(ElementType Ty, Value V) {
  std::string Text;
  ScopedDiagnosticHandler Catcher(&Ctx.MLIRCtx, [&](Diagnostic &Problem) {
    if (Problem.getSeverity() == DiagnosticSeverity::Error)
      Text = Problem.str();
    return success();
  });

  if (Operation *Op = V.getDefiningOp(); Op && failed(verify(Op)))
    return setFault("%s", Text.c_str());
  return createTensor(Ty, V);
}

bool FunctionImpl::isOpen() {
  if (IsClosed)
    setFault("a function cannot change after its first use");
  return !IsClosed;
}

void FunctionImpl::finish(ValueRange Results) {
  RetOp::create(Builder, getLoc(), Results);
  Func.setType(
      Builder.getFunctionType(Body->getArgumentTypes(), Results.getTypes()));
}

LogicalResult FunctionImpl::close() {
  if (!IsClosed && Fault.empty()) {
    if (!Blocks.empty())
      setFault("a loop or a condition of the kernel has no end");
    else if (!IsKernel && ResultTy == ElementType())
      setFault("the function has no result");
  }

  if (!Fault.empty()) {
    if (Name.empty())
      return reportError("%s", Fault.c_str());
    return reportError("%s: %s", Name.c_str(), Fault.c_str());
  }
  if (IsClosed)
    return success();

  // The launch finds them in the shapes of the buffers.
  llvm::SmallBitVector Found(NumSizes);
  for (ArrayRef<int64_t> Shape : ArgShapes) {
    for (int64_t N : Shape) {
      if (isDynamicSize(N))
        Found.set(getDynamicNumber(N));
    }
  }
  if (!Found.all())
    return reportError("no argument has the dynamic length %d",
                       Found.find_first_unset());

  IsClosed = true;
  if (!IsKernel)
    return success();

  // A kernel returns what its arguments contain in the end.
  SmallVector<Value> Results;
  for (size_t I = 0; I < ArgTys.size(); ++I)
    Results.push_back(Places[I].Now);
  finish(Results);
  return success();
}

//===----------------------------------------------------------------------===//
// Function
//===----------------------------------------------------------------------===//

/// Return whether \p Size is a length that \p F can use.
static bool isValidSize(FunctionImpl &F, int64_t Size) {
  return Size > 0 ||
         (isDynamicSize(Size) && getDynamicNumber(Size) < F.NumSizes);
}

/// Check the type and the shape of a tensor for \p F.
static bool isValidShape(FunctionImpl &F, ElementType Ty,
                         ListRef<int64_t> Shape) {
  if (!getStorageBits(Ty)) {
    F.setFault("0x%x is not a type of elements", Ty.getRaw());
    return false;
  }
  if (Shape.size() > MaxRank) {
    F.setFault("a tensor cannot have %zu dimensions", Shape.size());
    return false;
  }
  if (llvm::any_of(Shape, [&](int64_t N) { return !isValidSize(F, N); }) ||
      !getNumBytes(Ty, {Shape.data(), Shape.size()})) {
    F.setFault("a dimension is not positive, or the tensor is too large");
    return false;
  }
  return true;
}

static RankedTensorType createTensorType(FunctionImpl &F, ElementType Ty,
                                         ListRef<int64_t> Shape) {
  return yo::getTensorType(ArrayRef(Shape.data(), Shape.size()),
                           convertType(&F.Ctx.MLIRCtx, Ty));
}

Tensor Function::addArgument(ElementType Ty, ListRef<int64_t> Shape) {
  if (!Impl || !Impl->isOpen() || !isValidShape(*Impl, Ty, Shape))
    return {};
  if (Impl->Places.size() > Impl->ArgTys.size())
    return Impl->setFault("arguments have to come before variables");
  if (!Impl->Blocks.empty())
    return Impl->setFault("arguments have to come before loops and conditions");

  // Functions take single elements as scalars.
  Type ArgTy = convertType(&Impl->Ctx.MLIRCtx, Ty);
  if (Impl->IsKernel || !Shape.empty())
    ArgTy = createTensorType(*Impl, Ty, Shape);

  Value V = Impl->Body->addArgument(ArgTy, Impl->getLoc());
  Impl->ArgTys.push_back(Ty);
  Impl->ArgShapes.push_back(ArrayRef<int64_t>());
  if (auto TensorTy = dyn_cast<RankedTensorType>(ArgTy))
    Impl->ArgShapes.back() = getLengths(TensorTy);
  Impl->Args.push_back(Impl->IsKernel ? Impl->createPlace(Ty, V)
                                      : Impl->createTensor(Ty, V));
  return Impl->Args.back();
}

unsigned Function::getNumArguments() const {
  return Impl ? unsigned(Impl->Args.size()) : 0;
}

Tensor Function::getArgument(unsigned I) const {
  return I < getNumArguments() ? Impl->Args[I] : Tensor();
}

void Function::setName(const std::string &Name) {
  if (Impl)
    Impl->Name = Name;
}

std::string Function::getName() const { return Impl ? Impl->Name : ""; }

/// Return the elements \p Data, of which each takes \p Bits bits.
static DenseElementsAttr getElements(RankedTensorType Ty, unsigned Bits,
                                     const void *Data) {
  size_t Count = size_t(Ty.getNumElements());
  auto *Bytes = static_cast<const char *>(Data);
  Type Element = Ty.getElementType();

  if (Element.isIntOrFloat() && Bits >= 8 &&
      Element.getIntOrFloatBitWidth() == Bits)
    return DenseElementsAttr::getFromRawBuffer(
        Ty, ArrayRef(Bytes, Count * Bits / 8));

  auto Real = dyn_cast<FloatType>(Element);
  unsigned Width =
      isa<IndexType>(Element) ? 64 : Element.getIntOrFloatBitWidth();
  std::vector<APInt> Integers;
  std::vector<APFloat> Reals;

  for (size_t I = 0; I < Count; ++I) {
    uint64_t Words[2] = {0, 0};
    size_t First = I * Bits;
    memcpy(Words, Bytes + First / 8, std::max(Bits / 8, 1u));
    Words[0] >>= First % 8;

    APInt V = APInt(128, Words).trunc(Width);
    if (Real)
      Reals.push_back(APFloat(Real.getFloatSemantics(), V));
    else
      Integers.push_back(V);
  }

  return Real ? DenseElementsAttr::get(Ty, Reals)
              : DenseElementsAttr::get(Ty, Integers);
}

Tensor Function::createConstant(ElementType Ty, ListRef<int64_t> Shape,
                                const void *Data) {
  if (!Impl || !Impl->isOpen() || !isValidShape(*Impl, Ty, Shape))
    return {};
  if (!Data)
    return Impl->setFault("a constant needs data");
  if (hasDynamicSize({Shape.data(), Shape.size()}))
    return Impl->setFault("a constant needs known lengths");

  OpBuilder B = OpBuilder::atBlockBegin(Impl->Body);
  return Impl->createTensor(
      Ty, ConstOp::create(B, Impl->getLoc(),
                          getElements(createTensorType(*Impl, Ty, Shape),
                                      getStorageBits(Ty), Data)));
}

std::string Function::getText() const {
  std::string Text;
  if (Impl) {
    llvm::raw_string_ostream Stream(Text);
    Impl->Func->print(Stream);
  }
  return Text;
}

Tensor Function::createAxis(int64_t Size) {
  if (!Impl || !Impl->isOpen())
    return {};
  if (!isValidSize(*Impl, Size))
    return Impl->setFault("an axis needs a positive length");

  // At the start, an axis can be used everywhere.
  OpBuilder B = OpBuilder::atBlockBegin(Impl->Body);
  return Impl->createTensor(
      Index,
      AxisOp::create(B, Impl->getLoc(), Impl->Ctx.NumAxes++, uint64_t(Size)));
}

void Function::setResult(Tensor V) {
  if (!Impl || !Impl->isOpen() || !V)
    return;
  if (Impl->IsKernel) {
    Impl->setFault("a kernel has no result; store into its arguments");
    return;
  }
  if (Impl->ResultTy != ElementType()) {
    Impl->setFault("a function has only one result");
    return;
  }
  if (V.getImpl()->Fn != Impl) {
    Impl->setFault("the result belongs to another function");
    return;
  }

  Value Result = V.getImpl()->getValue();
  if (!getAxes(Result).empty()) {
    Impl->setFault("the result depends on an axis; bind the axis first");
    return;
  }

  Impl->finish(Result);
  Impl->ResultTy = V.getType();
}

/// Check the arguments of a call of \p F in \p Caller.
static bool isValidCall(FunctionImpl &Caller, FunctionImpl &F,
                        ListRef<Tensor> Args) {
  if (F.IsKernel) {
    Caller.setFault("a kernel is launched, not called");
    return false;
  }
  if (&Caller.Ctx != &F.Ctx) {
    Caller.setFault("the function belongs to another context");
    return false;
  }
  if (Args.size() != F.ArgTys.size()) {
    Caller.setFault("the function takes %zu arguments, not %zu",
                    F.ArgTys.size(), Args.size());
    return false;
  }

  for (size_t I = 0; I < Args.size(); ++I) {
    TensorImpl &Arg = *Args[I].getImpl();
    if (Arg.Ty != F.ArgTys[I] ||
        Arg.getValue().getType() !=
            F.Body->getArgument(unsigned(I)).getType()) {
      Caller.setFault("argument %zu has the wrong type or shape", I);
      return false;
    }
  }
  return true;
}

Tensor Function::call(ListRef<Tensor> Args) {
  if (Args.empty()) {
    (void)reportError("a call needs an argument, which tells where it belongs");
    return {};
  }

  FunctionImpl *Caller = getCommonFunction(Args);
  if (!Caller)
    return {};
  if (!Impl)
    return Caller->setFault("a call needs a function");
  if (Caller == Impl)
    return Caller->setFault("a function cannot call itself");
  if (failed(Impl->close()))
    return Caller->setFault("%s", Impl->Fault.c_str());
  if (!isValidCall(*Caller, *Impl, Args))
    return {};

  SmallVector<Value> Values;
  for (Tensor Arg : Args)
    Values.push_back(Arg.getImpl()->getValue());

  return Caller->createTensor(
      Impl->ResultTy,
      CallOp::create(Caller->Builder, Impl->getLoc(),
                     Impl->Func.getResultTypes()[0],
                     SymbolTable::getSymbolName(Impl->Func), Values,
                     /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr));
}

//===----------------------------------------------------------------------===//
// Kernel
//===----------------------------------------------------------------------===//

Tensor Kernel::createVariable(ElementType Ty, ListRef<int64_t> Shape) {
  if (!Impl || !Impl->isOpen() || !isValidShape(*Impl, Ty, Shape))
    return {};
  if (!Impl->IsKernel)
    return Impl->setFault("a function has no variables");
  if (!Impl->Blocks.empty())
    return Impl->setFault(
        "variables have to come before the loops that use them");

  return Impl->createPlace(Ty,
                           EmptyOp::create(Impl->Builder, Impl->getLoc(),
                                           createTensorType(*Impl, Ty, Shape)));
}

int64_t Kernel::createDynamicSize() {
  if (!Impl || !Impl->isOpen())
    return 0;
  if (!Impl->IsKernel) {
    Impl->setFault("only a kernel has dynamic lengths");
    return 0;
  }
  if (Impl->NumSizes == MaxDynamicSizes) {
    Impl->setFault("a kernel cannot have more dynamic lengths");
    return 0;
  }
  return getDynamicSize(Impl->NumSizes++);
}

Tensor Kernel::getSizeValue(int64_t Size) {
  if (!Impl || !Impl->isOpen())
    return {};
  if (!isValidSize(*Impl, Size))
    return Impl->setFault("this is not a length of the kernel");
  if (!isDynamicSize(Size))
    return getInt(Index, Size);
  OpBuilder B = OpBuilder::atBlockBegin(Impl->Body);
  return Impl->createTensor(Index, SizeOp::create(B, Impl->getLoc(), Size));
}

/// Return the present values of all places of \p F.
static SmallVector<Value> getPlaces(FunctionImpl &F) {
  return llvm::map_to_vector(
      F.Places, [](const MemoryPlace &Place) { return Place.Now; });
}

static void setPlaces(FunctionImpl &F, ValueRange Now) {
  for (auto [Place, V] : llvm::zip_equal(F.Places, Now))
    Place.Now = V;
}

/// Return the condition \p Cond of a block of \p F as a scalar, or null after a
/// mistake.
static Value getCondition(FunctionImpl &F, Tensor Cond) {
  if (!Cond || getCommonFunction({Cond}) != &F) {
    if (F.Fault.empty())
      F.setFault("a condition is null, or belongs to another function");
    return {};
  }
  Value V = Cond.getImpl()->getValue();
  if (Cond.getType() != Bool || isa<ShapedType>(V.getType()) ||
      !getAxes(V).empty()) {
    F.setFault("the condition of a block needs to be a single Bool");
    return {};
  }
  return V;
}

/// Return the scalar \p V as a tensor, which is how conditions get to the
/// program that launches the steps.
static Value getAsTensor(FunctionImpl &F, Value V) {
  return BindOp::create(F.Builder, F.getLoc(),
                        RankedTensorType::get({}, V.getType()), V,
                        ValueRange{});
}

/// Compute \p V again with the values that \p Now has for others. Return \p V
/// itself if it depends on none of them.
static Value repeat(FunctionImpl &F, Value V, IRMapping &Now) {
  if (Now.contains(V))
    return Now.lookup(V);

  Operation *Op = V.getDefiningOp();
  bool Changed = false;
  if (Op && !isa<ForOp, IfOp>(Op)) {
    for (Value Operand : Op->getOperands())
      Changed |= repeat(F, Operand, Now) != Operand;
  }
  if (!Changed)
    Now.map(V, V);
  else
    F.Builder.clone(*Op, Now);
  return Now.lookup(V);
}

/// Begin a loop of at most \p Count iterations in \p F. With \p First, it only
/// begins if this is 1, and goes on while the same condition holds.
static Tensor addLoop(FunctionImpl &F, int64_t Count, Value First) {
  // Any place may change in the loop. Those that do not are removed after
  // lowering.
  SmallVector<Value> Before = getPlaces(F);
  auto Loop = ForOp::create(F.Builder, F.getLoc(), Count, Before,
                            First ? getAsTensor(F, First) : Value());
  Block &Body = Loop.getBody().front();
  F.Blocks.push_back({Loop, std::move(Before), First});
  F.Builder.setInsertionPointToEnd(&Body);
  setPlaces(F, Body.getArguments().drop_front());
  return F.createTensor(Index, Body.getArgument(0));
}

/// Return whether \p K can have blocks now.
static bool isOpenKernel(FunctionImpl *K) {
  if (!K || !K->isOpen())
    return false;
  if (!K->IsKernel)
    K->setFault("only a kernel has loops and conditions");
  return K->IsKernel;
}

Tensor Kernel::beginLoop(int64_t Count) {
  if (!isOpenKernel(Impl))
    return {};
  if (Count < 0)
    return Impl->setFault("a loop cannot run %lld times", (long long)Count);
  return addLoop(*Impl, Count, {});
}

Tensor Kernel::beginWhile(Tensor Condition, int64_t MaxCount) {
  if (!isOpenKernel(Impl))
    return {};
  if (MaxCount < 0)
    return Impl->setFault("a loop cannot run %lld times", (long long)MaxCount);
  Value First = getCondition(*Impl, Condition);
  if (!First)
    return {};

  // Without memory in the condition, the loop would never end.
  llvm::SmallPtrSet<Value, 8> Memory;
  Memory.insert_range(getPlaces(*Impl));
  llvm::SetVector<Value> Parts;
  Parts.insert(First);
  bool Changes = false;
  for (size_t I = 0; I < Parts.size() && !Changes; ++I) {
    Changes = Memory.contains(Parts[I]);
    if (Operation *Op = Parts[I].getDefiningOp())
      Parts.insert_range(Op->getOperands());
  }
  if (!Changes)
    return Impl->setFault("the condition of a loop does not depend on the "
                          "present value of any memory");
  return addLoop(*Impl, MaxCount, First);
}

/// End the innermost loop of \p F, which goes on while \p Next is 1, or for all
/// its iterations if \p Next is null.
static void finishLoop(FunctionImpl &F, Value Next) {
  OpenBlock Loop = F.Blocks.back();
  auto For = llvm::cast<ForOp>(Loop.Op);
  if (Loop.Condition) {
    IRMapping Now;
    Now.map(Loop.Before, getPlaces(F));
    Next = repeat(F, Loop.Condition, Now);
  }

  SmallVector<Value> Last = getPlaces(F);
  if (Next)
    Last.push_back(getAsTensor(F, Next));
  For.setTested(bool(Next));
  YieldOp::create(F.Builder, F.getLoc(), Last);
  F.Builder.setInsertionPointAfter(For);
  setPlaces(F, For.getResults());
  F.Blocks.pop_back();
}

/// Return whether the innermost block of \p K is a loop, if \p IsLoop is set,
/// or else a condition.
static bool isInBlock(FunctionImpl *K, bool IsLoop) {
  if (!K || !K->isOpen())
    return false;
  if (!K->Blocks.empty() && isa<ForOp>(K->Blocks.back().Op) == IsLoop)
    return true;
  K->setFault(IsLoop ? "there is no loop to end"
                     : "there is no condition to end or to continue");
  return false;
}

void Kernel::endLoop() {
  if (isInBlock(Impl, /*IsLoop=*/true))
    finishLoop(*Impl, {});
}

void Kernel::endLoopWhile(Tensor Condition) {
  if (!isInBlock(Impl, /*IsLoop=*/true))
    return;
  if (Impl->Blocks.back().Condition) {
    Impl->setFault("the loop has a condition at its beginning");
    return;
  }
  if (Value Next = getCondition(*Impl, Condition))
    finishLoop(*Impl, Next);
}

void Kernel::beginIf(Tensor Condition) {
  if (!isOpenKernel(Impl))
    return;
  Value Cond = getCondition(*Impl, Condition);
  if (!Cond)
    return;

  SmallVector<Value> Before = getPlaces(*Impl);
  auto If = IfOp::create(Impl->Builder, Impl->getLoc(),
                         getAsTensor(*Impl, Cond), TypeRange(Before));
  Impl->Builder.setInsertionPointToEnd(&If.getThen().front());
  Impl->Blocks.push_back({If, std::move(Before), {}});
}

void Kernel::beginElse() {
  if (!isInBlock(Impl, /*IsLoop=*/false))
    return;
  OpenBlock &Open = Impl->Blocks.back();
  if (Open.HasElse) {
    Impl->setFault("a condition has only one other block");
    return;
  }
  Open.HasElse = true;
  Open.Then = getPlaces(*Impl);
  setPlaces(*Impl, Open.Before);
  Impl->Builder.setInsertionPointToEnd(
      &llvm::cast<IfOp>(Open.Op).getElse().front());
}

void Kernel::endIf() {
  if (!isInBlock(Impl, /*IsLoop=*/false))
    return;
  if (!Impl->Blocks.back().HasElse)
    beginElse();

  OpenBlock Open = Impl->Blocks.back();
  Impl->Blocks.pop_back();
  auto If = llvm::cast<IfOp>(Open.Op);
  YieldOp::create(Impl->Builder, Impl->getLoc(), getPlaces(*Impl));
  Impl->Builder.setInsertionPointToEnd(&If.getThen().front());
  YieldOp::create(Impl->Builder, Impl->getLoc(), Open.Then);
  Impl->Builder.setInsertionPointAfter(If);
  setPlaces(*Impl, If.getResults());
}
