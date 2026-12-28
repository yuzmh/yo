//===- Function.cpp - Functions, kernels and their loops ------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Function.h"
#include "mlir/IR/Verifier.h"
#include "yo/Impl.h"
#include "yo/Support/Error.h"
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
    if (!Loops.empty())
      setFault("a loop of the kernel has no end");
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

/// Check the type and the shape of a tensor for \p F.
static bool isValidShape(FunctionImpl &F, ElementType Ty,
                         ListRef<int64_t> Shape) {
  if (!getStorageBits(Ty)) {
    F.setFault("0x%x is not a type of elements", Ty.getAsOpaqueValue());
    return false;
  }
  if (Shape.size() > MaxRank) {
    F.setFault("a tensor cannot have %zu dimensions", Shape.size());
    return false;
  }
  if (!getNumBytes(Ty, {Shape.data(), Shape.size()})) {
    F.setFault("a dimension is not positive, or the tensor is too large");
    return false;
  }
  return true;
}

static RankedTensorType getTensorType(FunctionImpl &F, ElementType Ty,
                                      ListRef<int64_t> Shape) {
  return RankedTensorType::get(ArrayRef(Shape.data(), Shape.size()),
                               convertType(&F.Ctx.MLIRCtx, Ty));
}

Tensor Function::addArgument(ElementType Ty, ListRef<int64_t> Shape) {
  if (!Impl || !Impl->isOpen() || !isValidShape(*Impl, Ty, Shape))
    return {};
  if (Impl->Places.size() > Impl->ArgTys.size())
    return Impl->setFault("arguments have to come before variables");
  if (!Impl->Loops.empty())
    return Impl->setFault("arguments have to come before loops");

  // Functions take single elements as scalars.
  Type ArgTy = convertType(&Impl->Ctx.MLIRCtx, Ty);
  if (Impl->IsKernel || !Shape.empty())
    ArgTy = getTensorType(*Impl, Ty, Shape);

  Value V = Impl->Body->addArgument(ArgTy, Impl->getLoc());
  Impl->ArgTys.push_back(Ty);
  Impl->ArgShapes.push_back(ArrayRef<int64_t>());
  if (auto TensorTy = dyn_cast<RankedTensorType>(ArgTy))
    Impl->ArgShapes.back() = TensorTy.getShape();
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

  OpBuilder B = OpBuilder::atBlockBegin(Impl->Body);
  return Impl->createTensor(
      Ty, ConstOp::create(B, Impl->getLoc(),
                          getElements(getTensorType(*Impl, Ty, Shape),
                                      getStorageBits(Ty), Data)));
}

std::string Function::str() const {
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
  if (Size <= 0)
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
  Impl->ResultTy = V.getElementType();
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
  if (!Impl->Loops.empty())
    return Impl->setFault(
        "variables have to come before the loops that use them");

  return Impl->createPlace(Ty,
                           EmptyOp::create(Impl->Builder, Impl->getLoc(),
                                           getTensorType(*Impl, Ty, Shape)));
}

Tensor Kernel::beginLoop(int64_t Count) {
  if (!Impl || !Impl->isOpen())
    return {};
  if (!Impl->IsKernel)
    return Impl->setFault("only a kernel has loops");
  if (Count < 0)
    return Impl->setFault("a loop cannot run %lld times", (long long)Count);

  // Any place may change in the loop. Those that do not are removed after
  // lowering.
  SmallVector<Value> Now;
  for (const MemoryPlace &Place : Impl->Places)
    Now.push_back(Place.Now);

  auto Loop = ForOp::create(Impl->Builder, Impl->getLoc(), Count, Now);
  Block *LoopBody = &Loop.getBody().front();
  Impl->Loops.push_back({Loop, Impl->Places.size()});
  Impl->Builder.setInsertionPointToEnd(LoopBody);

  for (auto [Place, Arg] :
       llvm::zip(Impl->Places, LoopBody->getArguments().drop_front()))
    Place.Now = Arg;

  return Impl->createTensor(Index, LoopBody->getArgument(0));
}

void Kernel::endLoop() {
  if (!Impl || !Impl->isOpen())
    return;
  if (Impl->Loops.empty()) {
    Impl->setFault("there is no loop to end");
    return;
  }

  OpenLoop Loop = Impl->Loops.back();
  Impl->Loops.pop_back();
  SmallVector<Value> Last;
  for (size_t I = 0; I < Loop.NumPlaces; ++I)
    Last.push_back(Impl->Places[I].Now);

  YieldOp::create(Impl->Builder, Impl->getLoc(), Last);
  Impl->Builder.setInsertionPointAfter(Loop.Op);

  for (size_t I = 0; I < Loop.NumPlaces; ++I)
    Impl->Places[I].Now = Loop.Op.getResult(unsigned(I));
}
