//===- Graph.cpp - Arrays that are computed when they are needed ----------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include <bit>
#include <cmath>

using namespace yothon;

PyObject *yothon::Error = nullptr;

void yothon::failWithLastError() { fail(Error, "%s", yo::getLastError()); }

//===----------------------------------------------------------------------===//
// Memory
//===----------------------------------------------------------------------===//

static NodeRef createLeaf(PyObject *Dev, const Info &Facts, yo::Buffer Data,
                          std::shared_ptr<Storage> Whole = nullptr) {
  if (!Data)
    failWithLastError();
  auto N = std::make_shared<Node>();
  N->Facts = Facts;
  N->Dev = Ref::share(Dev);
  N->Memory = std::make_shared<Storage>(N->Dev, Data, std::move(Whole));
  return N;
}

NodeRef yothon::allocate(PyObject *Dev, const Info &Facts) {
  return createLeaf(
      Dev, Facts,
      Box<Device>::get(Dev).Ctx->createBuffer(Facts.Ty, Facts.Dims));
}

NodeRef yothon::upload(PyObject *Dev, const Info &Facts, const void *Bytes) {
  NodeRef N = allocate(Dev, Facts);
  if (!N->Memory->Data.write(Bytes))
    failWithLastError();
  return N;
}

NodeRef yothon::view(const NodeRef &N, const Shape &Dims) {
  Storage &S = *N->Memory;
  yo::Buffer Data = S.getDevice().Ctx->wrapMemory(N->Facts.Ty, Dims,
                                                  S.Data.getDevicePointer());
  return createLeaf(S.Dev, {N->Facts.Ty, Dims}, Data,
                    S.Whole ? S.Whole : N->Memory);
}

NodeRef yothon::slice(const NodeRef &N, int64_t First, int64_t Count) {
  Storage &S = *N->Memory;
  Info Facts = N->Facts;
  Facts.Dims[0] = Count;
  return createLeaf(S.Dev, Facts, S.Data.slice(First, Count),
                    S.Whole ? S.Whole : N->Memory);
}

NodeRef yothon::wrapMemory(PyObject *Dev, const Info &Facts, void *Memory,
                           std::shared_ptr<void> Owner) {
  NodeRef N = createLeaf(
      Dev, Facts,
      Box<Device>::get(Dev).Ctx->wrapMemory(Facts.Ty, Facts.Dims, Memory));
  N->Memory->Owner = std::move(Owner);
  return N;
}

void yothon::makeUnique(NodeRef &N) {
  evaluate(*N);
  if (N.use_count() == 1 && N->Memory.use_count() == 1 &&
      (!N->Memory->Whole || N->Memory->Whole.use_count() == 1))
    return;
  NodeRef Copy = allocate(N->Dev, N->Facts);
  if (!Copy->Memory->Data.copy(N->Memory->Data))
    failWithLastError();
  N = std::move(Copy);
}

//===----------------------------------------------------------------------===//
// Programs
//===----------------------------------------------------------------------===//

namespace {

/// The nodes that a kernel computes, in an order in which each one comes after
/// its inputs.
class Program {
public:
  explicit Program(PyObject *Dev) : Dev(Dev) {
    static uint64_t LastVisit = 0;
    Visit = ++LastVisit;
  }

  void add(const NodeRef &N);
  void addToKey(const Op &What);

  /// Run a kernel that stores the last node to \p Dest, or to a part of it.
  void run(Node &Dest, const Op *Part, const std::vector<NodeRef> &In);

private:
  PyObject *Dev;
  uint64_t Visit;
  Key Id;
  std::vector<Node *> Order, Leaves;

  /// The node that was added last.
  Node *Last = nullptr;

  /// The bits of numbers that are likely to change from one run to the next.
  std::vector<int64_t> Numbers;

  yo::Kernel build(const Node &Dest, const Op *Part,
                   const std::vector<NodeRef> &In);
};

} // namespace

/// Return whether the compiler should know a number, as in x * 2.
static bool isSpecial(const Node &N) {
  if (N.What.Code == PositionNumber)
    return false;
  double X = N.What.Code == FloatNumber
                 ? std::bit_cast<double>(N.What.Params[0])
                 : double(N.What.Params[0]);
  if (!std::isfinite(X) || std::fabs(X) == 0.5)
    return true;
  return X == std::trunc(X) && (std::fabs(X) <= 64 || std::fabs(X) >= 0x1p53);
}

void Program::addToKey(const Op &What) {
  Id.push_back(int64_t(What.Kind) << 32 | What.Code);
  Id.push_back(int64_t(What.Params.size()));
  Id.insert(Id.end(), What.Params.begin(), What.Params.end());
}

void Program::add(const NodeRef &N) {
  for (const NodeRef &X : N->In) {
    if (X->Visit != Visit)
      add(X);
  }
  Last = N.get();
  if (N->Visit == Visit)
    return;

  if (N->Memory) {
    // Views of the same memory in the same shape are one argument.
    for (Node *X : Leaves) {
      if (X->Memory->Data.getDevicePointer() !=
              N->Memory->Data.getDevicePointer() ||
          X->Facts.Ty != N->Facts.Ty || !(X->Facts.Dims == N->Facts.Dims))
        continue;
      N->Visit = Visit;
      N->Place = X->Place;
      return;
    }
    Leaves.push_back(N.get());
  }
  N->Visit = Visit;
  N->Place = unsigned(Order.size());
  Order.push_back(N.get());

  if (N->What.Kind == OpKind::Number && !isSpecial(*N)) {
    Numbers.push_back(N->What.Params[0]);
    Id.push_back(int64_t(1) << 40 | N->What.Code);
  } else {
    addToKey(N->What);
  }
  for (const NodeRef &X : N->In)
    Id.push_back(X->Place);
  Id.push_back(N->Facts.Ty.getRaw());
  if (N->Memory) {
    Id.push_back(N->Facts.Dims.Rank);
    Id.insert(Id.end(), N->Facts.Dims.begin(), N->Facts.Dims.end());
  }
}

/// Return number \p I of \p Numbers with the type \p Ty.
static Tensor getNumber(yo::Kernel K, Tensor Numbers, int64_t I, bool IsFloat,
                        ElementType Ty) {
  Tensor Bits = Numbers.at({K.getInt(yo::Index, I)});
  return cast(IsFloat ? bitCast(Bits, yo::F64) : Bits, Ty);
}

yo::Kernel Program::build(const Node &Dest, const Op *Part,
                          const std::vector<NodeRef> &In) {
  yo::Kernel K = Box<Device>::get(Dev).Ctx->createKernel();
  std::vector<Tensor> Values(Order.size());
  auto Get = [&](const std::vector<NodeRef> &List) {
    std::vector<Tensor> Out;
    for (const NodeRef &X : List)
      Out.push_back(Values[X->Place]);
    return Out;
  };

  for (Node *X : Leaves)
    Values[X->Place] = K.addArgument(X->Facts.Ty, X->Facts.Dims);
  Tensor All;
  if (!Numbers.empty())
    All = K.addArgument(yo::I64, {int64_t(Numbers.size())});
  Tensor To =
      Part ? Values[Dest.Place] : K.addArgument(Dest.Facts.Ty, Dest.Facts.Dims);

  int64_t Next = 0;
  for (Node *N : Order) {
    if (N->Memory)
      continue;
    if (N->What.Kind == OpKind::Number && !isSpecial(*N))
      Values[N->Place] =
          getNumber(K, All, Next++, N->What.Code == FloatNumber, N->Facts.Ty);
    else
      Values[N->Place] = emit(K, N->What, Get(N->In), N->Facts);
  }

  Tensor V = Values[Last->Place];
  if (Part) {
    std::vector<Tensor> Inputs = Get(In);
    std::vector<Info> Facts;
    for (const NodeRef &X : In)
      Facts.push_back(X->Facts);
    emitStore(K, To, *Part, Inputs, infer(*Part, Facts), V);
  } else {
    store(To, V);
  }
  if (!K.compile())
    failWithLastError();
  return K;
}

void Program::run(Node &Dest, const Op *Part, const std::vector<NodeRef> &In) {
  if (Part) {
    addToKey(*Part);
    for (const NodeRef &X : In)
      Id.push_back(X->Place);
  }
  Device &D = Box<Device>::get(Dev);
  yo::Kernel &K = D.Kernels[Id];
  if (!K) {
    try {
      K = build(Dest, Part, In);
    } catch (const Failure &) {
      D.Kernels.erase(Id);
      throw;
    }
  }

  std::vector<yo::Buffer> Args;
  for (Node *X : Leaves)
    Args.push_back(X->Memory->Data);
  NodeRef All;
  if (!Numbers.empty()) {
    Shape Count;
    Count.push(int64_t(Numbers.size()));
    All = upload(Dev, {yo::I64, Count}, Numbers.data());
    Args.push_back(All->Memory->Data);
  }
  if (!Part)
    Args.push_back(Dest.Memory->Data);
  if (!K.launch(Args))
    failWithLastError();
}

void yothon::evaluate(Node &N) {
  if (N.Memory)
    return;
  if (!N.Dev)
    fail(PyExc_ValueError, "the array belongs to no device");
  NodeRef Out = allocate(N.Dev, N.Facts);
  Program P(N.Dev);
  // The program does not keep its nodes, so this need not own the last one.
  P.add(NodeRef(NodeRef(), &N));
  P.run(*Out, nullptr, {});
  N.Memory = std::move(Out->Memory);
  N.What = {};
  N.In.clear();
  N.Depth = 0;
}

void yothon::assign(NodeRef &Dest, const Op &Part,
                    const std::vector<NodeRef> &In, const NodeRef &V) {
  // Only then can the value not use the memory in another shape.
  auto Settle = [](Node &N) {
    if (N.What.Kind != OpKind::Number)
      evaluate(N);
  };
  Settle(*V);
  for (const NodeRef &X : In)
    Settle(*X);
  makeUnique(Dest);
  Program P(Dest->Dev);
  P.add(Dest);
  for (const NodeRef &X : In)
    P.add(X);
  P.add(V);
  P.run(*Dest, &Part, In);
}

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

Ref yothon::getDevice(const std::vector<Value> &In) {
  PyObject *Dev = nullptr;
  for (const Value &V : In) {
    if (!V.Array || !V.Array->Dev || V.Array->Dev == Dev)
      continue;
    if (Dev)
      fail(PyExc_ValueError, "the arrays are on different devices; use to()");
    Dev = V.Array->Dev;
  }
  return Ref::share(Dev);
}

Value yothon::createNumber(Op What, ElementType Ty) {
  if (Trace *T = Trace::Current)
    return Value(emit(T->getKernel(), What, {}, {Ty, {}}));
  auto N = std::make_shared<Node>();
  N->Facts.Ty = Ty;
  N->What = std::move(What);
  return N;
}

Value yothon::apply(Op What, std::vector<Value> In) {
  std::vector<Info> Facts;
  if (Trace *T = Trace::Current) {
    std::vector<Tensor> Tensors;
    for (const Value &V : In) {
      Tensors.push_back(T->toTensor(V));
      Facts.push_back(Value(Tensors.back()).getInfo());
    }
    Info Out = infer(What, Facts);
    return Value(emit(T->getKernel(), What, Tensors, Out));
  }

  // A graph that never runs would grow in a loop.
  constexpr unsigned MostDepth = 128;
  auto N = std::make_shared<Node>();
  for (Value &V : In) {
    if (!V.Array)
      fail(PyExc_RuntimeError, "a value of a kernel is used after its end");
    Facts.push_back(V.Array->Facts);
    if (V.Array->Depth >= MostDepth)
      evaluate(*V.Array);
    N->Depth = std::max(N->Depth, V.Array->Depth + 1);
  }
  N->Facts = infer(What, Facts);
  N->Dev = getDevice(In);
  N->What = std::move(What);
  for (Value &V : In)
    N->In.push_back(std::move(V.Array));
  return N;
}
