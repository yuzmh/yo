//===- Array.cpp - The type of arrays and values --------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include "Operators.h"
#include "Trace.h"

using namespace yothon;

static Value &getValue(PyObject *O) { return Array::get(O).V; }

NodeRef &yothon::toMemory(PyObject *O) {
  if (!Array::is(O))
    fail(PyExc_TypeError, "expected an array, not %s", Py_TYPE(O)->tp_name);
  Value &V = getValue(O);
  if (!V.Array)
    fail(PyExc_RuntimeError, "a value of a kernel has no elements in Python");
  evaluate(*V.Array);
  return V.Array;
}

//===----------------------------------------------------------------------===//
// Keys
//===----------------------------------------------------------------------===//

/// A key such as a[2, 1:5, None, i], as an operation and its other inputs.
struct Selection {
  Op What = {OpKind::Index};
  std::vector<Value> In;
};

static void addItem(Selection &S, int64_t Kind, int64_t A = 0, int64_t B = 0,
                    int64_t C = 0) {
  S.What.Params.insert(S.What.Params.end(), {Kind, A, B, C});
}

/// Add the slice \p Item of an axis with the length \p Size.
static void addSlice(Selection &S, PyObject *Item, int64_t Size) {
  auto *Slice = reinterpret_cast<PySliceObject *>(Item);
  if (!yo::isDynamicSize(Size) && !Array::is(Slice->start) &&
      !Array::is(Slice->stop)) {
    Py_ssize_t Start, Stop, Step;
    check(PySlice_Unpack(Item, &Start, &Stop, &Step));
    int64_t Count = PySlice_AdjustIndices(Size, &Start, &Stop, Step);
    if (!Count)
      fail(PyExc_IndexError, "the slice has no elements");
    return addItem(S, AtSlice, Start, Step, Count);
  }

  auto Get = [&](PyObject *O, int64_t Default) {
    int64_t N = O == Py_None ? Default : toSize(O);
    return N < 0 && !yo::isDynamicSize(N) ? Size + N : N;
  };
  int64_t Start = Get(Slice->start, 0), Stop = Get(Slice->stop, Size);
  if ((Slice->step != Py_None && toSize(Slice->step) != 1) ||
      yo::isDynamicSize(Start))
    fail(PyExc_IndexError, "a slice of a dynamic length begins at a known "
                           "position, and takes each element");
  addItem(S, AtSlice, Start, 1, Stop - Start);
}

/// Return what \p Key selects from an array with \p Facts.
static Selection parseKey(PyObject *Key, const Info &Facts, PyObject *Dev) {
  Ref Items =
      PyTuple_Check(Key) ? Ref::share(Key) : Ref::take(PyTuple_Pack(1, Key));
  Py_ssize_t Count = PyTuple_GET_SIZE(Items.get());
  auto Get = [&](Py_ssize_t I) { return PyTuple_GET_ITEM(Items.get(), I); };
  unsigned Used = 0;
  for (Py_ssize_t I = 0; I < Count; ++I)
    Used += Get(I) != Py_None && Get(I) != Py_Ellipsis;
  if (Used > Facts.Dims.Rank)
    fail(PyExc_IndexError, "%u positions for an array with %u axes", Used,
         Facts.Dims.Rank);

  Selection S;
  unsigned Axis = 0;
  bool HasRest = false;
  auto AddRest = [&] {
    HasRest = true;
    for (unsigned N = Facts.Dims.Rank - Used; N; --N)
      addItem(S, AtSlice, 0, 1, Facts.Dims[Axis++]);
  };
  for (Py_ssize_t I = 0; I < Count; ++I) {
    PyObject *Item = Get(I);
    if (Item == Py_None) {
      addItem(S, AtNew);
    } else if (Item == Py_Ellipsis) {
      if (HasRest)
        fail(PyExc_IndexError, "a key has at most one ...");
      AddRest();
    } else if (PySlice_Check(Item)) {
      addSlice(S, Item, Facts.Dims[Axis++]);
    } else if (PyLong_Check(Item)) {
      int64_t N = toSize(Item), Size = Facts.Dims[Axis++];
      if (!yo::isDynamicSize(Size)) {
        if (N < -Size || N >= Size)
          fail(PyExc_IndexError,
               "position %lld is outside of axis %u, which "
               "has the length %lld",
               (long long)N, Axis - 1, (long long)Size);
        N += N < 0 ? Size : 0;
      }
      addItem(S, AtPosition, N);
    } else {
      Value V = toValue(Item, Dev);
      ElementType Ty = V.getInfo().Ty;
      if (Ty == yo::Bool || !(Ty.isInteger() || Ty.isPosition()))
        fail(PyExc_IndexError, "a position is an integer, not %s",
             getName(Ty).c_str());
      addItem(S, AtArray, int64_t(S.In.size()));
      S.In.push_back(cast(V, yo::Index));
      ++Axis;
    }
  }
  if (!HasRest)
    AddRest();
  return S;
}

/// Return \p Key as a mask if it is one Boolean array.
static std::optional<Value> toMask(PyObject *Key) {
  if (Array::is(Key) && getValue(Key).getInfo().Ty == yo::Bool)
    return getValue(Key);
  return std::nullopt;
}

static Ref getItem(PyObject *Self, PyObject *Key) {
  Value &V = getValue(Self);
  if (toMask(Key))
    fail(PyExc_IndexError, "the number of elements would only be known later; "
                           "use where()");
  Ref Dev = getDevice({V});
  Selection S = parseKey(Key, V.getInfo(), Dev);
  // The number of an input is its place among all of them.
  for (size_t I = 0; I < S.What.Params.size(); I += 4)
    S.What.Params[I + 1] += S.What.Params[I] == AtArray;
  S.In.insert(S.In.begin(), V);
  Ref Out = wrap(apply(std::move(S.What), std::move(S.In)));
  if (V.Memory != NoMemory) {
    ArrayData &Data = Array::get(Out);
    Data.Home = Ref::share(Self);
    Data.Index = Ref::share(Key);
  }
  return Out;
}

/// Store \p V to the elements \p Key of the memory \p Home of the open kernel.
static void storeInKernel(PyObject *Home, PyObject *Key, PyObject *V,
                          const BinaryOp *Update, PyObject *Where) {
  Trace &T = Trace::get("a store");
  Value &To = getValue(Home);
  T.setWritten(To);
  Info Facts = To.getInfo();

  std::optional<Value> Mask;
  Selection S;
  if (Mask = toMask(Key); Mask)
    S = parseKey(Py_Ellipsis, Facts, nullptr);
  else
    S = parseKey(Key, Facts, nullptr);
  if (Where)
    Mask = toValue(Where);

  std::vector<Tensor> In;
  std::vector<Info> InFacts;
  for (const Value &X : S.In) {
    In.push_back(T.toTensor(X));
    InFacts.push_back(X.getInfo());
  }
  Info Out = infer(S.What, InFacts);
  Out.Ty = Facts.Ty;
  Value From = toValue(V, Facts.Ty, nullptr);
  // Check that the shapes fit.
  Op Extend = {OpKind::Broadcast, 0, {Out.Dims.begin(), Out.Dims.end()}};
  infer(Extend, {From.getInfo()});
  if (Mask)
    infer(Extend, {Mask->getInfo()});
  Tensor Values = T.toTensor(From), If = Mask ? T.toTensor(*Mask) : Tensor();
  emitStore(T.getKernel(), To.Traced, S.What, In, Out, Values, Update, If);
}

static int setItem(PyObject *Self, PyObject *Key, PyObject *New) {
  if (!New)
    fail(PyExc_TypeError, "elements cannot be deleted");
  if (Trace::Current) {
    if (Array::is(New)) {
      ArrayData &Data = Array::get(New);
      if (Data.Operand && Data.Home == Self && Data.Index == Key) {
        storeInKernel(Self, Key, Data.Operand, &Data.Update, nullptr);
        return 0;
      }
    }
    storeInKernel(Self, Key, New, nullptr, nullptr);
    return 0;
  }

  NodeRef &To = toMemory(Self);
  Info Facts = To->Facts;
  Value From = toValue(New, Facts.Ty, To->Dev);
  Selection S;
  if (auto Mask = toMask(Key)) {
    From = apply({OpKind::Select}, {*Mask, From, To});
    S = parseKey(Py_Ellipsis, Facts, To->Dev);
  } else {
    S = parseKey(Key, Facts, To->Dev);
  }
  std::vector<NodeRef> In;
  std::vector<Info> InFacts;
  for (const Value &X : S.In) {
    In.push_back(X.Array);
    InFacts.push_back(X.getInfo());
  }
  Shape Out = infer(S.What, InFacts).Dims;
  infer({OpKind::Broadcast, 0, {Out.begin(), Out.end()}}, {From.getInfo()});
  // A number needs no memory of its own.
  if (!From.Array->Dev)
    From.Array->Dev = To->Dev;
  assign(To, S.What, In, From.Array);
  return 0;
}

//===----------------------------------------------------------------------===//
// Operators
//===----------------------------------------------------------------------===//

/// Return whether \p O can be an operand next to an array.
static bool isOperand(PyObject *O) {
  return Array::is(O) || isNumber(O) || PyList_Check(O) ||
         PyObject_CheckBuffer(O);
}

/// Return A + X for a Size A and a number X, or null.
static Ref addToSize(Arith Kind, PyObject *A, PyObject *B) {
  if (Kind != Arith(BinaryOp::Add) && Kind != Arith(BinaryOp::Sub))
    return nullptr;
  auto IsSize = [](PyObject *O) { return Array::is(O) && getValue(O).Size; };
  if (IsSize(A) && PyLong_CheckExact(B)) {
    int64_t N = toSize(B);
    return fromSize(getValue(A).Size + (Kind == Arith(BinaryOp::Add) ? N : -N));
  }
  if (IsSize(B) && PyLong_CheckExact(A) && Kind == Arith(BinaryOp::Add))
    return fromSize(getValue(B).Size + toSize(A));
  return nullptr;
}

template <int Kind> static Ref binaryOperator(PyObject *A, PyObject *B) {
  if (!isOperand(A) || !isOperand(B))
    return Ref::share(Py_NotImplemented);
  if (Ref Sum = addToSize(Arith(Kind), A, B))
    return Sum;
  return wrap(compute(Arith(Kind), A, B));
}

template <int Kind>
static Ref powerOperator(PyObject *A, PyObject *B, PyObject *) {
  return binaryOperator<Kind>(A, B);
}

/// Return A += B, which only changes memory in a kernel. For an element it does
/// so when the result is stored again.
template <BinaryOp Code>
static Ref updateOperator(PyObject *Self, PyObject *B) {
  constexpr bool IsSub = Code == BinaryOp::Sub;
  if (!isOperand(B))
    return Ref::share(Py_NotImplemented);
  ArrayData &Data = Array::get(Self);
  BinaryOp Update = IsSub ? BinaryOp::Add : Code;
  auto GetOperand = [&] {
    if (!IsSub)
      return Ref::share(B);
    Value V = toValue(B, Data.V.getInfo().Ty, nullptr);
    return wrap(apply({OpKind::Unary, int(UnaryOp::Neg)}, {V}));
  };
  if (Data.V.Memory != NoMemory && Trace::Current) {
    Ref Operand = GetOperand();
    storeInKernel(Self, Py_Ellipsis, Operand, &Update, nullptr);
    return Ref::share(Self);
  }
  if (Data.Home && !Data.Operand && Trace::Current) {
    // The new value may depend on axes that the update adds up.
    ArrayData Out = Data;
    Out.V = compute(Arith(Code), Self, B);
    Out.Operand = GetOperand();
    Out.Update = Update;
    return Array::create(std::move(Out));
  }
  return binaryOperator<int(Code)>(Self, B);
}

template <UnaryOp Code> static Ref unaryOperator(PyObject *A) {
  return wrap(apply({OpKind::Unary, int(Code)}, {getValue(A)}));
}

static Ref compare(PyObject *A, PyObject *B, int Kind) {
  if (!isOperand(B))
    return Ref::share(Py_NotImplemented);
  static constexpr Arith Kinds[] = {Arith(BinaryOp::Lt), Arith(BinaryOp::Le),
                                    Arith(BinaryOp::Eq), Arith(BinaryOp::Ne),
                                    Arith::Gt,           Arith::Ge};
  return wrap(compute(Kinds[Kind], A, B));
}

//===----------------------------------------------------------------------===//
// Elements for Python
//===----------------------------------------------------------------------===//

/// Return the type with which Python reads elements of \p Ty, and its format.
static std::pair<ElementType, const char *> getHostType(ElementType Ty) {
  if (Ty == yo::Bool)
    return {yo::U8, "?"};
  if (Ty.isPosition())
    return {yo::I64, "q"};
  unsigned Width = Ty.getWidth();
  if (Ty.isFloat())
    return Ty == yo::F16                 ? std::pair(Ty, "e")
           : Ty == yo::F64 || Width > 64 ? std::pair(yo::F64, "d")
                                         : std::pair(yo::F32, "f");
  bool S = Ty.isSigned();
  auto Get = [&](unsigned Bits, const char *Signed, const char *Unsigned) {
    return std::pair(S ? yo::getSigned(Bits) : yo::getUnsigned(Bits),
                     S ? Signed : Unsigned);
  };
  return Width <= 8    ? Get(8, "b", "B")
         : Width <= 16 ? Get(16, "h", "H")
         : Width <= 32 ? Get(32, "i", "I")
                       : Get(64, "q", "Q");
}

namespace {

/// What a buffer for Python needs as long as it exists.
struct HostView {
  NodeRef Array;
  std::vector<char> Copy;
  Py_ssize_t Sizes[yo::MaxRank], Strides[yo::MaxRank];
};

} // namespace

static int getBuffer(PyObject *Self, Py_buffer *Out, int Flags) {
  Out->obj = nullptr;
  if (Flags & PyBUF_WRITABLE)
    fail(PyExc_BufferError, "the elements of an array can only be read");
  NodeRef N = toMemory(Self);
  auto [Ty, Format] = getHostType(N->Facts.Ty);
  if (N->Facts.Ty != Ty) {
    N = cast(N, Ty).Array;
    evaluate(*N);
  }

  auto View = std::make_unique<HostView>();
  yo::Buffer Data = N->Memory->Data;
  Out->buf = Data.getData();
  if (!Out->buf) {
    View->Copy.resize(Data.getSize());
    if (!Data.read(View->Copy.data()))
      failWithLastError();
    Out->buf = View->Copy.data();
  }
  const Shape &Dims = N->Facts.Dims;
  Out->len = Py_ssize_t(Data.getSize());
  Out->itemsize = Py_ssize_t(Ty.getWidth() / 8);
  Out->readonly = 1;
  Out->ndim = int(Dims.Rank);
  Out->format = Flags & PyBUF_FORMAT ? const_cast<char *>(Format) : nullptr;
  Py_ssize_t Stride = Out->itemsize;
  for (unsigned I = Dims.Rank; I--;) {
    View->Sizes[I] = Py_ssize_t(Dims[I]);
    View->Strides[I] = Stride;
    Stride *= View->Sizes[I];
  }
  Out->shape = Flags & PyBUF_ND ? View->Sizes : nullptr;
  Out->strides =
      (Flags & PyBUF_STRIDES) == PyBUF_STRIDES ? View->Strides : nullptr;
  Out->suboffsets = nullptr;
  View->Array = std::move(N);
  Out->internal = View.release();
  Out->obj = Py_NewRef(Self);
  return 0;
}

static void releaseBuffer(PyObject *, Py_buffer *View) {
  delete static_cast<HostView *>(View->internal);
}

static Ref toList(PyObject *Self) {
  Ref View = Ref::take(PyMemoryView_FromObject(Self));
  return Ref::take(PyObject_CallMethod(View, "tolist", nullptr));
}

static Ref getOnly(PyObject *Self) {
  NodeRef N = toMemory(Self);
  if (N->Facts.Dims.getNumElements() != 1)
    fail(PyExc_ValueError, "only an array with one element is a number");
  if (!N->Facts.Dims.Rank)
    return toList(Self);
  Ref Single = wrap(view(N, Shape()));
  return toList(Single);
}

static int isTrue(PyObject *Self) {
  if (Trace::Current)
    fail(PyExc_TypeError,
         "Python cannot decide with a value that only the kernel knows; use "
         "yo.where, yo.when or yo.loop(when=...)");
  return check(PyObject_IsTrue(getOnly(Self)));
}

static Ref toLong(PyObject *Self) {
  return Ref::take(PyNumber_Long(getOnly(Self)));
}
static Ref toFloat(PyObject *Self) {
  return Ref::take(PyNumber_Float(getOnly(Self)));
}

static Ref getText(PyObject *Self) {
  Value &V = getValue(Self);
  Info Facts = V.getInfo();
  Ref Dims = Ref::take(PyObject_GetAttrString(Self, "shape"));
  std::string Name = getName(Facts.Ty);
  if (!V.Array)
    return Ref::take(PyUnicode_FromFormat(
        "<%s of a kernel, %s, %U>", V.Size ? "length" : "value", Name.c_str(),
        V.Size ? Ref::take(PyUnicode_FromString("dynamic")).get()
               : Ref::take(PyObject_Str(Dims)).get()));
  constexpr int64_t MostElements = 1000;
  if (Facts.Dims.getNumElements() > MostElements)
    return Ref::take(
        PyUnicode_FromFormat("<array of %s, %S>", Name.c_str(), Dims.get()));
  return Ref::take(
      PyUnicode_FromFormat("array(%S, %s)", toList(Self).get(), Name.c_str()));
}

//===----------------------------------------------------------------------===//
// Properties and methods
//===----------------------------------------------------------------------===//

static Ref getDims(PyObject *Self, void *) {
  Shape Dims = getValue(Self).getInfo().Dims;
  Ref Out = Ref::take(PyTuple_New(Py_ssize_t(Dims.Rank)));
  for (unsigned I = 0; I < Dims.Rank; ++I)
    PyTuple_SET_ITEM(Out.get(), I, fromSize(Dims[I]).release());
  return Out;
}

static Ref getRank(PyObject *Self, void *) {
  return Ref::take(PyLong_FromLong(long(getValue(Self).getInfo().Dims.Rank)));
}
static Ref getType(PyObject *Self, void *) {
  return getDType(getValue(Self).getInfo().Ty);
}
static Ref getOwner(PyObject *Self, void *) {
  if (Trace *T = Trace::Current)
    return T->Dev;
  Ref Dev = getDevice({getValue(Self)});
  return Dev ? Dev : none();
}

static Ref evaluateArray(PyObject *Self) {
  toMemory(Self);
  return Ref::share(Self);
}

static Ref convertType(PyObject *Self, PyObject *Ty) {
  return wrap(cast(getValue(Self), toType(Ty)));
}

static Ref reinterpret(PyObject *Self, PyObject *Ty) {
  ElementType To = toType(Ty), From = getValue(Self).getInfo().Ty;
  if (To.getWidth() != From.getWidth())
    fail(PyExc_TypeError, "%s and %s have different widths",
         getName(From).c_str(), getName(To).c_str());
  return wrap(
      apply({OpKind::BitCast, 0, {int64_t(To.getRaw())}}, {getValue(Self)}));
}

static Ref reshape(PyObject *Self, PyObject *const *Args, Py_ssize_t Count) {
  Shape Dims;
  if (Count == 1) {
    Dims = toShape(Args[0]);
  } else {
    for (Py_ssize_t I = 0; I < Count; ++I)
      Dims.push(toSize(Args[I]));
  }
  Value &V = getValue(Self);
  Shape Old = V.getInfo().Dims;
  auto IsDynamic = [](const Shape &S) {
    return std::any_of(S.begin(), S.end(), yo::isDynamicSize);
  };
  if (!IsDynamic(Old) && !IsDynamic(Dims)) {
    int64_t All = Old.getNumElements(), Known = 1;
    int64_t *Open = nullptr;
    for (unsigned I = 0; I < Dims.Rank; ++I) {
      if (Dims[I] == -1 && !Open)
        Open = &Dims[I];
      else
        Known *= Dims[I];
    }
    if (Open && Known > 0)
      *Open = All / Known;
    if (Dims.getNumElements() != All)
      fail(PyExc_ValueError, "an array of %lld elements has no such shape",
           (long long)All);
  }
  if (Dims == Old)
    return Ref::share(Self);

  // Axes of length 1 come and go without any computation.
  Op What = {OpKind::Index};
  unsigned I = 0;
  bool IsSimple = true;
  for (int64_t N : Dims) {
    while (I < Old.Rank && Old[I] == 1 && N != 1) {
      What.Params.insert(What.Params.end(), {AtPosition, 0, 0, 0});
      ++I;
    }
    if (I < Old.Rank && Old[I] == N) {
      What.Params.insert(What.Params.end(), {AtSlice, 0, 1, N});
      ++I;
    } else if (N == 1) {
      What.Params.insert(What.Params.end(), {AtNew, 0, 0, 0});
    } else {
      IsSimple = false;
    }
  }
  for (; I < Old.Rank; ++I) {
    IsSimple &= Old[I] == 1;
    What.Params.insert(What.Params.end(), {AtPosition, 0, 0, 0});
  }
  if (!Trace::Current && (V.Array->Memory || !IsSimple))
    return wrap(view(toMemory(Self), Dims));
  if (IsSimple)
    return wrap(apply(std::move(What), {V}));
  if (IsDynamic(Old) || IsDynamic(Dims))
    fail(PyExc_ValueError, "axes of a dynamic length cannot be joined or cut");

  // In a kernel, each element computes where it comes from.
  Trace &T = *Trace::Current;
  yo::Kernel K = T.getKernel();
  std::vector<Tensor> Axes, At(Old.Rank);
  Tensor Place = K.getInt(yo::Index, 0);
  for (int64_t N : Dims) {
    Axes.push_back(K.createAxis(N));
    Place = Place * N + Axes.back();
  }
  for (unsigned D = Old.Rank; D--;) {
    At[D] = D ? Place % Old[D] : Place;
    Place = Place / Old[D];
  }
  Tensor From = T.toTensor(V);
  Tensor Out = bind(Old.Rank ? From.at(At) : From, Axes);
  if (!Out)
    failWithLastError();
  return wrap(Value(Out));
}

static Ref permute(PyObject *Self, PyObject *const *Args, Py_ssize_t Count) {
  Value &V = getValue(Self);
  int64_t Rank = V.getInfo().Dims.Rank;
  Op What = {OpKind::Permute};
  uint64_t Seen = 0;
  Shape Order;
  if (Count == 1)
    Order = toShape(Args[0]);
  else
    for (Py_ssize_t I = 0; I < Count; ++I)
      Order.push(toSize(Args[I]));
  for (int64_t N : Order) {
    N += N < 0 ? Rank : 0;
    if (N < 0 || N >= Rank || Seen >> N & 1)
      break;
    Seen |= uint64_t(1) << N;
    What.Params.push_back(N);
  }
  if (int64_t(What.Params.size()) != Rank || int64_t(Order.Rank) != Rank)
    fail(PyExc_ValueError, "permute() needs each axis once");
  if (std::is_sorted(What.Params.begin(), What.Params.end()))
    return Ref::share(Self);
  return wrap(apply(std::move(What), {V}));
}

static Ref extend(PyObject *Self, PyObject *Dims) {
  Shape Out = toShape(Dims);
  return wrap(apply({OpKind::Broadcast, 0, {Out.begin(), Out.end()}},
                    {getValue(Self)}));
}

/// Return the reduction or update with the name \p O.
static BinaryOp toReduction(PyObject *O) {
  static constexpr const char *Names[] = {"add", "mul", "min", "max",
                                          "and", "or",  "xor"};
  for (int I = 0; I < 7; ++I) {
    if (PyUnicode_Check(O) && PyUnicode_EqualToUTF8(O, Names[I]))
      return BinaryOp(I);
  }
  fail(PyExc_ValueError,
       "%R is none of 'add', 'mul', 'min', 'max', 'and', 'or' and 'xor'", O);
}

/// Combine all elements along some axes, or a value over axes of a kernel.
static Ref reduceArray(PyObject *Self, PyObject *const *Args, Py_ssize_t Count,
                       PyObject *Names) {
  static constexpr const char *Known[] = {"op", "axis", "keepdims"};
  PyObject *All[] = {nullptr, Py_None, Py_False};
  parseArguments("reduce", Known, 1, Args, Count, Names, All);
  BinaryOp Code = toReduction(All[0]);
  Value V = getValue(Self);
  if (Code == BinaryOp::Add || Code == BinaryOp::Mul)
    V = widen(V);
  Ref Axes = All[1] == Py_None || PyTuple_Check(All[1])
                 ? Ref::share(All[1])
                 : Ref::take(PyTuple_Pack(1, All[1]));
  Shape Dims = V.getInfo().Dims;
  uint64_t Mask = (uint64_t(1) << Dims.Rank) - 1;
  if (Axes != Py_None) {
    Mask = 0;
    std::vector<Tensor> Traced;
    for (Py_ssize_t I = 0; I < PyTuple_GET_SIZE(Axes.get()); ++I) {
      PyObject *Axis = PyTuple_GET_ITEM(Axes.get(), I);
      if (Array::is(Axis)) {
        Traced.push_back(Trace::get("an axis").toTensor(getValue(Axis)));
        continue;
      }
      int64_t N = toSize(Axis);
      N += N < 0 ? Dims.Rank : 0;
      if (N < 0 || N >= Dims.Rank)
        fail(PyExc_ValueError, "the array has no axis %R", Axis);
      Mask |= uint64_t(1) << N;
    }
    if (!Traced.empty()) {
      Trace &T = *Trace::Current;
      yo::Kernel K = T.getKernel();
      Tensor Out = reduce(Code, T.toTensor(V), Traced);
      if (!Out) {
        K.compile();
        failWithLastError();
      }
      return wrap(Value(Out));
    }
  }
  if (!Mask)
    return wrap(V);
  int Keep = check(PyObject_IsTrue(All[2]));
  return wrap(apply({OpKind::Reduce, int(Code), {int64_t(Mask), Keep}}, {V}));
}

//===----------------------------------------------------------------------===//
// Functions
//===----------------------------------------------------------------------===//

static constexpr struct {
  const char *Name;
  UnaryOp Code;
  bool TakesIntegers;
} UnaryFunctions[] = {{"abs", UnaryOp::Abs, true},
                      {"popcount", UnaryOp::PopCount, true},
                      {"clz", UnaryOp::Clz, true},
                      {"ctz", UnaryOp::Ctz, true},
                      {"sqrt", UnaryOp::Sqrt, false},
                      {"exp", UnaryOp::Exp, false},
                      {"log", UnaryOp::Log, false},
                      {"sin", UnaryOp::Sin, false},
                      {"cos", UnaryOp::Cos, false},
                      {"tanh", UnaryOp::Tanh, false},
                      {"floor", UnaryOp::Floor, false},
                      {"ceil", UnaryOp::Ceil, false},
                      {"round", UnaryOp::Round, false},
                      {"trunc", UnaryOp::Trunc, false},
                      {"rsqrt", UnaryOp::Rsqrt, false},
                      {"cbrt", UnaryOp::Cbrt, false},
                      {"exp2", UnaryOp::Exp2, false},
                      {"expm1", UnaryOp::Expm1, false},
                      {"log2", UnaryOp::Log2, false},
                      {"log10", UnaryOp::Log10, false},
                      {"log1p", UnaryOp::Log1p, false},
                      {"tan", UnaryOp::Tan, false},
                      {"asin", UnaryOp::Asin, false},
                      {"acos", UnaryOp::Acos, false},
                      {"atan", UnaryOp::Atan, false},
                      {"sinh", UnaryOp::Sinh, false},
                      {"cosh", UnaryOp::Cosh, false},
                      {"asinh", UnaryOp::Asinh, false},
                      {"acosh", UnaryOp::Acosh, false},
                      {"atanh", UnaryOp::Atanh, false},
                      {"erf", UnaryOp::Erf, false},
                      {"erfc", UnaryOp::Erfc, false},
                      {"isnan", UnaryOp::IsNaN, false},
                      {"isinf", UnaryOp::IsInf, false},
                      {"isfinite", UnaryOp::IsFinite, false}};

static constexpr std::pair<const char *, BinaryOp> BinaryFunctions[] = {
    {"min", BinaryOp::Min},     {"max", BinaryOp::Max},
    {"atan2", BinaryOp::Atan2}, {"copysign", BinaryOp::CopySign},
    {"mulhi", BinaryOp::MulHi}, {"quot", BinaryOp::Div},
    {"rem", BinaryOp::Rem}};

/// The functions of the tables get their number as the object.
static Ref callUnary(PyObject *Number, PyObject *X) {
  const auto &F = UnaryFunctions[PyLong_AsLong(Number)];
  Value V = toValue(X);
  return wrap(
      apply({OpKind::Unary, int(F.Code)}, {F.TakesIntegers ? V : toReal(V)}));
}

static Ref callBinary(PyObject *Number, PyObject *const *Args,
                      Py_ssize_t Count) {
  const auto &[Name, Code] = BinaryFunctions[PyLong_AsLong(Number)];
  if (Count != 2)
    fail(PyExc_TypeError, "%s() takes 2 arguments, not %zd", Name, Count);
  return wrap(compute(Arith(Code), Args[0], Args[1]));
}

static Ref selectElements(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  if (Count != 3)
    fail(PyExc_TypeError, "where() takes 3 arguments, not %zd", Count);
  Ref Dev;
  for (int I = 0; I < 3 && !Dev; ++I) {
    if (Array::is(Args[I]))
      Dev = getDevice({getValue(Args[I])});
  }
  Value If = toValue(Args[0], Dev);
  if (If.getInfo().Ty != yo::Bool)
    fail(PyExc_TypeError, "a condition has the type u1; use a comparison");
  std::vector<Value> In = toOperands({Args[1], Args[2]});
  return wrap(apply({OpKind::Select}, {If, In[0], In[1]}));
}

static Ref fuse(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  if (Count != 3)
    fail(PyExc_TypeError, "fma() takes 3 arguments, not %zd", Count);
  std::vector<Value> In = toOperands({Args[0], Args[1], Args[2]});
  for (Value &V : In)
    V = toReal(V);
  return wrap(apply({OpKind::Fma}, std::move(In)));
}

/// Return the numbers from 0 to a length, on a device or where an array is.
static Ref createCount(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  if (Count != 2)
    fail(PyExc_TypeError, "count() takes 2 arguments, not %zd", Count);
  int64_t N = toSize(Args[0]);
  if (N < 1 && !yo::isDynamicSize(N))
    fail(PyExc_ValueError, "an array has at least one element");
  Value V = apply({OpKind::Count, 0, {N}}, {});
  if (V.Array)
    V.Array->Dev = Array::is(Args[1]) ? getDevice({getValue(Args[1])})
                                      : Ref::share(Args[1]);
  return wrap(V);
}

static Ref isInKernel(PyObject *) {
  return Ref::share(Trace::Current ? Py_True : Py_False);
}

/// Return the type of an operation on all \p Args.
static Ref getCommonType(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  ElementType Ty;
  for (Py_ssize_t I = 0; I < Count; ++I) {
    ElementType Next = toValue(Args[I]).getInfo().Ty;
    Ty = I ? promote(Ty, Next) : Next;
  }
  return getDType(Ty);
}

static Ref createConstant(PyObject *, PyObject *Data) {
  Trace::get("constant()");
  return wrap(toValue(Data));
}

/// Return the element \p V of a tensor over some axes.
static Ref bindAxes(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  Trace &T = Trace::get("bind()");
  std::vector<Tensor> In;
  for (Py_ssize_t I = 0; I < Count; ++I)
    In.push_back(T.toTensor(toValue(Args[I])));
  if (In.empty())
    fail(PyExc_TypeError, "bind() needs a value");
  yo::Kernel K = T.getKernel();
  Tensor Out = bind(In[0], {In.data() + 1, In.size() - 1});
  if (!Out) {
    K.compile();
    failWithLastError();
  }
  return wrap(Value(Out));
}

/// Store to elements, or combine them with an operation unless it is None.
static Ref updateElements(PyObject *, PyObject *const *Args, Py_ssize_t Count,
                          PyObject *Names) {
  static constexpr const char *Known[] = {"op", "place", "value", "where"};
  PyObject *All[] = {nullptr, nullptr, nullptr, Py_None};
  parseArguments("update", Known, 3, Args, Count, Names, All);
  Trace::get("update()");
  PyObject *Place = All[1];
  if (!Array::is(Place) ||
      (!Array::get(Place).Home && getValue(Place).Memory == NoMemory))
    fail(PyExc_TypeError, "the place is an element of memory, such as y[i]");
  ArrayData &Data = Array::get(Place);
  std::optional<BinaryOp> Code;
  if (All[0] != Py_None)
    Code = toReduction(All[0]);
  storeInKernel(Data.Home ? Data.Home.get() : Place,
                Data.Home ? Data.Index.get() : Py_Ellipsis, All[2],
                Code ? &*Code : nullptr, All[3] == Py_None ? nullptr : All[3]);
  return none();
}

/// Add a function of a table to \p Module.
static void addFunction(PyObject *Module, PyMethodDef *Def, long Number) {
  Ref Self = Ref::take(PyLong_FromLong(Number));
  Ref Function = Ref::take(PyCFunction_New(Def, Self));
  check(PyModule_AddObjectRef(Module, Def->ml_name, Function));
}

void yothon::addArray(PyObject *Module) {
  static PyGetSetDef Properties[] = {
      {"shape", Guarded<getDims>, nullptr, "The lengths of all axes.", nullptr},
      {"ndim", Guarded<getRank>, nullptr, "The number of axes.", nullptr},
      {"dtype", Guarded<getType>, nullptr, "The type of the elements.",
       nullptr},
      {"device", Guarded<getOwner>, nullptr, "The device.", nullptr},
      {}};
  static PyMethodDef Methods[] = {
      method<evaluateArray>("eval", "Compute the elements now."),
      method<toList>("tolist", "Return the elements as nested lists."),
      method<getOnly>("item", "Return the only element as a number."),
      method<convertType>("astype", "Convert the elements to a type."),
      method<reinterpret>("bitcast", "Return the same bits as another type."),
      method<reshape>("reshape", "Return the elements in another shape."),
      method<permute>("permute", "Return the axes in another order."),
      method<extend>("broadcast_to", "Repeat axes of length 1."),
      method<reduceArray>("reduce", "Combine the elements along axes."),
      {}};
#define YO_OPERATOR(SLOT, KIND)                                                \
  {Py_nb_##SLOT, slot<binaryOperator<int(KIND)>>()}
#define YO_UPDATE(SLOT, KIND)                                                  \
  {                                                                            \
    Py_nb_inplace_##SLOT, slot<updateOperator<BinaryOp::KIND>>()               \
  }
  static PyType_Slot Slots[] = {
      {Py_tp_doc, const_cast<char *>("An array on a device, or a value of a "
                                     "kernel that is being built.")},
      {Py_tp_dealloc, reinterpret_cast<void *>(Array::free)},
      {Py_tp_repr, slot<getText>()},
      {Py_tp_getset, Properties},
      {Py_tp_methods, Methods},
      {Py_tp_hash, reinterpret_cast<void *>(PyObject_GenericHash)},
      {Py_tp_richcompare, slot<compare>()},
      {Py_mp_subscript, slot<getItem>()},
      {Py_mp_ass_subscript, slot<setItem>()},
      {Py_bf_getbuffer, slot<getBuffer>()},
      {Py_bf_releasebuffer, reinterpret_cast<void *>(releaseBuffer)},
      {Py_nb_bool, slot<isTrue>()},
      {Py_nb_int, slot<toLong>()},
      {Py_nb_float, slot<toFloat>()},
      {Py_nb_negative, slot<unaryOperator<UnaryOp::Neg>>()},
      {Py_nb_invert, slot<unaryOperator<UnaryOp::Not>>()},
      {Py_nb_absolute, slot<unaryOperator<UnaryOp::Abs>>()},
      YO_OPERATOR(add, BinaryOp::Add),
      YO_OPERATOR(subtract, BinaryOp::Sub),
      YO_OPERATOR(multiply, BinaryOp::Mul),
      YO_OPERATOR(and, BinaryOp::And),
      YO_OPERATOR(or, BinaryOp::Or),
      YO_OPERATOR(xor, BinaryOp::Xor),
      YO_OPERATOR(lshift, BinaryOp::Shl),
      YO_OPERATOR(rshift, BinaryOp::Shr),
      YO_OPERATOR(true_divide, Arith::Div),
      YO_OPERATOR(floor_divide, Arith::FloorDiv),
      YO_OPERATOR(remainder, Arith::Mod),
      YO_OPERATOR(matrix_multiply, Arith::Product),
      {Py_nb_power, slot<powerOperator<int(Arith::Pow)>>()},
      YO_UPDATE(add, Add),
      YO_UPDATE(subtract, Sub),
      YO_UPDATE(multiply, Mul),
      YO_UPDATE(and, And),
      YO_UPDATE(or, Or),
      YO_UPDATE(xor, Xor),
      {0, nullptr}};
#undef YO_OPERATOR
#undef YO_UPDATE
  Array::define(Module, "yothon.Array", Slots);

  static std::vector<PyMethodDef> Tables;
  Tables.reserve(std::size(UnaryFunctions) + std::size(BinaryFunctions));
  for (size_t I = 0; I < std::size(UnaryFunctions); ++I) {
    Tables.push_back(method<callUnary>(UnaryFunctions[I].Name, nullptr));
    addFunction(Module, &Tables.back(), long(I));
  }
  for (size_t I = 0; I < std::size(BinaryFunctions); ++I) {
    Tables.push_back(method<callBinary>(BinaryFunctions[I].first, nullptr));
    addFunction(Module, &Tables.back(), long(I));
  }
  static PyMethodDef Functions[] = {
      method<selectElements>(
          "where", "Return elements of the second array where the first is "
                   "true, and of the third elsewhere."),
      method<fuse>("fma", "Return a * b + c, rounded once."),
      method<createCount>("_count", nullptr),
      method<isInKernel>("in_kernel", "Whether a kernel is being built."),
      method<getCommonType>("_common_type", nullptr),
      method<createConstant>("constant", "Return numbers, lists or a buffer as "
                                         "a value of the kernel."),
      method<bindAxes>("bind", "Return the tensor with an element for each "
                               "index of the axes."),
      method<updateElements>("update", "Combine elements of memory with "
                                       "values."),
      {}};
  check(PyModule_AddFunctions(Module, Functions));
}
