//===- Array.cpp - Arrays and values of kernels ---------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// This has what runs often: operators, keys and buffers. The other methods are
// written in Python, with apply().
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include <bit>
#include <cmath>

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
// Operands
//===----------------------------------------------------------------------===//

ElementType yothon::getNumberType(PyObject *O, ElementType Other) {
  const bool IsKnown = Other != ElementType();
  if (PyFloat_Check(O))
    return Other.isFloat() ? Other : yo::F32;
  if (PyBool_Check(O))
    return IsKnown ? Other : yo::Bool;
  if (IsKnown && Other != yo::Bool)
    return Other;
  int Overflow;
  long long N = PyLong_AsLongLongAndOverflow(O, &Overflow);
  return Overflow || N != int32_t(N) ? yo::I64 : yo::I32;
}

Value yothon::createNumber(PyObject *O, ElementType Ty) {
  Op What = {OpKind::Number, Ty.isFloat(), {}};
  if (PyFloat_Check(O) || Ty.isFloat()) {
    double X = PyFloat_AsDouble(O);
    if (PyErr_Occurred())
      throw Failure();
    if (!Ty.isFloat() && !std::isfinite(X))
      fail(PyExc_ValueError, "%R is no integer", O);
    What.Params = {Ty.isFloat() ? std::bit_cast<int64_t>(X) : int64_t(X)};
  } else {
    What.Params = {int64_t(PyLong_AsUnsignedLongLongMask(O))};
  }
  return createNumber(std::move(What), Ty);
}

Value yothon::toValue(PyObject *O, PyObject *Dev) {
  if (Array::is(O))
    return getValue(O);
  if (isNumber(O))
    return createNumber(O, getNumberType(O));
  return fromData(O, Dev);
}

Value yothon::cast(const Value &V, ElementType Ty) {
  if (V.getInfo().Ty == Ty)
    return V;
  return apply({OpKind::Cast, 0, {int64_t(Ty.getRaw())}}, {V});
}

Value yothon::toValue(PyObject *O, ElementType Ty, PyObject *Dev) {
  if (isNumber(O) && (Ty.isFloat() || !PyFloat_Check(O)))
    return createNumber(O, Ty);
  Value V = toValue(O, Dev);
  if (V.getInfo().Ty.isFloat() && !Ty.isFloat())
    fail(PyExc_TypeError, "a %s is not stored as %s on its own; use astype()",
         getName(V.getInfo().Ty).c_str(), getName(Ty).c_str());
  return cast(V, Ty);
}

std::vector<Value> yothon::toOperands(yo::ListRef<PyObject *> In) {
  std::vector<Value> Out(In.size());
  Ref Dev;
  for (PyObject *O : In) {
    if (Array::is(O) && !Dev)
      Dev = getDevice({getValue(O)});
  }
  ElementType Ty;
  for (size_t I = 0; I < In.size(); ++I) {
    if (isNumber(In[I]))
      continue;
    Out[I] = toValue(In[I], Dev);
    ElementType Next = Out[I].getInfo().Ty;
    Ty = Ty == ElementType() ? Next : promote(Ty, Next);
  }
  for (PyObject *O : In) {
    if (isNumber(O))
      Ty = getNumberType(O, Ty);
  }
  for (size_t I = 0; I < In.size(); ++I)
    Out[I] = isNumber(In[I]) ? createNumber(In[I], Ty) : cast(Out[I], Ty);
  return Out;
}

int64_t yothon::toSize(PyObject *O) {
  if (Array::is(O) && getValue(O).Size)
    return getValue(O).Size;
  if (!PyIndex_Check(O))
    fail(PyExc_TypeError, "%R is not a length", O);
  long long N = PyLong_AsLongLong(Ref::take(PyNumber_Index(O)));
  if (N == -1 && PyErr_Occurred())
    throw Failure();
  return N;
}

/// Return the lengths or other numbers in \p O, which may be a single one.
static std::vector<int64_t> toNumbers(PyObject *O) {
  if (PyIndex_Check(O) || Array::is(O))
    return {toSize(O)};
  std::vector<int64_t> Out;
  Ref List = Ref::take(PySequence_Fast(O, "a shape is a length or a sequence"));
  for (Py_ssize_t I = 0; I < PySequence_Fast_GET_SIZE(List.get()); ++I)
    Out.push_back(toSize(PySequence_Fast_GET_ITEM(List.get(), I)));
  return Out;
}

Shape yothon::toShape(PyObject *O) { return Shape(toNumbers(O)); }

Ref yothon::fromSize(int64_t N) {
  if (!yo::isDynamicSize(N))
    return Ref::take(PyLong_FromLongLong(N));
  Value V;
  V.Size = N;
  return wrap(V);
}

//===----------------------------------------------------------------------===//
// Keys
//===----------------------------------------------------------------------===//

/// A key such as a[2, 1:5, None, i], as an operation and its other inputs.
struct Selection {
  Op What = {OpKind::Index};
  std::vector<Value> In;

  void add(IndexItem Kind, int64_t A = 0, int64_t B = 0, int64_t C = 0) {
    What.Params.insert(What.Params.end(), {Kind, A, B, C});
  }

  /// Add the position or slice \p Kind that begins at \p Start. The first
  /// position is special, and a kernel knows all of them.
  void addAt(IndexItem Kind, int64_t Start, int64_t Step = 0,
             int64_t Count = 0) {
    if (!Start || Trace::Current)
      return add(Kind, Start, Step, Count);
    add(Kind == AtSlice ? AtSliceFrom : AtArray, int64_t(In.size()), Step,
        Count);
    In.push_back(
        createNumber({OpKind::Number, PositionNumber, {Start}}, yo::Index));
  }
};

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
    return S.addAt(AtSlice, Start, Step, Count);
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
  S.add(AtSlice, Start, 1, Stop - Start);
}

/// Return what \p Key selects from an array with the shape \p Dims.
static Selection parseKey(PyObject *Key, const Shape &Dims, PyObject *Dev) {
  Ref Items =
      PyTuple_Check(Key) ? Ref::share(Key) : Ref::take(PyTuple_Pack(1, Key));
  yo::ListRef<PyObject *> List(&PyTuple_GET_ITEM(Items.get(), 0),
                               size_t(PyTuple_GET_SIZE(Items.get())));
  auto Used = unsigned(std::count_if(List.begin(), List.end(), [](auto *O) {
    return O != Py_None && O != Py_Ellipsis;
  }));
  if (Used > Dims.Rank)
    fail(PyExc_IndexError, "%u positions for an array with %u axes", Used,
         Dims.Rank);

  Selection S;
  unsigned Axis = 0;
  bool HasRest = false;
  auto AddRest = [&] {
    for (unsigned N = HasRest ? 0 : Dims.Rank - Used; N; --N)
      S.add(AtSlice, 0, 1, Dims[Axis++]);
    HasRest = true;
  };
  for (PyObject *Item : List) {
    if (Item == Py_None) {
      S.add(AtNew);
    } else if (Item == Py_Ellipsis) {
      if (HasRest)
        fail(PyExc_IndexError, "a key has at most one ...");
      AddRest();
    } else if (PySlice_Check(Item)) {
      addSlice(S, Item, Dims[Axis++]);
    } else if (PyLong_Check(Item)) {
      int64_t N = toSize(Item), Size = Dims[Axis++];
      if (!yo::isDynamicSize(Size)) {
        if (N < -Size || N >= Size)
          fail(PyExc_IndexError,
               "position %lld is outside of axis %u, which has the length %lld",
               (long long)N, Axis - 1, (long long)Size);
        N += N < 0 ? Size : 0;
      }
      S.addAt(AtPosition, N);
    } else {
      Value V = toValue(Item, Dev);
      ElementType Ty = V.getInfo().Ty;
      if (Ty == yo::Bool || !(Ty.isInteger() || Ty.isPosition()))
        fail(PyExc_IndexError, "a position is an integer, not %s",
             getName(Ty).c_str());
      S.add(AtArray, int64_t(S.In.size()));
      S.In.push_back(cast(V, yo::Index));
      ++Axis;
    }
  }
  AddRest();
  return S;
}

static Ref getItem(PyObject *Self, PyObject *Key) {
  Value &V = getValue(Self);
  if (Array::is(Key) && getValue(Key).getInfo().Ty == yo::Bool)
    fail(PyExc_IndexError, "the number of elements would only be known later; "
                           "use where()");
  Selection S = parseKey(Key, V.getInfo().Dims, getDevice({V}));
  // The number of an input is its place among all of them.
  for (size_t I = 0; I < S.What.Params.size(); I += 4) {
    int64_t Kind = S.What.Params[I];
    S.What.Params[I + 1] += Kind == AtArray || Kind == AtSliceFrom;
  }
  S.In.insert(S.In.begin(), V);
  Ref Out = wrap(apply(std::move(S.What), std::move(S.In)));
  if (V.Memory != NoMemory) {
    Array::get(Out).Home = Ref::share(Self);
    Array::get(Out).Index = Ref::share(Key);
  }
  return Out;
}

/// Store \p New to the elements \p Key of \p Self, or combine them with \p
/// Update, only where \p Mask is true if there is one.
static void storeItem(PyObject *Self, PyObject *Key, PyObject *New,
                      const BinaryOp *Update = nullptr,
                      PyObject *Mask = nullptr) {
  Trace *T = Trace::Current;
  Value &To = getValue(Self);
  T ? T->setWritten(To) : void(toMemory(Self));
  Info Facts = To.getInfo();
  Ref Dev = getDevice({To});

  if (Array::is(Key) && getValue(Key).getInfo().Ty == yo::Bool) {
    Mask = Key;
    Key = Py_Ellipsis;
  }
  Selection S = parseKey(Key, Facts.Dims, Dev);
  Value From = toValue(New, Facts.Ty, Dev), If;
  std::vector<Info> InFacts;
  for (const Value &X : S.In)
    InFacts.push_back(X.getInfo());
  Info Out = infer(S.What, InFacts);
  Out.Ty = Facts.Ty;
  // Check that the shapes fit.
  Op Extend = {OpKind::Broadcast, 0, {Out.Dims.begin(), Out.Dims.end()}};
  infer(Extend, {From.getInfo()});
  if (Mask) {
    If = toValue(Mask);
    infer(Extend, {If.getInfo()});
  }

  if (T) {
    std::vector<Tensor> In;
    for (const Value &X : S.In)
      In.push_back(T->toTensor(X));
    Tensor Values = T->toTensor(From);
    Tensor Where = Mask ? T->toTensor(If) : Tensor();
    return emitStore(T->getKernel(), To.Traced, S.What, In, Out, Values, Update,
                     Where);
  }
  if (Mask)
    From = apply({OpKind::Select}, {If, From, To});
  // A number needs no memory of its own.
  if (!From.Array->Dev)
    From.Array->Dev = Dev;
  std::vector<NodeRef> In;
  for (const Value &X : S.In)
    In.push_back(X.Array);
  assign(To.Array, S.What, In, From.Array);
}

static int setItem(PyObject *Self, PyObject *Key, PyObject *New) {
  if (!New)
    fail(PyExc_TypeError, "elements cannot be deleted");
  if (Trace::Current && Array::is(New)) {
    ArrayData &Data = Array::get(New);
    if (Data.Operand && Data.Home == Self && Data.Index == Key) {
      storeItem(Self, Key, Data.Operand, &Data.Update);
      return 0;
    }
  }
  storeItem(Self, Key, New);
  return 0;
}

/// Store to an element of memory, or combine it with an operation unless its
/// number is negative.
static Ref update(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [Number, Place, New, Mask] = take<4>(Args, Count);
  Trace::get();
  if (!Array::is(Place) ||
      (!Array::get(Place).Home && getValue(Place).Memory == NoMemory))
    fail(PyExc_TypeError, "the place is an element of memory, such as y[i]");
  ArrayData &Data = Array::get(Place);
  auto Code = BinaryOp(toSize(Number));
  storeItem(Data.Home ? Data.Home.get() : Place,
            Data.Home ? Data.Index.get() : Py_Ellipsis, New,
            int(Code) < 0 ? nullptr : &Code, Mask == Py_None ? nullptr : Mask);
  return none();
}

//===----------------------------------------------------------------------===//
// Operators
//===----------------------------------------------------------------------===//

/// Return whether \p O can be an operand next to an array.
static bool isOperand(PyObject *O) {
  return Array::is(O) || isNumber(O) || PyList_Check(O) ||
         PyObject_CheckBuffer(O);
}

static Value toReal(const Value &V) {
  return V.getInfo().Ty.isFloat() ? V : cast(V, yo::F32);
}

/// Return A + B if one of them is the length of a dynamic axis, or null.
static Ref addToSize(BinaryOp Code, PyObject *A, PyObject *B) {
  auto IsSize = [](PyObject *O) { return Array::is(O) && getValue(O).Size; };
  if (Code == BinaryOp::Add && IsSize(B))
    std::swap(A, B);
  if ((Code != BinaryOp::Add && Code != BinaryOp::Sub) || !IsSize(A) ||
      !PyLong_CheckExact(B))
    return nullptr;
  int64_t N = toSize(B);
  return fromSize(getValue(A).Size + (Code == BinaryOp::Add ? N : -N));
}

template <BinaryOp Code> static Ref binaryOperator(PyObject *A, PyObject *B) {
  if (!isOperand(A) || !isOperand(B))
    return Ref::share(Py_NotImplemented);
  if (Ref Sum = addToSize(Code, A, B))
    return Sum;
  std::vector<Value> In = toOperands({A, B});
  // As in Python, a quotient has a fraction.
  if (Code == BinaryOp::Div)
    In = {toReal(In[0]), toReal(In[1])};
  return wrap(apply({OpKind::Binary, int(Code)}, std::move(In)));
}

/// Return A += B, which only changes memory in a kernel. For an element it does
/// so when the result is stored again.
template <BinaryOp Code>
static Ref updateOperator(PyObject *Self, PyObject *B) {
  if (!isOperand(B))
    return Ref::share(Py_NotImplemented);
  ArrayData &Data = Array::get(Self);
  const bool IsMemory = Data.V.Memory != NoMemory;
  if (!Trace::Current || !(IsMemory || (Data.Home && !Data.Operand)))
    return binaryOperator<Code>(Self, B);

  Ref Operand = Ref::share(B);
  BinaryOp Update = Code;
  if (Code == BinaryOp::Sub) {
    Update = BinaryOp::Add;
    Operand = wrap(apply({OpKind::Unary, int(UnaryOp::Neg)},
                         {toValue(B, Data.V.getInfo().Ty, nullptr)}));
  }
  if (IsMemory) {
    storeItem(Self, Py_Ellipsis, Operand, &Update);
    return Ref::share(Self);
  }
  // The new value may depend on axes that the update adds up.
  Ref Out = binaryOperator<Code>(Self, B);
  Array::get(Out) = {getValue(Out), Data.Home, Data.Index, Operand, Update};
  return Out;
}

template <UnaryOp Code> static Ref unaryOperator(PyObject *A) {
  return wrap(apply({OpKind::Unary, int(Code)}, {getValue(A)}));
}

static Ref compare(PyObject *A, PyObject *B, int Kind) {
  switch (Kind) {
  case Py_LT:
    return binaryOperator<BinaryOp::Lt>(A, B);
  case Py_LE:
    return binaryOperator<BinaryOp::Le>(A, B);
  case Py_EQ:
    return binaryOperator<BinaryOp::Eq>(A, B);
  case Py_NE:
    return binaryOperator<BinaryOp::Ne>(A, B);
  case Py_GT:
    return binaryOperator<BinaryOp::Lt>(B, A);
  default:
    return binaryOperator<BinaryOp::Le>(B, A);
  }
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
  if (Ty == yo::F16)
    return {Ty, "e"};
  if (Ty.isFloat())
    return Width >= 64 ? std::pair(yo::F64, "d") : std::pair(yo::F32, "f");
  static constexpr const char *Formats[] = {"b", "B", "h", "H",
                                            "i", "I", "q", "Q"};
  unsigned Bits = std::clamp(std::bit_ceil(Width), 8u, 64u);
  return {Ty.isSigned() ? yo::getSigned(Bits) : yo::getUnsigned(Bits),
          Formats[2 * std::countr_zero(Bits / 8) + Ty.isUnsigned()]};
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
  N = cast(N, Ty).Array;
  evaluate(*N);

  auto View = std::make_unique<HostView>();
  yo::Buffer Data = N->Memory->Data;
  void *Bytes = Data.getData();
  if (!Bytes) {
    View->Copy.resize(Data.getSize());
    Bytes = View->Copy.data();
    if (!Data.read(Bytes))
      failWithLastError();
  }
  const Shape &Dims = N->Facts.Dims;
  const Py_ssize_t Size = Ty.getWidth() / 8;
  Py_ssize_t Stride = Size;
  for (unsigned I = Dims.Rank; I--;) {
    View->Sizes[I] = Py_ssize_t(Dims[I]);
    View->Strides[I] = Stride;
    Stride *= View->Sizes[I];
  }
  const bool HasStrides = (Flags & PyBUF_STRIDES) == PyBUF_STRIDES;
  *Out = {.buf = Bytes,
          .obj = Py_NewRef(Self),
          .len = Stride,
          .itemsize = Size,
          .readonly = 1,
          .ndim = int(Dims.Rank),
          .format = Flags & PyBUF_FORMAT ? const_cast<char *>(Format) : nullptr,
          .shape = Flags & PyBUF_ND ? View->Sizes : nullptr,
          .strides = HasStrides ? View->Strides : nullptr,
          .suboffsets = nullptr,
          .internal = View.get()};
  View->Array = std::move(N);
  View.release();
  return 0;
}

static void releaseBuffer(PyObject *, Py_buffer *View) {
  delete static_cast<HostView *>(View->internal);
}

//===----------------------------------------------------------------------===//
// Properties and methods
//===----------------------------------------------------------------------===//

static Ref getDims(PyObject *Self, void *) {
  Shape Dims = getValue(Self).getInfo().Dims;
  return createTuple(Dims.Rank, [&](size_t I) { return fromSize(Dims[I]); });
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

//===----------------------------------------------------------------------===//
// Bytes
//===----------------------------------------------------------------------===//

/// Return the memory of an array, which no other array uses, for a write.
static yo::Buffer toOwnMemory(PyObject *Self) {
  NodeRef &N = toMemory(Self);
  makeUnique(N);
  return N->Memory->Data;
}

/// Call \p Copy with the bytes of the buffer \p O.
template <typename FnTy>
static Ref withBytes(PyObject *O, int Flags, FnTy Copy) {
  Py_buffer View;
  check(PyObject_GetBuffer(O, &View, Flags));
  bool IsDone = Copy(View.buf, size_t(View.len));
  PyBuffer_Release(&View);
  if (!IsDone)
    failWithLastError();
  return none();
}

static Ref readBytes(PyObject *Self, PyObject *const *Args, Py_ssize_t Count) {
  auto [To, Offset] = take<2>(Args, Count);
  yo::Buffer Data = toMemory(Self)->Memory->Data;
  return withBytes(To, PyBUF_CONTIG,
                   [&, At = size_t(toSize(Offset))](void *Bytes, size_t Size) {
                     return Data.read(Bytes, At, Size);
                   });
}

static Ref writeBytes(PyObject *Self, PyObject *const *Args, Py_ssize_t Count) {
  auto [From, Offset] = take<2>(Args, Count);
  yo::Buffer Data = toOwnMemory(Self);
  return withBytes(From, PyBUF_CONTIG_RO,
                   [&, At = size_t(toSize(Offset))](void *Bytes, size_t Size) {
                     return Data.write(Bytes, At, Size);
                   });
}

/// Copy bytes of another array: its offset, the offset here, and how many.
static Ref copyBytes(PyObject *Self, PyObject *const *Args, Py_ssize_t Count) {
  auto [From, FromOffset, Offset, Size] = take<4>(Args, Count);
  yo::Buffer Source = toMemory(From)->Memory->Data;
  if (!toOwnMemory(Self).copy(Source, size_t(toSize(FromOffset)),
                              size_t(toSize(Offset)), size_t(toSize(Size))))
    failWithLastError();
  return none();
}

static Ref fillBytes(PyObject *Self, PyObject *Byte) {
  if (!toOwnMemory(Self).fill(uint8_t(toSize(Byte))))
    failWithLastError();
  return none();
}

static Ref sliceArray(PyObject *Self, PyObject *const *Args, Py_ssize_t Count) {
  auto [First, Size] = take<2>(Args, Count);
  NodeRef &N = toMemory(Self);
  if (!N->Facts.Dims.Rank)
    fail(PyExc_ValueError, "an array without axes has no parts");
  return wrap(slice(N, toSize(First), toSize(Size)));
}

static Ref getAddress(PyObject *Self, void *) {
  return Ref::take(
      PyLong_FromVoidPtr(toMemory(Self)->Memory->Data.getDevicePointer()));
}

static Ref getNumBytes(PyObject *Self, void *) {
  return Ref::take(PyLong_FromSize_t(toMemory(Self)->Memory->Data.getSize()));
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

/// Return the elements in another shape, with as many of them. In memory, this
/// is a view.
static Ref reshape(PyObject *Self, PyObject *Dims) {
  Shape Out = toShape(Dims);
  Op What = {OpKind::Reshape, 0, {Out.begin(), Out.end()}};
  if (Trace::Current)
    return wrap(apply(std::move(What), {getValue(Self)}));
  return wrap(view(toMemory(Self), Out));
}

//===----------------------------------------------------------------------===//
// Functions
//===----------------------------------------------------------------------===//

/// The names of all functions with one operand, in the order of UnaryOp.
static constexpr const char *UnaryNames[] = {
    "negative", "invert",  "abs",  "popcount", "sqrt", "exp",   "log",
    "sin",      "cos",     "tanh", "floor",    "ceil", "round", "trunc",
    "rsqrt",    "cbrt",    "exp2", "expm1",    "log2", "log10", "log1p",
    "tan",      "asin",    "acos", "atan",     "sinh", "cosh",  "asinh",
    "acosh",    "atanh",   "erf",  "erfc",     "clz",  "ctz",   "isnan",
    "isinf",    "isfinite"};
static_assert(std::size(UnaryNames) == size_t(UnaryOp::IsFinite) + 1);

/// Those with two operands of the same type.
static constexpr std::pair<const char *, BinaryOp> BinaryNames[] = {
    {"min", BinaryOp::Min},     {"max", BinaryOp::Max},
    {"atan2", BinaryOp::Atan2}, {"copysign", BinaryOp::CopySign},
    {"mulhi", BinaryOp::MulHi}, {"quot", BinaryOp::Div},
    {"rem", BinaryOp::Rem},     {"power", BinaryOp::Pow}};

/// The functions of the tables get their code as the object.
static Ref callUnary(PyObject *Code, PyObject *X) {
  auto Kind = UnaryOp(PyLong_AsLong(Code));
  Value V = toValue(X);
  if (Kind >= UnaryOp::Sqrt && Kind != UnaryOp::Clz && Kind != UnaryOp::Ctz)
    V = toReal(V);
  return wrap(apply({OpKind::Unary, int(Kind)}, {V}));
}

static Ref callBinary(PyObject *Code, PyObject *const *Args, Py_ssize_t Count) {
  auto [A, B] = take<2>(Args, Count);
  return wrap(
      apply({OpKind::Binary, int(PyLong_AsLong(Code))}, toOperands({A, B})));
}

/// Return the operation with the kind, code and parameters that come first.
static Ref applyTo(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  std::vector<Value> In;
  for (Py_ssize_t I = 3; I < Count; ++I)
    In.push_back(toValue(Args[I]));
  return wrap(
      apply({OpKind(toSize(Args[0])), int(toSize(Args[1])), toNumbers(Args[2])},
            std::move(In)));
}

static Ref convertOperands(PyObject *, PyObject *const *Args,
                           Py_ssize_t Count) {
  std::vector<Value> In = toOperands({Args, size_t(Count)});
  return createTuple(In.size(), [&](size_t I) { return wrap(In[I]); });
}

static Ref getArray(PyObject *, PyObject *X) { return wrap(toValue(X)); }

static void addFunction(PyObject *Module, PyMethodDef Def, int Code) {
  auto *Own = new PyMethodDef(Def);
  Ref Function =
      Ref::take(PyCFunction_New(Own, Ref::take(PyLong_FromLong(Code))));
  check(PyModule_AddObjectRef(Module, Def.ml_name, Function));
}

void yothon::addArray(PyObject *Module) {
  static PyGetSetDef Properties[] = {
      {"shape", Guarded<getDims>, nullptr, "The lengths of all axes.", nullptr},
      {"dtype", Guarded<getType>, nullptr, "The type of the elements.",
       nullptr},
      {"device", Guarded<getOwner>, nullptr, "The device.", nullptr},
      {"ptr", Guarded<getAddress>, nullptr,
       "The address of the elements on the device.", nullptr},
      {"nbytes", Guarded<getNumBytes>, nullptr, "The size of the memory.",
       nullptr},
      {}};
  static PyMethodDef Methods[] = {
      method<evaluateArray>("eval", "Compute the elements now."),
      method<fillBytes>("fill", "Set all bytes to a number."),
      method<sliceArray>("slice", "Return some elements of the first axis "
                                  "without a copy: the first, and how many."),
      method<readBytes>("_read"),
      method<writeBytes>("_write"),
      method<copyBytes>("_copy"),
      method<convertType>("astype", "Convert the elements to a type."),
      method<reinterpret>("bitcast", "Return the same bits as another type."),
      method<reshape>("_reshape"),
      {}};
#define YO_OPERATOR(SLOT, KIND)                                                \
  {Py_nb_##SLOT, slot<binaryOperator<BinaryOp::KIND>>()}
#define YO_UPDATE(SLOT, KIND)                                                  \
  YO_OPERATOR(SLOT, KIND), {                                                   \
    Py_nb_inplace_##SLOT, slot<updateOperator<BinaryOp::KIND>>()               \
  }
  static PyType_Slot Slots[] = {
      {Py_tp_doc, const_cast<char *>("An array on a device, or a value of a "
                                     "kernel that is being built.")},
      {Py_tp_dealloc, reinterpret_cast<void *>(Array::free)},
      {Py_tp_getset, Properties},
      {Py_tp_methods, Methods},
      {Py_tp_hash, reinterpret_cast<void *>(PyObject_GenericHash)},
      {Py_tp_richcompare, slot<compare>()},
      {Py_mp_subscript, slot<getItem>()},
      {Py_mp_ass_subscript, slot<setItem>()},
      {Py_bf_getbuffer, slot<getBuffer>()},
      {Py_bf_releasebuffer, reinterpret_cast<void *>(releaseBuffer)},
      {Py_nb_negative, slot<unaryOperator<UnaryOp::Neg>>()},
      {Py_nb_invert, slot<unaryOperator<UnaryOp::Not>>()},
      {Py_nb_absolute, slot<unaryOperator<UnaryOp::Abs>>()},
      YO_UPDATE(add, Add),
      YO_UPDATE(subtract, Sub),
      YO_UPDATE(multiply, Mul),
      YO_UPDATE(and, And),
      YO_UPDATE(or, Or),
      YO_UPDATE(xor, Xor),
      YO_OPERATOR(lshift, Shl),
      YO_OPERATOR(rshift, Shr),
      YO_OPERATOR(true_divide, Div),
      {0, nullptr}};
#undef YO_OPERATOR
#undef YO_UPDATE
  Array::define(Module, "yothon.Array", Slots);

  for (int I = int(UnaryOp::Abs); I <= int(UnaryOp::IsFinite); ++I)
    addFunction(Module, method<callUnary>(UnaryNames[I]), I);
  for (auto [Name, Code] : BinaryNames)
    addFunction(Module, method<callBinary>(Name), int(Code));
  static PyMethodDef Functions[] = {method<applyTo>("_apply"),
                                    method<convertOperands>("_operands"),
                                    method<getArray>("_value"),
                                    method<update>("_update"),
                                    {}};
  check(PyModule_AddFunctions(Module, Functions));
}
