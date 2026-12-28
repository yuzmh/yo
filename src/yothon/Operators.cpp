//===- Operators.cpp - Operands and arithmetic ----------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "Operators.h"
#include "Trace.h"
#include <bit>
#include <cmath>

using namespace yothon;

//===----------------------------------------------------------------------===//
// Operands
//===----------------------------------------------------------------------===//

bool yothon::isNumber(PyObject *O) {
  return PyFloat_Check(O) || PyLong_Check(O);
}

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
  Op What = {OpKind::Number, Ty.isFloat() || PyFloat_Check(O), {}};
  if (What.Code) {
    double X = PyFloat_AsDouble(O);
    if (PyErr_Occurred())
      throw Failure();
    if (!Ty.isFloat()) {
      // As a cast does.
      if (!std::isfinite(X))
        fail(PyExc_ValueError, "%R is no integer", O);
      What = {OpKind::Number, 0, {int64_t(X)}};
    } else {
      What.Params = {std::bit_cast<int64_t>(X)};
    }
  } else {
    What.Params = {int64_t(PyLong_AsUnsignedLongLongMask(O))};
  }

  if (Trace *T = Trace::Current)
    return Value(emit(T->getKernel(), What, {}, {Ty, {}}));
  auto N = std::make_shared<Node>();
  N->Facts.Ty = Ty;
  N->What = std::move(What);
  return N;
}

Value yothon::toValue(PyObject *O, PyObject *Dev) {
  if (Array::is(O))
    return Array::get(O).V;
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

std::vector<Value> yothon::toOperands(std::vector<PyObject *> In) {
  std::vector<Value> Out(In.size());
  std::vector<Value> Arrays;
  for (PyObject *O : In) {
    if (Array::is(O))
      Arrays.push_back(Array::get(O).V);
  }
  Ref Dev = getDevice(Arrays);
  ElementType Ty;
  auto Join = [&](ElementType Next) {
    Ty = Ty == ElementType() ? Next : promote(Ty, Next);
  };
  for (size_t I = 0; I < In.size(); ++I) {
    if (isNumber(In[I]))
      continue;
    Out[I] = toValue(In[I], Dev);
    Join(Out[I].getInfo().Ty);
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
  if (Array::is(O) && Array::get(O).V.Size)
    return Array::get(O).V.Size;
  if (!PyIndex_Check(O) || Array::is(O))
    fail(PyExc_TypeError, "%R is not a length", O);
  long long N = PyLong_AsLongLong(Ref::take(PyNumber_Index(O)));
  if (N == -1 && PyErr_Occurred())
    throw Failure();
  return N;
}

Shape yothon::toShape(PyObject *O) {
  Shape Out;
  if (PyIndex_Check(O) || Array::is(O)) {
    Out.push(toSize(O));
    return Out;
  }
  Ref List = Ref::take(PySequence_Fast(O, "a shape is a length or a sequence"));
  for (Py_ssize_t I = 0; I < PySequence_Fast_GET_SIZE(List.get()); ++I)
    Out.push(toSize(PySequence_Fast_GET_ITEM(List.get(), I)));
  return Out;
}

Ref yothon::fromSize(int64_t N) {
  if (!yo::isDynamicSize(N))
    return Ref::take(PyLong_FromLongLong(N));
  Value V;
  V.Size = N;
  return wrap(V);
}

//===----------------------------------------------------------------------===//
// Arithmetic
//===----------------------------------------------------------------------===//

static Value join(BinaryOp Code, const Value &A, const Value &B) {
  return apply({OpKind::Binary, int(Code)}, {A, B});
}

static Value apply(UnaryOp Code, const Value &A) {
  return apply({OpKind::Unary, int(Code)}, {A});
}

static Value select(const Value &If, const Value &A, const Value &B) {
  return apply({OpKind::Select}, {If, A, B});
}

/// Return the integer \p N with the type of \p Like.
static Value getInt(int64_t N, const Value &Like) {
  return createNumber(Ref::take(PyLong_FromLongLong(N)), Like.getInfo().Ty);
}

/// Return A / B rounded down, or the rest of it, as Python does.
static Value divideDown(const Value &A, const Value &B, bool WantRest) {
  ElementType Ty = A.getInfo().Ty;
  if (Ty.isFloat() && !WantRest)
    return apply(UnaryOp::Floor, join(BinaryOp::Div, A, B));

  // Positions are not negative.
  Value Out = join(WantRest ? BinaryOp::Rem : BinaryOp::Div, A, B);
  if (Ty.isUnsigned() || Ty.isPosition())
    return Out;
  Value Rest = WantRest ? Out : join(BinaryOp::Rem, A, B);
  Value Zero = getInt(0, A);
  Value Moves = join(BinaryOp::And, join(BinaryOp::Ne, Rest, Zero),
                     join(BinaryOp::Ne, join(BinaryOp::Lt, Rest, Zero),
                          join(BinaryOp::Lt, B, Zero)));
  Value Other = WantRest ? join(BinaryOp::Add, Out, B)
                         : join(BinaryOp::Sub, Out, getInt(1, A));
  return select(Moves, Other, Out);
}

/// Return \p A to the power of the number \p Exponent if this takes few
/// products or a root.
static std::optional<Value> raise(const Value &A, PyObject *Exponent) {
  if (!isNumber(Exponent))
    return std::nullopt;
  double X = PyFloat_AsDouble(Exponent), Size = std::fabs(X);
  if (PyErr_Occurred())
    throw Failure();
  const bool IsFloat = A.getInfo().Ty.isFloat();
  if (!IsFloat && (X < 0 || X != std::trunc(X)))
    return std::nullopt;
  if (Size == 0.5)
    return apply(X < 0 ? UnaryOp::Rsqrt : UnaryOp::Sqrt, A);
  if (Size != std::trunc(Size) || Size > 16)
    return std::nullopt;

  std::optional<Value> Out;
  Value Power = A;
  for (int N = int(Size); N; N >>= 1) {
    if (N & 1)
      Out = Out ? join(BinaryOp::Mul, *Out, Power) : Power;
    if (N > 1)
      Power = join(BinaryOp::Mul, Power, Power);
  }
  if (!Out) {
    Shape Dims = A.getInfo().Dims;
    Value One = apply({OpKind::Broadcast, 0, {Dims.begin(), Dims.end()}},
                      {getInt(1, A)});
    if (One.Array)
      One.Array->Dev = A.Array->Dev;
    return One;
  }
  return X < 0 ? join(BinaryOp::Div, getInt(1, A), *Out) : *Out;
}

/// Return the k with \p O = 2^k, or -1.
static int getLog2(PyObject *O) {
  if (!PyLong_CheckExact(O))
    return -1;
  int Overflow;
  long long N = PyLong_AsLongLongAndOverflow(O, &Overflow);
  return !Overflow && N > 0 && !(N & (N - 1)) ? std::countr_zero(uint64_t(N))
                                              : -1;
}

Value yothon::widen(const Value &V) {
  ElementType Ty = V.getInfo().Ty;
  if (!Ty.isInteger() || Ty.getWidth() >= 32)
    return V;
  return cast(V, Ty.isUnsigned() && Ty != yo::Bool ? yo::U32 : yo::I32);
}

Value yothon::toReal(const Value &V) {
  return V.getInfo().Ty.isFloat() ? V : cast(V, yo::F32);
}

Value yothon::compute(Arith Kind, PyObject *X, PyObject *Y) {
  if (Kind == Arith::Pow && Array::is(X)) {
    if (std::optional<Value> Out = raise(Array::get(X).V, Y))
      return *Out;
  }

  std::vector<Value> In = toOperands({X, Y});
  Value &A = In[0], &B = In[1];
  ElementType Ty = A.getInfo().Ty;
  switch (Kind) {
  case Arith::Div:
  case Arith::Pow:
    return join(Kind == Arith::Div ? BinaryOp::Div : BinaryOp::Pow, toReal(A),
                toReal(B));
  case Arith::FloorDiv:
  case Arith::Mod:
    // A shift is faster, and rounds down.
    if (int Log = getLog2(Y); Log >= 0 && Ty.isSigned())
      return Kind == Arith::Mod
                 ? join(BinaryOp::And, A, getInt((int64_t(1) << Log) - 1, A))
                 : join(BinaryOp::Shr, A, getInt(Log, A));
    return divideDown(A, B, Kind == Arith::Mod);
  case Arith::Product:
    return apply({OpKind::Product}, {widen(A), widen(B)});
  case Arith::Gt:
    return join(BinaryOp::Lt, B, A);
  case Arith::Ge:
    return join(BinaryOp::Le, B, A);
  default:
    return join(BinaryOp(Kind), A, B);
  }
}
