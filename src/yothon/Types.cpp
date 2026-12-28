//===- Types.cpp - The types of elements ----------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include "Trace.h"
#include <cstring>

using namespace yothon;

static constexpr std::pair<const char *, ElementType> SpecialNames[] = {
    {"bf16", yo::BF16},
    {"index", yo::Index},
    {"f8e5m2", yo::F8E5M2},
    {"f8e4m3", yo::F8E4M3},
    {"f8e3m4", yo::F8E3M4},
    {"f8e4m3fn", yo::F8E4M3FN},
    {"f8e5m2fnuz", yo::F8E5M2FNUZ},
    {"f8e4m3fnuz", yo::F8E4M3FNUZ},
    {"f8e4m3b11fnuz", yo::F8E4M3B11FNUZ},
    {"f8e8m0fnu", yo::F8E8M0FNU},
    {"f6e3m2fn", yo::F6E3M2FN},
    {"f6e2m3fn", yo::F6E2M3FN},
    {"f4e2m1fn", yo::F4E2M1FN}};

std::string yothon::getName(ElementType Ty) {
  for (auto [Name, Other] : SpecialNames) {
    if (Ty == Other)
      return Name;
  }
  return (Ty.isSigned()     ? "i"
          : Ty.isUnsigned() ? "u"
                            : "f") +
         std::to_string(Ty.getWidth());
}

/// Return the type with the name \p Name, which is invalid if there is none.
static ElementType findType(const char *Name) {
  for (auto [Known, Ty] : SpecialNames) {
    if (!strcmp(Name, Known))
      return Ty;
  }
  char *End;
  long Width = *Name >= 'a' ? strtol(Name + 1, &End, 10) : 0;
  if (Width < 1 || Width > 128 || *End)
    return {};
  if (*Name == 'i')
    return yo::getSigned(unsigned(Width));
  if (*Name == 'u')
    return yo::getUnsigned(unsigned(Width));
  bool IsFloat = *Name == 'f' && (Width == 16 || Width == 32 || Width == 64 ||
                                  Width == 80 || Width == 128);
  return IsFloat ? ElementType(ElementType::IEEE, unsigned(Width))
                 : ElementType();
}

Ref yothon::getDType(ElementType Ty) {
  // These live as long as the process.
  static auto &Known = *new std::unordered_map<uint32_t, Ref>;
  Ref &O = Known[Ty.getRaw()];
  if (!O)
    O = DType::create(Ty);
  return O;
}

ElementType yothon::toType(PyObject *O) {
  if (DType::is(O))
    return DType::get(O);
  if (Trace *T = Trace::Current) {
    for (auto &[Param, Bound] : T->Bindings) {
      if (Param == O && DType::is(Bound))
        return DType::get(Bound);
    }
  }
  if (PyUnicode_Check(O)) {
    const char *Name = PyUnicode_AsUTF8(O);
    if (ElementType Ty = Name ? findType(Name) : ElementType();
        Ty != ElementType())
      return Ty;
  }
  fail(PyExc_TypeError, "%R is not a type of elements", O);
}

ElementType yothon::promote(ElementType A, ElementType B) {
  if (A == B)
    return A;
  if (A.isPosition() || B.isPosition()) {
    ElementType Other = A.isPosition() ? B : A;
    return Other.isFloat() ? Other : yo::Index;
  }
  if (A.isFloat() && B.isFloat()) {
    if (A.getWidth() == B.getWidth())
      return yo::F32;
    return A.getWidth() > B.getWidth() ? A : B;
  }
  if (A.isFloat() || B.isFloat())
    return A.isFloat() ? A : B;
  if (A.isSigned() == B.isSigned())
    return A.getWidth() > B.getWidth() ? A : B;

  // The result has all numbers of both.
  ElementType S = A.isSigned() ? A : B, U = A.isSigned() ? B : A;
  if (S.getWidth() > U.getWidth())
    return S;
  if (U.getWidth() >= 64)
    fail(PyExc_TypeError, "no type has all numbers of %s and %s; use astype()",
         getName(A).c_str(), getName(B).c_str());
  return yo::getSigned(2 * U.getWidth());
}

static Ref findDType(PyObject *, PyObject *Name) {
  return getDType(toType(Name));
}

static Ref getText(PyObject *Self) {
  return Ref::take(PyUnicode_FromString(getName(DType::get(Self)).c_str()));
}

static Ref getBits(PyObject *Self, void *) {
  return Ref::take(PyLong_FromLong(long(DType::get(Self).getWidth())));
}
static Ref getTypeName(PyObject *Self, void *) { return getText(Self); }
static Ref getIsFloat(PyObject *Self, void *) {
  return Ref::share(DType::get(Self).isFloat() ? Py_True : Py_False);
}
static Ref getIsSigned(PyObject *Self, void *) {
  ElementType Ty = DType::get(Self);
  return Ref::share(Ty.isUnsigned() ? Py_False : Py_True);
}

/// f32(x) converts, and f32["n", 8] is the type of an array.
static Ref convert(PyObject *Self, PyObject *Args, PyObject *) {
  PyObject *X;
  if (!PyArg_ParseTuple(Args, "O", &X))
    throw Failure();
  ElementType Ty = DType::get(Self);
  return wrap(isNumber(X) ? createNumber(X, Ty) : cast(toValue(X), Ty));
}

static Ref describe(PyObject *Self, PyObject *Dims) {
  Ref All =
      PyTuple_Check(Dims) ? Ref::share(Dims) : Ref::take(PyTuple_Pack(1, Dims));
  Ref First = Ref::take(PyTuple_Pack(1, Self));
  Ref Args = Ref::take(PySequence_Concat(First, All));
  return Ref::take(
      Py_GenericAlias(reinterpret_cast<PyObject *>(Array::Type), Args));
}

void yothon::addTypes(PyObject *Module) {
  static PyGetSetDef Properties[] = {
      {"name", Guarded<getTypeName>, nullptr, "The name.", nullptr},
      {"bits", Guarded<getBits>, nullptr, "The bits of an element.", nullptr},
      {"is_float", Guarded<getIsFloat>, nullptr, nullptr, nullptr},
      {"is_signed", Guarded<getIsSigned>, nullptr, nullptr, nullptr},
      {}};
  static PyType_Slot Slots[] = {
      {Py_tp_doc, const_cast<char *>("The type of the elements of an array.")},
      {Py_tp_dealloc, reinterpret_cast<void *>(DType::free)},
      {Py_tp_repr, slot<getText>()},
      {Py_tp_call, slot<convert>()},
      {Py_mp_subscript, slot<describe>()},
      {Py_tp_getset, Properties},
      {0, nullptr}};
  DType::define(Module, "yothon.DType", Slots);
  static PyMethodDef Functions[] = {
      method<findDType>("dtype", "Return the type with a name, as \"f32\"."),
      {}};
  check(PyModule_AddFunctions(Module, Functions));
}
