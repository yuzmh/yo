//===- Object.h - References and errors of Python ---------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOTHON_OBJECT_H
#define YOTHON_OBJECT_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <new>
#include <type_traits>
#include <utility>

namespace yothon {

/// Thrown after the error of Python was set.
struct Failure {};

/// Set an error of type \p Type with a text like that of printf, and throw.
template <typename... Ts>
[[noreturn]] void fail(PyObject *Type, const char *Format, Ts... Args) {
  PyErr_Format(Type, Format, Args...);
  throw Failure();
}

/// Throw if a function of Python returned an error.
inline int check(int Code) {
  if (Code < 0)
    throw Failure();
  return Code;
}

/// A reference to an object of Python that it owns, or null.
class Ref {
public:
  Ref() = default;
  Ref(std::nullptr_t) {}
  Ref(const Ref &R) : O(Py_XNewRef(R.O)) {}
  Ref(Ref &&R) noexcept : O(std::exchange(R.O, nullptr)) {}
  Ref &operator=(Ref R) noexcept {
    std::swap(O, R.O);
    return *this;
  }
  ~Ref() { Py_XDECREF(O); }

  /// Take the result of a function of Python, which is null after an error.
  static Ref take(PyObject *O) {
    if (!O)
      throw Failure();
    Ref R;
    R.O = O;
    return R;
  }

  /// Add a reference to \p O, which may be null.
  static Ref share(PyObject *O) {
    Ref R;
    R.O = Py_XNewRef(O);
    return R;
  }

  operator PyObject *() const { return O; }
  PyObject *get() const { return O; }
  PyObject *release() { return std::exchange(O, nullptr); }

private:
  PyObject *O = nullptr;
};

inline Ref none() { return Ref::share(Py_None); }

/// Return the result that tells Python about an error.
template <typename T> T getErrorValue() {
  if constexpr (std::is_pointer_v<T>)
    return nullptr;
  else if constexpr (!std::is_void_v<T>)
    return T(-1);
}

/// \p Fn as a function that Python can call: exceptions become errors.
template <auto Fn> struct Guard;
template <typename R, typename... Args, R (*Fn)(Args...)> struct Guard<Fn> {
  using Result = std::conditional_t<std::is_same_v<R, Ref>, PyObject *, R>;

  static Result call(Args... A) noexcept {
    try {
      if constexpr (std::is_same_v<R, Ref>)
        return Fn(A...).release();
      else
        return Fn(A...);
    } catch (const Failure &) {
    } catch (const std::bad_alloc &) {
      PyErr_NoMemory();
    }
    return getErrorValue<Result>();
  }
};
template <auto Fn> inline constexpr auto Guarded = &Guard<Fn>::call;

template <auto Fn> void *slot() {
  return reinterpret_cast<void *>(Guarded<Fn>);
}

/// Methods with the arguments (Self), (Self, X), (Self, Args, Count) and (Self,
/// Args, Count, Names).
template <auto Fn> PyMethodDef method(const char *Name, const char *Doc) {
  auto F = Guarded<Fn>;
  auto Raw = reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(F));
  if constexpr (std::is_invocable_v<decltype(F), PyObject *, PyObject *const *,
                                    Py_ssize_t, PyObject *>)
    return {Name, Raw, METH_FASTCALL | METH_KEYWORDS, Doc};
  else if constexpr (std::is_invocable_v<decltype(F), PyObject *,
                                         PyObject *const *, Py_ssize_t>)
    return {Name, Raw, METH_FASTCALL, Doc};
  else if constexpr (std::is_invocable_v<decltype(F), PyObject *, PyObject *>)
    return {Name, Raw, METH_O, Doc};
  else
    return {Name, Raw, METH_NOARGS, Doc};
}

/// An object of Python that holds a \p T.
template <typename T> struct Box {
  PyObject_HEAD T V;

  /// The type of these objects, which the module creates.
  static inline PyTypeObject *Type = nullptr;

  static Ref create(T V) {
    Ref O = Ref::take(Type->tp_alloc(Type, 0));
    new (&reinterpret_cast<Box *>(O.get())->V) T(std::move(V));
    return O;
  }

  static bool is(PyObject *O) { return O && Py_IS_TYPE(O, Type); }

  /// Return what \p O holds, which has to be such an object.
  static T &get(PyObject *O) { return reinterpret_cast<Box *>(O)->V; }

  static void free(PyObject *O) {
    PyTypeObject *Ty = Py_TYPE(O);
    get(O).~T();
    Ty->tp_free(O);
    Py_DECREF(Ty);
  }

  /// Create the type \p Name with \p Slots, and add it to \p Module.
  static void define(PyObject *Module, const char *Name, PyType_Slot *Slots,
                     unsigned Flags = 0) {
    PyType_Spec Spec = {Name, int(sizeof(Box)), 0,
                        unsigned(Py_TPFLAGS_DEFAULT) |
                            unsigned(Py_TPFLAGS_DISALLOW_INSTANTIATION) | Flags,
                        Slots};
    Type = reinterpret_cast<PyTypeObject *>(
        Ref::take(PyType_FromSpec(&Spec)).release());
    check(PyModule_AddType(Module, Type));
  }
};

/// Assign the arguments of a call to \p Out, in the order of \p Names. Those
/// that are missing stay as they are, but the first \p Needed must be there.
template <size_t N>
void parseArguments(const char *Function, const char *const (&Names)[N],
                    size_t Needed, PyObject *const *Args, Py_ssize_t Count,
                    PyObject *Keywords, PyObject *(&Out)[N]) {
  if (size_t(Count) > N)
    fail(PyExc_TypeError, "%s() takes at most %zu arguments, not %zd", Function,
         N, Count);
  bool Have[N] = {};
  for (Py_ssize_t I = 0; I < Count; ++I) {
    Out[I] = Args[I];
    Have[I] = true;
  }
  Py_ssize_t More = Keywords ? PyTuple_GET_SIZE(Keywords) : 0;
  for (Py_ssize_t K = 0; K < More; ++K) {
    PyObject *Name = PyTuple_GET_ITEM(Keywords, K);
    size_t I = 0;
    while (I < N && !PyUnicode_EqualToUTF8(Name, Names[I]))
      ++I;
    if (I == N || Have[I])
      fail(PyExc_TypeError, "%s() got an unexpected or repeated argument '%U'",
           Function, Name);
    Out[I] = Args[Count + K];
    Have[I] = true;
  }
  for (size_t I = 0; I < Needed; ++I) {
    if (!Have[I])
      fail(PyExc_TypeError, "%s() needs the argument '%s'", Function, Names[I]);
  }
}

} // namespace yothon

#endif // YOTHON_OBJECT_H
