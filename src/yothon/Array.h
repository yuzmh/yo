//===- Array.h - Arrays, types and open kernels in Python -------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOTHON_ARRAY_H
#define YOTHON_ARRAY_H

#include "Graph.h"
#include <optional>
#include <string>

namespace yothon {

//===----------------------------------------------------------------------===//
// Objects
//===----------------------------------------------------------------------===//

struct ArrayData {
  Value V;

  /// If this is an element of the memory of a kernel: the memory and the key.
  Ref Home = nullptr, Index = nullptr;

  /// The operand of the last += or similar on such an element. If the result is
  /// stored to the same place, it becomes an update.
  Ref Operand = nullptr;
  BinaryOp Update = BinaryOp::Add;
};
using Array = Box<ArrayData>;
using DType = Box<ElementType>;
using DeviceBox = Box<Device>;

inline Ref wrap(Value V) { return Array::create({std::move(V)}); }

/// Return the memory of the array \p O, which is computed now.
NodeRef &toMemory(PyObject *O);

/// The kernel to which the operations are added at the moment.
struct Trace {
  /// The open kernel, or null.
  static inline Trace *Current = nullptr;

  Ref Dev;
  yo::Kernel K;

  /// Arrays that the body uses though they are no parameters.
  std::vector<std::pair<NodeRef, Tensor>> Captures;

  /// Whether the kernel has variables, after which there are no arguments.
  bool HasVariables = false;

  /// Whether the kernel stores to each argument.
  std::vector<bool> IsWritten;

  /// Whether a condition was left that may still get another case.
  bool HasOpenIf = false;

  /// Return the kernel, to which something is added.
  yo::Kernel getKernel() {
    if (std::exchange(HasOpenIf, false))
      K.endIf();
    return K;
  }

  /// Return the open kernel, or throw.
  static Trace &get() {
    if (!Current)
      fail(PyExc_RuntimeError, "this only works in a kernel or a function");
    return *Current;
  }

  /// Return \p V as a value of the kernel.
  Tensor toTensor(const Value &V);

  /// Note that \p V is written, or throw if it is no memory.
  void setWritten(const Value &V);
};

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

/// Return the object for \p Ty. There is only one for each type.
Ref getDType(ElementType Ty);

/// Return the type that \p O is or names, or throw.
ElementType toType(PyObject *O);

std::string getName(ElementType Ty);

/// Return the type of an operation on \p A and \p B.
ElementType promote(ElementType A, ElementType B);

//===----------------------------------------------------------------------===//
// Operands
//===----------------------------------------------------------------------===//

inline bool isNumber(PyObject *O) {
  return PyFloat_Check(O) || PyLong_Check(O);
}

/// Return the type for the number \p O next to operands of the type \p Other.
ElementType getNumberType(PyObject *O, ElementType Other = {});

Value createNumber(PyObject *O, ElementType Ty);

/// Return \p O as an operand. Lists and buffers become arrays of \p Dev.
Value toValue(PyObject *O, PyObject *Dev = nullptr);

/// Return \p O as a value that is stored to elements of the type \p Ty.
Value toValue(PyObject *O, ElementType Ty, PyObject *Dev);

/// Return \p In as operands of one type.
std::vector<Value> toOperands(yo::ListRef<PyObject *> In);

Value cast(const Value &V, ElementType Ty);

/// Return the elements of the buffer or the list \p O.
Value fromData(PyObject *O, PyObject *Dev);

/// Return \p O as a length, which may be that of a dynamic axis.
int64_t toSize(PyObject *O);

/// Return the shape \p O, which is a length or a sequence of them.
Shape toShape(PyObject *O);

/// Return the length \p N for Python.
Ref fromSize(int64_t N);

//===----------------------------------------------------------------------===//
// Parts of the module
//===----------------------------------------------------------------------===//

void addTypes(PyObject *Module);
void addArray(PyObject *Module);
void addDevice(PyObject *Module);
void addKernel(PyObject *Module);
void addSort(PyObject *Module);

} // namespace yothon

#endif // YOTHON_ARRAY_H
