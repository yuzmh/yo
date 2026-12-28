//===- Array.h - The type of arrays and values ------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOTHON_ARRAY_H
#define YOTHON_ARRAY_H

#include "Graph.h"
#include <optional>

namespace yothon {

/// What an object of the type yothon.Array holds.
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

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

/// Return the only object for \p Ty.
Ref getDType(ElementType Ty);

/// Return the type that \p O is, which may be its name or a parameter.
ElementType toType(PyObject *O);

/// Return the name of \p Ty, such as "f32".
std::string getName(ElementType Ty);

/// Return the type of the result for operands with \p A and \p B.
ElementType promote(ElementType A, ElementType B);

//===----------------------------------------------------------------------===//
// Operands
//===----------------------------------------------------------------------===//

/// Return whether \p O is a number of Python.
bool isNumber(PyObject *O);

/// Return the number \p O as a value of type \p Ty.
Value createNumber(PyObject *O, ElementType Ty);

/// Return the type of the number \p O next to operands of type \p Other, which
/// is invalid if there are none.
ElementType getNumberType(PyObject *O, ElementType Other = {});

/// Return \p O as an array or a value: numbers, buffers and lists become one.
/// The device is null if none is known.
Value toValue(PyObject *O, PyObject *Dev = nullptr);

/// The same, but convert to type \p Ty as an assignment does.
Value toValue(PyObject *O, ElementType Ty, PyObject *Dev);

/// Return the operands \p In with a common type.
std::vector<Value> toOperands(std::vector<PyObject *> In);

Value cast(const Value &V, ElementType Ty);

/// Return the elements of the buffer or list \p O, on \p Dev or as a constant
/// of the open kernel.
Value fromData(PyObject *O, PyObject *Dev);

/// Return the length \p O of an axis, which may be dynamic.
int64_t toSize(PyObject *O);

/// Return \p O as a shape: a length, or a sequence of them.
Shape toShape(PyObject *O);

/// Return \p N as an object, which is an Array if it is dynamic.
Ref fromSize(int64_t N);

/// Return the array that \p O is, which is in memory.
NodeRef &toMemory(PyObject *O);

//===----------------------------------------------------------------------===//
// Parts of the module
//===----------------------------------------------------------------------===//

void addTypes(PyObject *Module);
void addArray(PyObject *Module);
void addDevice(PyObject *Module);
void addFunction(PyObject *Module);
void addFlow(PyObject *Module);

/// yothon._core.sort(array, positions): sort the last axis on the processor.
Ref sortArray(PyObject *, PyObject *const *Args, Py_ssize_t Count);
Ref scanArray(PyObject *, PyObject *const *Args, Py_ssize_t Count);

} // namespace yothon

#endif // YOTHON_ARRAY_H
