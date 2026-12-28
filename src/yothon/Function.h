//===- Function.h - Compiled forms of functions -----------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOTHON_FUNCTION_H
#define YOTHON_FUNCTION_H

#include "Array.h"

namespace yothon {

/// An argument or a result of a kernel.
struct Slot {
  ElementType Ty;
  Shape Dims;

  /// A number that each launch gets, instead of memory.
  bool IsNumber = false;
  bool IsWritten = false;
};

/// A function that was compiled for some types, lengths and constants.
struct Variant {
  Ref Dev;
  yo::Kernel K;
  std::vector<Slot> In, Out;

  /// Arrays that the body used though they are no arguments.
  std::vector<NodeRef> Captures;

  /// Whether the function returns one array instead of a tuple.
  bool ReturnsOne = false;

  /// Launch with the arguments \p Args, which are arrays and numbers.
  Ref launch(PyObject *const *Args, size_t Count);
};

/// Return the kernel that Compiled.save() wrote to \p Bytes.
Ref loadVariant(PyObject *Dev, yo::ListRef<char> Bytes);

} // namespace yothon

#endif // YOTHON_FUNCTION_H
