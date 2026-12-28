//===- Operators.h - Arithmetic with the rules of Python --------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOTHON_OPERATORS_H
#define YOTHON_OPERATORS_H

#include "Array.h"

namespace yothon {

/// A BinaryOp, or an operation of Python that takes several of them.
enum class Arith : int {
  FloorDiv = 1000, ///< Rounds down.
  Mod,             ///< Has the sign of the second operand.
  Div,             ///< Returns floats.
  Pow,
  Product, ///< The matrix product.
  Gt,
  Ge
};

/// Return the result of \p Kind for two operands of which one is an array.
Value compute(Arith Kind, PyObject *X, PyObject *Y);

/// Return \p V with at least 32 bits, so that sums have room.
Value widen(const Value &V);

/// Return \p V as floats.
Value toReal(const Value &V);

} // namespace yothon

#endif // YOTHON_OPERATORS_H
