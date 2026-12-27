//===- Tensor.h - Symbolic values -------------------------------*- C++ -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A value is a tensor, or a scalar that may depend on axes. Operations work on
// each element. Both operands have the same type, and the same shape unless one
// of them is a scalar without axes.
//
// The order of a reduction is not defined, and a product may be joined with a
// sum without rounding in between. Apart from that, floats follow IEEE 754.
// Integers wrap around, but positions must not overflow.
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_TENSOR_H
#define YOPI_TENSOR_H

#include "yopi/Compiler.h"
#include "yopi/ElementType.h"
#include "yopi/ListRef.h"
#include <type_traits>

namespace yopi {

namespace detail {
struct TensorImpl;
} // namespace detail

/// Operations with one operand.
enum class UnaryOp : int {
  Neg,      ///< The negative number.
  Not,      ///< All bits inverted, for integers.
  Abs,      ///< The absolute value.
  PopCount, ///< The number of bits that are 1, for integers.
  Sqrt,     ///< The square root, and the following, for floats.
  Exp,
  Log,
  Sin,
  Cos,
  Tanh,
  Floor,
  Ceil,
  Round, ///< The nearest integer, and the even one of two.
  Trunc, ///< Rounds to zero.
  Rsqrt, ///< 1 / sqrt(A).
  Cbrt,
  Exp2,
  Expm1, ///< exp(A) - 1.
  Log2,
  Log10,
  Log1p, ///< log(1 + A).
  Tan,
  Asin,
  Acos,
  Atan,
  Sinh,
  Cosh,
  Asinh,
  Acosh,
  Atanh,
  Erf,   ///< The error function.
  Erfc,  ///< 1 - erf(A).
  Clz,   ///< The zeros above the highest 1, for integers.
  Ctz,   ///< The zeros below the lowest 1, for integers.
  IsNaN, ///< This and the following take floats, and return Bool.
  IsInf,
  IsFinite
};

/// Operations with two operands. Those marked with R also work with reduce and
/// update.
enum class BinaryOp : int {
  Add, ///< R.
  Mul, ///< R.
  Min, ///< R. NaN if an operand is NaN.
  Max, ///< R. NaN if an operand is NaN.
  And, ///< R, for integers.
  Or,  ///< R, for integers.
  Xor, ///< R, for integers.
  Sub,
  Div,      ///< Rounds to zero for integers.
  Rem,      ///< Has the sign of the first operand.
  Shl,      ///< For integers. The distance is below the width.
  Shr,      ///< Copies the sign bit of signed integers.
  MulHi,    ///< The upper half of the whole product, for integers.
  Pow,      ///< A to the power of B, and the following, for floats.
  Atan2,    ///< The angle of the point (B, A).
  CopySign, ///< The size of A with the sign of B.
  Eq,       ///< This and the following return Bool.
  Ne,
  Lt,
  Le
};

/// A symbolic value: a tensor, or a scalar that may depend on axes. This is a
/// handle: the function that the value belongs to owns it.
class YOPI_ABI Tensor {
public:
  Tensor() = default;
  explicit Tensor(detail::TensorImpl *Impl) : Impl(Impl) {}

  explicit operator bool() const { return Impl; }

  /// Return the type of the elements, which is invalid for a null value.
  ElementType getType() const;

  /// Return the number of dimensions, or -1 for a null value.
  int getRank() const;

  /// Return the length of dimension \p I, or -1 if there is none.
  int64_t getDim(int I) const;

  /// Return the element at \p Positions. If this is memory, the result also
  /// names the place for store and update.
  ///
  /// Positions must be inside of the shape. YoPi checks this only for those
  /// whose range it knows when the kernel is built.
  Tensor at(ListRef<Tensor> Positions) const;
  template <typename... Ts> Tensor operator()(Tensor First, Ts... Rest) const {
    return at({First, Tensor(Rest)...});
  }

  /// Return the number \p V as a scalar of the type of this value.
  Tensor getInt(int64_t V) const;
  Tensor getFloat(double V) const;
  template <typename T> Tensor getNumber(T V) const {
    if constexpr (std::is_floating_point_v<T>)
      return getFloat(double(V));
    else
      return getInt(int64_t(V));
  }

  detail::TensorImpl *getImpl() const { return Impl; }

private:
  detail::TensorImpl *Impl = nullptr;
};

YOPI_ABI Tensor unary(UnaryOp Op, Tensor A);

/// It is a mistake that YoPi does not find if an integer is divided by zero, or
/// if the quotient of two integers does not fit into their type.
YOPI_ABI Tensor binary(BinaryOp Op, Tensor A, Tensor B);

/// Return \p A where \p Condition is true, and \p B elsewhere.
YOPI_ABI Tensor select(Tensor Condition, Tensor A, Tensor B);

/// Return A * B + C for floats, rounded once.
YOPI_ABI Tensor fma(Tensor A, Tensor B, Tensor C);

/// Convert \p A to type \p Ty. Integers keep their lowest bits. Floats become
/// integers by rounding to zero, and the result is not certain if it does not
/// fit into the type.
YOPI_ABI Tensor cast(Tensor A, ElementType Ty);

/// Return the bits of \p A as type \p Ty, which has the same width.
YOPI_ABI Tensor bitCast(Tensor A, ElementType Ty);

/// Return the tensor whose element at the axes \p Axes is \p V.
YOPI_ABI Tensor bind(Tensor V, ListRef<Tensor> Axes);

/// Combine \p V over the axes \p Axes with \p Op.
YOPI_ABI Tensor reduce(BinaryOp Op, Tensor V, ListRef<Tensor> Axes);

/// Store \p V into \p Place, which is memory of a kernel, or an element of it.
/// Uses of the memory after this see the new value, while values that were read
/// before keep the old one.
///
/// All axes that the value depends on have to be in the positions of the place.
/// If two indices lead to the same place, one of the values stays.
YOPI_ABI void store(Tensor Place, Tensor V);

/// Combine the element \p Place of memory with \p V by \p Op, for all indices.
/// Any number of indices may lead to the same place.
YOPI_ABI void update(BinaryOp Op, Tensor Place, Tensor V);

//===----------------------------------------------------------------------===//
// Short names
//===----------------------------------------------------------------------===//

#define YOPI_UNARY(NAME, OP)                                                   \
  inline Tensor NAME(Tensor A) { return unary(UnaryOp::OP, A); }
YOPI_UNARY(neg, Neg)
YOPI_UNARY(bitNot, Not)
YOPI_UNARY(abs, Abs)
YOPI_UNARY(popCount, PopCount)
YOPI_UNARY(sqrt, Sqrt)
YOPI_UNARY(exp, Exp)
YOPI_UNARY(log, Log)
YOPI_UNARY(sin, Sin)
YOPI_UNARY(cos, Cos)
YOPI_UNARY(tanh, Tanh)
YOPI_UNARY(floor, Floor)
YOPI_UNARY(ceil, Ceil)
YOPI_UNARY(round, Round)
YOPI_UNARY(trunc, Trunc)
YOPI_UNARY(rsqrt, Rsqrt)
YOPI_UNARY(cbrt, Cbrt)
YOPI_UNARY(exp2, Exp2)
YOPI_UNARY(expm1, Expm1)
YOPI_UNARY(log2, Log2)
YOPI_UNARY(log10, Log10)
YOPI_UNARY(log1p, Log1p)
YOPI_UNARY(tan, Tan)
YOPI_UNARY(asin, Asin)
YOPI_UNARY(acos, Acos)
YOPI_UNARY(atan, Atan)
YOPI_UNARY(sinh, Sinh)
YOPI_UNARY(cosh, Cosh)
YOPI_UNARY(asinh, Asinh)
YOPI_UNARY(acosh, Acosh)
YOPI_UNARY(atanh, Atanh)
YOPI_UNARY(erf, Erf)
YOPI_UNARY(erfc, Erfc)
YOPI_UNARY(clz, Clz)
YOPI_UNARY(ctz, Ctz)
YOPI_UNARY(isNaN, IsNaN)
YOPI_UNARY(isInf, IsInf)
YOPI_UNARY(isFinite, IsFinite)
#undef YOPI_UNARY

#define YOPI_BINARY(NAME, OP)                                                  \
  inline Tensor NAME(Tensor A, Tensor B) { return binary(BinaryOp::OP, A, B); }
YOPI_BINARY(add, Add)
YOPI_BINARY(mul, Mul)
YOPI_BINARY(min, Min)
YOPI_BINARY(max, Max)
YOPI_BINARY(bitAnd, And)
YOPI_BINARY(bitOr, Or)
YOPI_BINARY(bitXor, Xor)
YOPI_BINARY(sub, Sub)
YOPI_BINARY(div, Div)
YOPI_BINARY(rem, Rem)
YOPI_BINARY(shl, Shl)
YOPI_BINARY(shr, Shr)
YOPI_BINARY(mulHi, MulHi)
YOPI_BINARY(pow, Pow)
YOPI_BINARY(atan2, Atan2)
YOPI_BINARY(copySign, CopySign)
YOPI_BINARY(eq, Eq)
YOPI_BINARY(ne, Ne)
YOPI_BINARY(lt, Lt)
YOPI_BINARY(le, Le)
#undef YOPI_BINARY

/// These are the comparisons above with swapped operands.
inline Tensor gt(Tensor A, Tensor B) { return lt(B, A); }
inline Tensor ge(Tensor A, Tensor B) { return le(B, A); }

/// Return \p A, but at least \p Low and at most \p High.
inline Tensor clamp(Tensor A, Tensor Low, Tensor High) {
  return min(max(A, Low), High);
}

/// Return the sum of \p V over the axes \p Axes.
inline Tensor sum(Tensor V, ListRef<Tensor> Axes) {
  return reduce(BinaryOp::Add, V, Axes);
}

inline Tensor operator-(Tensor A) { return neg(A); }
inline Tensor operator~(Tensor A) { return bitNot(A); }

// Operators take two values, or a value and a number that gets its type. There
// is no operator== on purpose, as it would not return a bool.
#define YOPI_OPERATOR(SYMBOL, NAME)                                            \
  inline Tensor operator SYMBOL(Tensor A, Tensor B) { return NAME(A, B); }     \
  template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>  \
  Tensor operator SYMBOL(Tensor A, T B) {                                      \
    return NAME(A, A.getNumber(B));                                            \
  }                                                                            \
  template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>  \
  Tensor operator SYMBOL(T A, Tensor B) {                                      \
    return NAME(B.getNumber(A), B);                                            \
  }
YOPI_OPERATOR(+, add)
YOPI_OPERATOR(-, sub)
YOPI_OPERATOR(*, mul)
YOPI_OPERATOR(/, div)
YOPI_OPERATOR(%, rem)
YOPI_OPERATOR(&, bitAnd)
YOPI_OPERATOR(|, bitOr)
YOPI_OPERATOR(^, bitXor)
YOPI_OPERATOR(<<, shl)
YOPI_OPERATOR(>>, shr)
YOPI_OPERATOR(<, lt)
YOPI_OPERATOR(<=, le)
YOPI_OPERATOR(>, gt)
YOPI_OPERATOR(>=, ge)
#undef YOPI_OPERATOR

} // namespace yopi

#endif // YOPI_TENSOR_H
