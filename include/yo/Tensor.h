//===- Tensor.h - Symbolic values -------------------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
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

#ifndef YO_TENSOR_H
#define YO_TENSOR_H

#include "yo/Compiler.h"
#include "yo/ElementType.h"
#include "yo/ListRef.h"
#include <type_traits>

namespace yo {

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
class YO_ABI Tensor {
public:
  Tensor() = default;
  explicit Tensor(detail::TensorImpl *Impl) : Impl(Impl) {}

  explicit operator bool() const { return Impl; }

  /// Return the type of the elements, which is invalid for a null value.
  ElementType getElementType() const;

  /// Return the number of dimensions, or -1 for a null value.
  int getRank() const;

  /// Return the length of dimension \p I, or -1 if there is none.
  int64_t getDimSize(int I) const;

  /// Return the lengths of all dimensions. The list lives as long as the value.
  ListRef<int64_t> getShape() const;

  /// Return the number of elements, or 0 for a null value.
  int64_t getNumElements() const;

  /// Return the element at \p Positions. If this is memory, the result also
  /// names the place for store and update.
  ///
  /// Positions must be inside of the shape. Yo checks this only for those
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

YO_ABI Tensor unary(UnaryOp Op, Tensor A);

/// It is a mistake that Yo does not find if an integer is divided by zero, or
/// if the quotient of two integers does not fit into their type.
YO_ABI Tensor binary(BinaryOp Op, Tensor A, Tensor B);

/// Return \p A where \p Condition is true, and \p B elsewhere.
YO_ABI Tensor select(Tensor Condition, Tensor A, Tensor B);

/// Return A * B + C for floats, rounded once.
YO_ABI Tensor fma(Tensor A, Tensor B, Tensor C);

/// Convert \p A to type \p Ty. Integers keep their lowest bits. Floats become
/// integers by rounding to zero, and the result is not certain if it does not
/// fit into the type.
YO_ABI Tensor cast(Tensor A, ElementType Ty);

/// Return the bits of \p A as type \p Ty, which has the same width.
YO_ABI Tensor bitCast(Tensor A, ElementType Ty);

/// Return the tensor whose element at the axes \p Axes is \p V.
YO_ABI Tensor bind(Tensor V, ListRef<Tensor> Axes);

/// Combine \p V over the axes \p Axes with \p Op.
YO_ABI Tensor reduce(BinaryOp Op, Tensor V, ListRef<Tensor> Axes);

/// Store \p V into \p Place, which is memory of a kernel, or an element of it.
/// Uses of the memory after this see the new value, while values that were read
/// before keep the old one.
///
/// All axes that the value depends on have to be in the positions of the place.
/// If two indices lead to the same place, one of the values stays.
YO_ABI void store(Tensor Place, Tensor V);

/// Combine the element \p Place of memory with \p V by \p Op, for all indices.
/// Any number of indices may lead to the same place.
YO_ABI void update(BinaryOp Op, Tensor Place, Tensor V);

/// Do the same only for the indices where \p Condition is true. The position of
/// the others may be outside of the memory if several indices may lead to one
/// place, as with positions that come from memory.
YO_ABI void storeIf(Tensor Condition, Tensor Place, Tensor V);
YO_ABI void updateIf(BinaryOp Op, Tensor Condition, Tensor Place, Tensor V);

//===----------------------------------------------------------------------===//
// Short names
//===----------------------------------------------------------------------===//

#define YO_UNARY(NAME, OP)                                                     \
  inline Tensor NAME(Tensor A) { return unary(UnaryOp::OP, A); }
YO_UNARY(neg, Neg)
YO_UNARY(bitNot, Not)
YO_UNARY(abs, Abs)
YO_UNARY(popCount, PopCount)
YO_UNARY(sqrt, Sqrt)
YO_UNARY(exp, Exp)
YO_UNARY(log, Log)
YO_UNARY(sin, Sin)
YO_UNARY(cos, Cos)
YO_UNARY(tanh, Tanh)
YO_UNARY(floor, Floor)
YO_UNARY(ceil, Ceil)
YO_UNARY(round, Round)
YO_UNARY(trunc, Trunc)
YO_UNARY(rsqrt, Rsqrt)
YO_UNARY(cbrt, Cbrt)
YO_UNARY(exp2, Exp2)
YO_UNARY(expm1, Expm1)
YO_UNARY(log2, Log2)
YO_UNARY(log10, Log10)
YO_UNARY(log1p, Log1p)
YO_UNARY(tan, Tan)
YO_UNARY(asin, Asin)
YO_UNARY(acos, Acos)
YO_UNARY(atan, Atan)
YO_UNARY(sinh, Sinh)
YO_UNARY(cosh, Cosh)
YO_UNARY(asinh, Asinh)
YO_UNARY(acosh, Acosh)
YO_UNARY(atanh, Atanh)
YO_UNARY(erf, Erf)
YO_UNARY(erfc, Erfc)
YO_UNARY(clz, Clz)
YO_UNARY(ctz, Ctz)
YO_UNARY(isNaN, IsNaN)
YO_UNARY(isInf, IsInf)
YO_UNARY(isFinite, IsFinite)
#undef YO_UNARY

#define YO_BINARY(NAME, OP)                                                    \
  inline Tensor NAME(Tensor A, Tensor B) { return binary(BinaryOp::OP, A, B); }
YO_BINARY(add, Add)
YO_BINARY(mul, Mul)
YO_BINARY(min, Min)
YO_BINARY(max, Max)
YO_BINARY(bitAnd, And)
YO_BINARY(bitOr, Or)
YO_BINARY(bitXor, Xor)
YO_BINARY(sub, Sub)
YO_BINARY(div, Div)
YO_BINARY(rem, Rem)
YO_BINARY(shl, Shl)
YO_BINARY(shr, Shr)
YO_BINARY(mulHi, MulHi)
YO_BINARY(pow, Pow)
YO_BINARY(atan2, Atan2)
YO_BINARY(copySign, CopySign)
YO_BINARY(eq, Eq)
YO_BINARY(ne, Ne)
YO_BINARY(lt, Lt)
YO_BINARY(le, Le)
#undef YO_BINARY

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
#define YO_OPERATOR(SYMBOL, NAME)                                              \
  inline Tensor operator SYMBOL(Tensor A, Tensor B) { return NAME(A, B); }     \
  template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>  \
  Tensor operator SYMBOL(Tensor A, T B) {                                      \
    return NAME(A, A.getNumber(B));                                            \
  }                                                                            \
  template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>  \
  Tensor operator SYMBOL(T A, Tensor B) {                                      \
    return NAME(B.getNumber(A), B);                                            \
  }
YO_OPERATOR(+, add)
YO_OPERATOR(-, sub)
YO_OPERATOR(*, mul)
YO_OPERATOR(/, div)
YO_OPERATOR(%, rem)
YO_OPERATOR(&, bitAnd)
YO_OPERATOR(|, bitOr)
YO_OPERATOR(^, bitXor)
YO_OPERATOR(<<, shl)
YO_OPERATOR(>>, shr)
YO_OPERATOR(<, lt)
YO_OPERATOR(<=, le)
YO_OPERATOR(>, gt)
YO_OPERATOR(>=, ge)
#undef YO_OPERATOR

} // namespace yo

#endif // YO_TENSOR_H
