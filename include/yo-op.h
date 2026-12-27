/* Operations on symbolic values.
   SPDX-License-Identifier: MIT

   A value is a tensor, or a scalar that may depend on axes.  Operations work on
   each element.  Both operands have the same type, and the same shape unless
   one of them is a scalar without axes.

   The order of a reduction is not defined, and a product may be joined with a
   sum without rounding in between.  Apart from that, floats follow IEEE 754.
   Integers wrap around, but positions of type YO_INDEX must not overflow.  */

#ifndef YO_OP_H
#define YO_OP_H

#include "yo-type.h"

YO_BEGIN

/* Operations with one operand, for yo_unary.  */
enum yo_un {
    YO_NEG,    /* The negative number.  */
    YO_NOT,    /* All bits inverted, for integers.  */
    YO_ABS,    /* The absolute value.  */
    YO_POPCNT, /* The number of bits that are 1, for integers.  */
    YO_SQRT,   /* The square root, and the following, for floats.  */
    YO_EXP,
    YO_LOG,
    YO_SIN,
    YO_COS,
    YO_TANH,
    YO_FLOOR,
    YO_CEIL,
    YO_ROUND,  /* The nearest integer, and the even one of two.  */
    YO_TRUNC,  /* Rounds to zero.  */
    YO_RSQRT,  /* 1 / sqrt (A).  */
    YO_CBRT,
    YO_EXP2,
    YO_EXPM1,  /* exp (A) - 1.  */
    YO_LOG2,
    YO_LOG10,
    YO_LOG1P,  /* log (1 + A).  */
    YO_TAN,
    YO_ASIN,
    YO_ACOS,
    YO_ATAN,
    YO_SINH,
    YO_COSH,
    YO_ASINH,
    YO_ACOSH,
    YO_ATANH,
    YO_ERF,    /* The error function.  */
    YO_ERFC,   /* 1 - erf (A).  */
    YO_CLZ,    /* The zeros above the highest 1, for integers.  */
    YO_CTZ,    /* The zeros below the lowest 1, for integers.  */
    YO_ISNAN,  /* This and the following take floats, and return YO_BOOL.  */
    YO_ISINF,
    YO_ISFINITE
};

/* Operations with two operands, for yo_binary.  Those marked with R also work
   with yo_reduce and yo_update.  */
enum yo_bin {
    YO_ADD, /* R.  */
    YO_MUL, /* R.  */
    YO_MIN, /* R.  NaN if an operand is NaN.  */
    YO_MAX, /* R.  NaN if an operand is NaN.  */
    YO_AND, /* R, for integers.  */
    YO_OR,  /* R, for integers.  */
    YO_XOR, /* R, for integers.  */
    YO_SUB,
    YO_DIV, /* Rounds to zero for integers.  */
    YO_REM, /* Has the sign of the first operand.  */
    YO_SHL, /* For integers.  The distance is below the width.  */
    YO_SHR, /* Copies the sign bit of signed integers.  */
    YO_MULHI,    /* The upper half of the whole product, for integers.  */
    YO_POW,      /* A to the power of B, and the following, for floats.  */
    YO_ATAN2,    /* The angle of the point (B, A).  */
    YO_COPYSIGN, /* The size of A with the sign of B.  */
    YO_EQ,  /* This and the following return YO_BOOL.  */
    YO_NE,
    YO_LT,
    YO_LE
};

/* Return OP of A.  */
YO_API yo_ten *yo_unary(enum yo_un op, yo_ten *a);

/* Return A OP B.  It is a mistake that YoPi does not find if an integer is
   divided by zero, or if the quotient of two integers does not fit into their
   type.  */
YO_API yo_ten *yo_binary(enum yo_bin op, yo_ten *a, yo_ten *b);

/* Return A where C is true, and B elsewhere.  C has type YO_BOOL.  */
YO_API yo_ten *yo_select(yo_ten *c, yo_ten *a, yo_ten *b);

/* Return A * B + C for floats, rounded once.  */
YO_API yo_ten *yo_fma(yo_ten *a, yo_ten *b, yo_ten *c);

/* Convert A to type T.  Integers keep their lowest bits.  Floats become
   integers by rounding to zero, and the result is not certain if it does not
   fit into T.  */
YO_API yo_ten *yo_cast(yo_ten *a, yo_dtype t);

/* Return the bits of A as type T, which has the same width.  */
YO_API yo_ten *yo_bits(yo_ten *a, yo_dtype t);

/* Return the number V as a scalar of the type of LIKE.  */
YO_API yo_ten *yo_int(yo_ten *like, int64_t v);
YO_API yo_ten *yo_float(yo_ten *like, double v);

/* Return the element of A at the N positions IDX.  If A is memory, the result
   also names the place for yo_store and yo_update.

   Positions must be inside of the shape.  YoPi checks this only for those
   whose range it knows when the kernel is built.  */
YO_API yo_ten *yo_atn(yo_ten *a, int n, yo_ten *const *idx);

/* yo_at (a, i, j, ...) is yo_atn with the positions as a list.  */
#define yo_at(a, ...) yo_atn(a, YO_TENS(__VA_ARGS__))

/* Return the tensor whose element at the N axes AXES is V.  */
YO_API yo_ten *yo_bindn(yo_ten *v, int n, yo_ten *const *axes);

/* yo_bind (v, i, j, ...) is yo_bindn with the axes as a list.  */
#define yo_bind(v, ...) yo_bindn(v, YO_TENS(__VA_ARGS__))

/* Combine V over the N axes AXES with OP.  */
YO_API yo_ten *yo_reducen(enum yo_bin op, yo_ten *v, int n,
                          yo_ten *const *axes);

/* yo_reduce (op, v, k, ...) is yo_reducen with the axes as a list.  */
#define yo_reduce(op, v, ...) yo_reducen(op, v, YO_TENS(__VA_ARGS__))

/* Store V into A, which is memory of a kernel, or an element of it.  Uses of
   the memory after this see the new value, while values that were read before
   keep the old one.

   All axes that V depends on have to be in the positions of A.  If two indices
   lead to the same place, one of the values stays.  */
YO_API void yo_store(yo_ten *a, yo_ten *v);

/* Combine the element A of memory with V by OP, for all indices.  Any number
   of indices may lead to the same place.  */
YO_API void yo_update(enum yo_bin op, yo_ten *a, yo_ten *v);

/* Return the type of the elements of A, or 0 if A is NULL.  */
YO_API YO_PURE yo_dtype yo_typeof(const yo_ten *a);

/* Return the number of dimensions of A, or -1 if A is NULL.  */
YO_API YO_PURE int yo_rank(const yo_ten *a);

/* Return the length of dimension I of A, or -1 if there is none.  */
YO_API YO_PURE int64_t yo_dim(const yo_ten *a, int i);

/* Short names for the operations above.  */

#define YO_UNARY(name, op)                                                     \
    YO_INLINE yo_ten *name(yo_ten *a)                                          \
    {                                                                          \
        return yo_unary(op, a);                                                \
    }

#define YO_BINARY(name, op)                                                    \
    YO_INLINE yo_ten *name(yo_ten *a, yo_ten *b)                               \
    {                                                                          \
        return yo_binary(op, a, b);                                            \
    }

YO_UNARY(yo_neg, YO_NEG)
YO_UNARY(yo_not, YO_NOT)
YO_UNARY(yo_abs, YO_ABS)
YO_UNARY(yo_popcnt, YO_POPCNT)
YO_UNARY(yo_sqrt, YO_SQRT)
YO_UNARY(yo_exp, YO_EXP)
YO_UNARY(yo_log, YO_LOG)
YO_UNARY(yo_sin, YO_SIN)
YO_UNARY(yo_cos, YO_COS)
YO_UNARY(yo_tanh, YO_TANH)
YO_UNARY(yo_floor, YO_FLOOR)
YO_UNARY(yo_ceil, YO_CEIL)
YO_UNARY(yo_round, YO_ROUND)
YO_UNARY(yo_trunc, YO_TRUNC)
YO_UNARY(yo_rsqrt, YO_RSQRT)
YO_UNARY(yo_cbrt, YO_CBRT)
YO_UNARY(yo_exp2, YO_EXP2)
YO_UNARY(yo_expm1, YO_EXPM1)
YO_UNARY(yo_log2, YO_LOG2)
YO_UNARY(yo_log10, YO_LOG10)
YO_UNARY(yo_log1p, YO_LOG1P)
YO_UNARY(yo_tan, YO_TAN)
YO_UNARY(yo_asin, YO_ASIN)
YO_UNARY(yo_acos, YO_ACOS)
YO_UNARY(yo_atan, YO_ATAN)
YO_UNARY(yo_sinh, YO_SINH)
YO_UNARY(yo_cosh, YO_COSH)
YO_UNARY(yo_asinh, YO_ASINH)
YO_UNARY(yo_acosh, YO_ACOSH)
YO_UNARY(yo_atanh, YO_ATANH)
YO_UNARY(yo_erf, YO_ERF)
YO_UNARY(yo_erfc, YO_ERFC)
YO_UNARY(yo_clz, YO_CLZ)
YO_UNARY(yo_ctz, YO_CTZ)
YO_UNARY(yo_isnan, YO_ISNAN)
YO_UNARY(yo_isinf, YO_ISINF)
YO_UNARY(yo_isfinite, YO_ISFINITE)

YO_BINARY(yo_add, YO_ADD)
YO_BINARY(yo_sub, YO_SUB)
YO_BINARY(yo_mul, YO_MUL)
YO_BINARY(yo_div, YO_DIV)
YO_BINARY(yo_rem, YO_REM)
YO_BINARY(yo_min, YO_MIN)
YO_BINARY(yo_max, YO_MAX)
YO_BINARY(yo_and, YO_AND)
YO_BINARY(yo_or, YO_OR)
YO_BINARY(yo_xor, YO_XOR)
YO_BINARY(yo_shl, YO_SHL)
YO_BINARY(yo_shr, YO_SHR)
YO_BINARY(yo_mulhi, YO_MULHI)
YO_BINARY(yo_pow, YO_POW)
YO_BINARY(yo_atan2, YO_ATAN2)
YO_BINARY(yo_copysign, YO_COPYSIGN)
YO_BINARY(yo_eq, YO_EQ)
YO_BINARY(yo_ne, YO_NE)
YO_BINARY(yo_lt, YO_LT)
YO_BINARY(yo_le, YO_LE)

/* A > B and A >= B are the comparisons above with swapped operands.  */
YO_INLINE yo_ten *yo_gt(yo_ten *a, yo_ten *b)
{
    return yo_binary(YO_LT, b, a);
}

YO_INLINE yo_ten *yo_ge(yo_ten *a, yo_ten *b)
{
    return yo_binary(YO_LE, b, a);
}

/* Return A, but at least LO and at most HI.  */
YO_INLINE yo_ten *yo_clamp(yo_ten *a, yo_ten *lo, yo_ten *hi)
{
    return yo_min(yo_max(a, lo), hi);
}

#undef YO_UNARY
#undef YO_BINARY

YO_END

#endif /* YO_OP_H */
