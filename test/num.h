/* What numbers of all types are, and what operations mean, in plain C.
   SPDX-License-Identifier: MIT

   This is the reference for the compiler, for types up to 64 bits.  */

#ifndef NUM_H
#define NUM_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "yopi.h"

/* A number.  Integers are in I, extended to 64 bits with their sign, and floats
   are in F, which has each float of up to 64 bits.  */
typedef struct {
    uint64_t i;
    long double f;
} num;

static inline bool isreal(yo_dtype t)
{
    return YO_KINDOF(t) >= YO_KIND_FLOAT && t != YO_INDEX;
}

static inline bool hassign(yo_dtype t)
{
    return YO_KINDOF(t) != YO_KIND_UINT;
}

/* Return the bits below the width of T.  */
static inline uint64_t mask(yo_dtype t)
{
    return ~(uint64_t)0 >> (64 - YO_BITSOF(t));
}

/* Return X as an integer of type T.  */
static inline uint64_t wrap(yo_dtype t, uint64_t x)
{
    uint64_t low = x & mask(t);
    bool minus = hassign(t) && low >> (YO_BITSOF(t) - 1);

    return minus ? low | ~mask(t) : low;
}

/* Floats of 16 bits, of which MAN are for the digits.  */

static inline long double fromhalf(unsigned bits, int man)
{
    int most = (1 << (15 - man)) - 1, bias = most / 2;
    int exp = (int)(bits >> man) & most, low = (int)bits & ((1 << man) - 1);
    long double x;

    if (exp == most)
        x = low ? NAN : INFINITY;
    else if (exp)
        x = ldexpl(low | 1 << man, exp - bias - man);
    else
        x = ldexpl(low, 1 - bias - man);

    return bits >> 15 ? -x : x;
}

static inline unsigned tohalf(long double x, int man)
{
    int most = (1 << (15 - man)) - 1, bias = most / 2, exp;
    unsigned sign = signbit(x) ? 0x8000 : 0, inf = (unsigned)most << man;
    unsigned bits;

    if (isnan(x))
        return inf | 1u << (man - 1);
    if (isinf(x))
        return sign | inf;
    if (x == 0)
        return sign;

    /* X is at least 2 to the power EXP - 1.  */
    frexpl(x, &exp);
    exp += bias - 1;
    if (exp > most)
        return sign | inf;
    if (exp < 1)
        exp = 1;

    /* The highest digit counts as 1 in the exponent.  */
    bits = (unsigned)rintl(ldexpl(fabsl(x), bias + man - exp));
    bits += (unsigned)(exp - 1) << man;

    return sign | (bits < inf ? bits : inf);
}

/* Return X, rounded once to the float type T.  */
static inline long double fit(yo_dtype t, long double x)
{
    if (t == YO_F80)
        return x;
    if (t == YO_F64)
        return (double)x;
    if (t == YO_F32)
        return (float)x;

    int man = t == YO_F16 ? 10 : 7;

    return fromhalf(tohalf(x, man), man);
}

/* Return the distance of 1 to the next float of type T.  */
static inline double epsilon(yo_dtype t)
{
    return t == YO_F80   ? 0x1p-63
           : t == YO_F64 ? 0x1p-52
           : t == YO_F32 ? 0x1p-23
           : t == YO_F16 ? 0x1p-10
                         : 0x1p-7;
}

/* Return the distance of X to the next float of type T.  */
static inline long double ulp(yo_dtype t, long double x)
{
    int least = t == YO_F80 ? -16382 : t == YO_F64 ? -1022 : t == YO_F16 ? -14 : -126;
    int exp = x == 0 || ilogbl(x) < least ? least : ilogbl(x);

    return ldexpl(epsilon(t), exp);
}

/* Memory.  */

/* Return the bits that an element of type T takes.  */
static inline unsigned room(yo_dtype t)
{
    unsigned bits = 1;

    while (bits < YO_BITSOF(t))
        bits *= 2;

    return bits;
}

/* Return the bytes of N elements of type T.  */
static inline size_t bytes(yo_dtype t, int64_t n)
{
    return ((size_t)n * room(t) + 7) / 8;
}

/* Return element I of the memory P.  */
static inline num load(const void *p, yo_dtype t, int64_t i)
{
    size_t bit = (size_t)i * room(t);
    uint64_t x = 0;
    size_t size = (room(t) + 7) / 8;
    num v = {0, 0};
    float f;
    double d;

    if (t == YO_F80) {
        memcpy(&v.f, (const char *)p + bit / 8, 10);
        return v;
    }

    memcpy(&x, (const char *)p + bit / 8, size < 8 ? size : 8);
    v.i = wrap(t, x >> bit % 8);

    if (t == YO_F64) {
        memcpy(&d, &x, sizeof d);
        v.f = d;
    } else if (t == YO_F32) {
        memcpy(&f, &x, sizeof f);
        v.f = f;
    } else if (isreal(t)) {
        v.f = fromhalf((unsigned)x, t == YO_F16 ? 10 : 7);
    }

    return v;
}

/* Make V element I of the memory P.  */
static inline void save(void *p, yo_dtype t, int64_t i, num v)
{
    unsigned bits = room(t);
    size_t bit = (size_t)i * bits;
    char *at = (char *)p + bit / 8;
    float f = (float)v.f;
    double d = (double)v.f;
    uint64_t x = v.i;

    if (t == YO_F80) {
        memcpy(at, &v.f, 10);
        return;
    }

    if (t == YO_F64)
        memcpy(&x, &d, sizeof d);
    else if (t == YO_F32)
        memcpy(&x, &f, sizeof f);
    else if (isreal(t))
        x = tohalf(v.f, t == YO_F16 ? 10 : 7);

    if (bits < 8) {
        unsigned keep = ((1u << bits) - 1) << bit % 8;

        *at = (char)(((unsigned char)*at & ~keep) | (x << bit % 8 & keep));
    } else {
        memcpy(at, &x, bits < 64 ? bits / 8 : 8);
    }
}

/* Return whether A is B, or differs by at most TOL * max (1, |B|).  Exact
   comparisons see the sign of zeros.  */
static inline bool same(yo_dtype t, num a, num b, double tol)
{
    if (!isreal(t))
        return a.i == b.i;
    if (isnan(a.f) || isnan(b.f))
        return isnan(a.f) && isnan(b.f);
    if (a.f == b.f)
        return tol > 0 || signbit(a.f) == signbit(b.f);

    return fabsl(a.f - b.f) <= tol * fmaxl(1, fabsl(b.f)) && !isinf(a.f);
}

static inline void show(yo_dtype t, num v)
{
    if (isreal(t))
        printf("%.17Lg", v.f);
    else if (hassign(t))
        printf("%lld", (long long)v.i);
    else
        printf("%llu", (unsigned long long)v.i);
}

/* Operations.  */

static inline num unreal(enum yo_un op, yo_dtype t, long double x)
{
    long double y = 0;

    switch (op) {
    case YO_NEG:   y = -x; break;
    case YO_ABS:   y = fabsl(x); break;
    case YO_SQRT:  y = t == YO_F64 ? sqrt((double)x) : sqrtl(x); break;
    case YO_EXP:   y = expl(x); break;
    case YO_LOG:   y = logl(x); break;
    case YO_SIN:   y = sinl(x); break;
    case YO_COS:   y = cosl(x); break;
    case YO_TANH:  y = tanhl(x); break;
    case YO_FLOOR: y = floorl(x); break;
    case YO_CEIL:  y = ceill(x); break;
    case YO_ROUND: y = rintl(x); break;
    case YO_TRUNC: y = truncl(x); break;
    case YO_RSQRT: y = 1 / sqrtl(x); break;
    case YO_CBRT:  y = cbrtl(x); break;
    case YO_EXP2:  y = exp2l(x); break;
    case YO_EXPM1: y = expm1l(x); break;
    case YO_LOG2:  y = log2l(x); break;
    case YO_LOG10: y = log10l(x); break;
    case YO_LOG1P: y = log1pl(x); break;
    case YO_TAN:   y = tanl(x); break;
    case YO_ASIN:  y = asinl(x); break;
    case YO_ACOS:  y = acosl(x); break;
    case YO_ATAN:  y = atanl(x); break;
    case YO_SINH:  y = sinhl(x); break;
    case YO_COSH:  y = coshl(x); break;
    case YO_ASINH: y = asinhl(x); break;
    case YO_ACOSH: y = acoshl(x); break;
    case YO_ATANH: y = atanhl(x); break;
    case YO_ERF:   y = erfl(x); break;
    case YO_ERFC:  y = erfcl(x); break;
    default: break;
    }

    return (num){0, fit(t, y)};
}

/* Return OP of A, of type T.  */
static inline num refun(enum yo_un op, yo_dtype t, num a)
{
    uint64_t x = a.i;
    unsigned bits = YO_BITSOF(t);

    if (op >= YO_ISNAN)
        return (num){op == YO_ISNAN   ? isnan(a.f)
                     : op == YO_ISINF ? isinf(a.f) != 0
                                      : isfinite(a.f), 0};
    if (isreal(t))
        return unreal(op, t, a.f);

    switch (op) {
    case YO_NEG:
        x = -x;
        break;
    case YO_NOT:
        x = ~x;
        break;
    case YO_ABS:
        x = hassign(t) && (int64_t)x < 0 ? -x : x;
        break;
    case YO_CLZ:
        x &= mask(t);
        x = x ? (uint64_t)__builtin_clzll(x) - (64 - bits) : bits;
        break;
    case YO_CTZ:
        x &= mask(t);
        x = x ? (uint64_t)__builtin_ctzll(x) : bits;
        break;
    default:
        x = (uint64_t)__builtin_popcountll(x & mask(t));
        break;
    }

    return (num){wrap(t, x), 0};
}

/* Return X OP Y for floats, before the result is rounded to 16 or 32 bits.  */
static inline long double binreal(enum yo_bin op, yo_dtype t, long double x,
                                  long double y)
{
    /* More digits in between would round results with 64 bits twice.  */
    bool isdouble = t == YO_F64;
    double a = (double)x, b = (double)y;

    if ((op == YO_MIN || op == YO_MAX) && (isnan(x) || isnan(y)))
        return NAN;

    switch (op) {
    case YO_ADD: return isdouble ? a + b : x + y;
    case YO_SUB: return isdouble ? a - b : x - y;
    case YO_MUL: return isdouble ? a * b : x * y;
    case YO_DIV: return isdouble ? a / b : x / y;
    case YO_REM: return fmodl(x, y);
    case YO_POW: return powl(x, y);
    case YO_ATAN2: return atan2l(x, y);
    case YO_COPYSIGN: return copysignl(x, y);
    case YO_MIN: return x < y ? x : y;
    default:     return x > y ? x : y;
    }
}

static inline uint64_t binint(enum yo_bin op, yo_dtype t, uint64_t x,
                              uint64_t y)
{
    int64_t a = (int64_t)x, b = (int64_t)y;
    bool sign = hassign(t), less = sign ? a < b : x < y;

    switch (op) {
    case YO_ADD: return x + y;
    case YO_SUB: return x - y;
    case YO_MUL: return x * y;
    case YO_MIN: return less ? x : y;
    case YO_MAX: return less ? y : x;
    case YO_AND: return x & y;
    case YO_OR:  return x | y;
    case YO_XOR: return x ^ y;
    case YO_MULHI:
        return sign ? (uint64_t)((__int128)a * b >> YO_BITSOF(t))
                    : (uint64_t)((unsigned __int128)x * y >> YO_BITSOF(t));
    case YO_SHL: return x << y;
    case YO_SHR: return sign ? (uint64_t)(a >> b) : x >> y;

    /* Division by -1 is separate, as C does not define all of them.  */
    case YO_DIV:
        return !sign ? x / y : b == -1 ? -x : (uint64_t)(a / b);
    case YO_REM:
        return !sign ? x % y : b == -1 ? 0 : (uint64_t)(a % b);
    default:
        return 0;
    }
}

/* Return whether OP, which is a comparison, is true for A and B.  */
static inline bool compares(enum yo_bin op, yo_dtype t, num a, num b)
{
    bool less = isreal(t)    ? a.f < b.f
                : hassign(t) ? (int64_t)a.i < (int64_t)b.i
                             : a.i < b.i;
    bool equal = isreal(t) ? a.f == b.f : a.i == b.i;

    switch (op) {
    case YO_EQ: return equal;
    case YO_NE: return !equal;
    case YO_LT: return less;
    default:    return less || equal;
    }
}

/* Return A OP B, for operands of type T.  */
static inline num refbin(enum yo_bin op, yo_dtype t, num a, num b)
{
    if (op >= YO_EQ)
        return (num){compares(op, t, a, b), 0};
    if (isreal(t))
        return (num){0, fit(t, binreal(op, t, a.f, b.f))};

    return (num){wrap(t, binint(op, t, a.i, b.i)), 0};
}

/* Return whether the integer type T has the float X after rounding to zero.  */
static inline bool hasreal(yo_dtype t, long double x)
{
    int bits = (int)YO_BITSOF(t) - hassign(t);
    long double y = truncl(x), end = ldexpl(1, bits);

    return y < end && y >= (hassign(t) ? -end : 0);
}

/* Convert A from the type T to the type TO, which has to have it.  */
static inline num refcast(yo_dtype t, yo_dtype to, num a)
{
    if (isreal(t) && isreal(to))
        return (num){0, fit(to, a.f)};
    if (isreal(t))
        return (num){hassign(to) ? (uint64_t)(int64_t)a.f : (uint64_t)a.f, 0};
    if (!isreal(to))
        return (num){wrap(to, a.i), 0};

    return (num){0, fit(to, hassign(t) ? (long double)(int64_t)a.i
                                       : (long double)a.i)};
}

#endif /* NUM_H */
