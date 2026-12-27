/* What numbers of all types are, and what operations mean, in plain C.
   SPDX-License-Identifier: MIT

   This is the reference for the compiler, for types up to 64 bits.  */

#ifndef NUM_H
#define NUM_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>

#include "yopi/Yopi.h"

using namespace yopi;
using std::isfinite;
using std::isinf;
using std::isnan;
using std::signbit;

/* A number.  Integers are in I, extended to 64 bits with their sign, and floats
   are in F, which has each float of up to 64 bits.  */
struct num {
    uint64_t i;
    long double f;
};

static inline bool isreal(ElementType t)
{
    return t.getKind() >= ElementType::IEEE && t != Index;
}

static inline bool hassign(ElementType t)
{
    return t.getKind() != ElementType::Unsigned;
}

/* Return the bits below the width of T.  */
static inline uint64_t mask(ElementType t)
{
    return ~(uint64_t)0 >> (64 - t.getWidth());
}

/* Return X as an integer of type T.  */
static inline uint64_t wrap(ElementType t, uint64_t x)
{
    uint64_t low = x & mask(t);
    bool minus = hassign(t) && low >> (t.getWidth() - 1);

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
static inline long double fit(ElementType t, long double x)
{
    if (t == F80)
        return x;
    if (t == F64)
        return (double)x;
    if (t == F32)
        return (float)x;

    int man = t == F16 ? 10 : 7;

    return fromhalf(tohalf(x, man), man);
}

/* Return the distance of 1 to the next float of type T.  */
static inline double epsilon(ElementType t)
{
    return t == F80   ? 0x1p-63
           : t == F64 ? 0x1p-52
           : t == F32 ? 0x1p-23
           : t == F16 ? 0x1p-10
                         : 0x1p-7;
}

/* Return the distance of X to the next float of type T.  */
static inline long double ulp(ElementType t, long double x)
{
    int least = t == F80 ? -16382 : t == F64 ? -1022 : t == F16 ? -14 : -126;
    int exp = x == 0 || ilogbl(x) < least ? least : ilogbl(x);

    return ldexpl(epsilon(t), exp);
}

/* Memory.  */

/* Return the bits that an element of type T takes.  */
static inline unsigned room(ElementType t)
{
    unsigned bits = 1;

    while (bits < t.getWidth())
        bits *= 2;

    return bits;
}

/* Return the bytes of N elements of type T.  */
static inline size_t bytes(ElementType t, int64_t n)
{
    return ((size_t)n * room(t) + 7) / 8;
}

/* Return element I of the memory P.  */
static inline num load(const void *p, ElementType t, int64_t i)
{
    size_t bit = (size_t)i * room(t);
    uint64_t x = 0;
    size_t size = (room(t) + 7) / 8;
    num v = {0, 0};
    float f;
    double d;

    if (t == F80) {
        memcpy(&v.f, (const char *)p + bit / 8, 10);
        return v;
    }

    memcpy(&x, (const char *)p + bit / 8, size < 8 ? size : 8);
    v.i = wrap(t, x >> bit % 8);

    if (t == F64) {
        memcpy(&d, &x, sizeof d);
        v.f = d;
    } else if (t == F32) {
        memcpy(&f, &x, sizeof f);
        v.f = f;
    } else if (isreal(t)) {
        v.f = fromhalf((unsigned)x, t == F16 ? 10 : 7);
    }

    return v;
}

/* Make V element I of the memory P.  */
static inline void save(void *p, ElementType t, int64_t i, num v)
{
    unsigned bits = room(t);
    size_t bit = (size_t)i * bits;
    char *at = (char *)p + bit / 8;
    float f = (float)v.f;
    double d = (double)v.f;
    uint64_t x = v.i;

    if (t == F80) {
        memcpy(at, &v.f, 10);
        return;
    }

    if (t == F64)
        memcpy(&x, &d, sizeof d);
    else if (t == F32)
        memcpy(&x, &f, sizeof f);
    else if (isreal(t))
        x = tohalf(v.f, t == F16 ? 10 : 7);

    if (bits < 8) {
        unsigned keep = ((1u << bits) - 1) << bit % 8;

        *at = (char)(((unsigned char)*at & ~keep) | (x << bit % 8 & keep));
    } else {
        memcpy(at, &x, bits < 64 ? bits / 8 : 8);
    }
}

/* Return whether A is B, or differs by at most TOL * max (1, |B|).  Exact
   comparisons see the sign of zeros.  */
static inline bool same(ElementType t, num a, num b, double tol)
{
    if (!isreal(t))
        return a.i == b.i;
    if (isnan(a.f) || isnan(b.f))
        return isnan(a.f) && isnan(b.f);
    if (a.f == b.f)
        return tol > 0 || signbit(a.f) == signbit(b.f);

    return fabsl(a.f - b.f) <= tol * fmaxl(1, fabsl(b.f)) && !isinf(a.f);
}

static inline void show(ElementType t, num v)
{
    if (isreal(t))
        printf("%.17Lg", v.f);
    else if (hassign(t))
        printf("%lld", (long long)v.i);
    else
        printf("%llu", (unsigned long long)v.i);
}

/* Operations.  */

static inline num unreal(UnaryOp op, ElementType t, long double x)
{
    long double y = 0;

    switch (op) {
    case UnaryOp::Neg:   y = -x; break;
    case UnaryOp::Abs:   y = fabsl(x); break;
    case UnaryOp::Sqrt:  y = t == F64 ? sqrt((double)x) : sqrtl(x); break;
    case UnaryOp::Exp:   y = expl(x); break;
    case UnaryOp::Log:   y = logl(x); break;
    case UnaryOp::Sin:   y = sinl(x); break;
    case UnaryOp::Cos:   y = cosl(x); break;
    case UnaryOp::Tanh:  y = tanhl(x); break;
    case UnaryOp::Floor: y = floorl(x); break;
    case UnaryOp::Ceil:  y = ceill(x); break;
    case UnaryOp::Round: y = rintl(x); break;
    case UnaryOp::Trunc: y = truncl(x); break;
    case UnaryOp::Rsqrt: y = 1 / sqrtl(x); break;
    case UnaryOp::Cbrt:  y = cbrtl(x); break;
    case UnaryOp::Exp2:  y = exp2l(x); break;
    case UnaryOp::Expm1: y = expm1l(x); break;
    case UnaryOp::Log2:  y = log2l(x); break;
    case UnaryOp::Log10: y = log10l(x); break;
    case UnaryOp::Log1p: y = log1pl(x); break;
    case UnaryOp::Tan:   y = tanl(x); break;
    case UnaryOp::Asin:  y = asinl(x); break;
    case UnaryOp::Acos:  y = acosl(x); break;
    case UnaryOp::Atan:  y = atanl(x); break;
    case UnaryOp::Sinh:  y = sinhl(x); break;
    case UnaryOp::Cosh:  y = coshl(x); break;
    case UnaryOp::Asinh: y = asinhl(x); break;
    case UnaryOp::Acosh: y = acoshl(x); break;
    case UnaryOp::Atanh: y = atanhl(x); break;
    case UnaryOp::Erf:   y = erfl(x); break;
    case UnaryOp::Erfc:  y = erfcl(x); break;
    default: break;
    }

    return num{0, fit(t, y)};
}

/* Return OP of A, of type T.  */
static inline num refun(UnaryOp op, ElementType t, num a)
{
    uint64_t x = a.i;
    unsigned bits = t.getWidth();

    if (op >= UnaryOp::IsNaN)
        return num{op == UnaryOp::IsNaN   ? isnan(a.f)
                     : op == UnaryOp::IsInf ? isinf(a.f) != 0
                                      : isfinite(a.f), 0};
    if (isreal(t))
        return unreal(op, t, a.f);

    switch (op) {
    case UnaryOp::Neg:
        x = -x;
        break;
    case UnaryOp::Not:
        x = ~x;
        break;
    case UnaryOp::Abs:
        x = hassign(t) && (int64_t)x < 0 ? -x : x;
        break;
    case UnaryOp::Clz:
        x &= mask(t);
        x = x ? (uint64_t)__builtin_clzll(x) - (64 - bits) : bits;
        break;
    case UnaryOp::Ctz:
        x &= mask(t);
        x = x ? (uint64_t)__builtin_ctzll(x) : bits;
        break;
    default:
        x = (uint64_t)__builtin_popcountll(x & mask(t));
        break;
    }

    return num{wrap(t, x), 0};
}

/* Return X OP Y for floats, before the result is rounded to 16 or 32 bits.  */
static inline long double binreal(BinaryOp op, ElementType t, long double x,
                                  long double y)
{
    /* More digits in between would round results with 64 bits twice.  */
    bool isdouble = t == F64;
    double a = (double)x, b = (double)y;

    if ((op == BinaryOp::Min || op == BinaryOp::Max) && (isnan(x) || isnan(y)))
        return NAN;

    switch (op) {
    case BinaryOp::Add: return isdouble ? a + b : x + y;
    case BinaryOp::Sub: return isdouble ? a - b : x - y;
    case BinaryOp::Mul: return isdouble ? a * b : x * y;
    case BinaryOp::Div: return isdouble ? a / b : x / y;
    case BinaryOp::Rem: return fmodl(x, y);
    case BinaryOp::Pow: return powl(x, y);
    case BinaryOp::Atan2: return atan2l(x, y);
    case BinaryOp::CopySign: return copysignl(x, y);
    case BinaryOp::Min: return x < y ? x : y;
    default:     return x > y ? x : y;
    }
}

static inline uint64_t binint(BinaryOp op, ElementType t, uint64_t x,
                              uint64_t y)
{
    int64_t a = (int64_t)x, b = (int64_t)y;
    bool sign = hassign(t), less = sign ? a < b : x < y;

    switch (op) {
    case BinaryOp::Add: return x + y;
    case BinaryOp::Sub: return x - y;
    case BinaryOp::Mul: return x * y;
    case BinaryOp::Min: return less ? x : y;
    case BinaryOp::Max: return less ? y : x;
    case BinaryOp::And: return x & y;
    case BinaryOp::Or:  return x | y;
    case BinaryOp::Xor: return x ^ y;
    case BinaryOp::MulHi:
        return sign ? (uint64_t)((__int128)a * b >> t.getWidth())
                    : (uint64_t)((unsigned __int128)x * y >> t.getWidth());
    case BinaryOp::Shl: return x << y;
    case BinaryOp::Shr: return sign ? (uint64_t)(a >> b) : x >> y;

    /* Division by -1 is separate, as C does not define all of them.  */
    case BinaryOp::Div:
        return !sign ? x / y : b == -1 ? -x : (uint64_t)(a / b);
    case BinaryOp::Rem:
        return !sign ? x % y : b == -1 ? 0 : (uint64_t)(a % b);
    default:
        return 0;
    }
}

/* Return whether OP, which is a comparison, is true for A and B.  */
static inline bool compares(BinaryOp op, ElementType t, num a, num b)
{
    bool less = isreal(t)    ? a.f < b.f
                : hassign(t) ? (int64_t)a.i < (int64_t)b.i
                             : a.i < b.i;
    bool equal = isreal(t) ? a.f == b.f : a.i == b.i;

    switch (op) {
    case BinaryOp::Eq: return equal;
    case BinaryOp::Ne: return !equal;
    case BinaryOp::Lt: return less;
    default:    return less || equal;
    }
}

/* Return A OP B, for operands of type T.  */
static inline num refbin(BinaryOp op, ElementType t, num a, num b)
{
    if (op >= BinaryOp::Eq)
        return num{compares(op, t, a, b), 0};
    if (isreal(t))
        return num{0, fit(t, binreal(op, t, a.f, b.f))};

    return num{wrap(t, binint(op, t, a.i, b.i)), 0};
}

/* Return whether the integer type T has the float X after rounding to zero.  */
static inline bool hasreal(ElementType t, long double x)
{
    int bits = (int)t.getWidth() - hassign(t);
    long double y = truncl(x), end = ldexpl(1, bits);

    return y < end && y >= (hassign(t) ? -end : 0);
}

/* Convert A from the type T to the type TO, which has to have it.  */
static inline num refcast(ElementType t, ElementType to, num a)
{
    if (isreal(t) && isreal(to))
        return num{0, fit(to, a.f)};
    if (isreal(t))
        return num{hassign(to) ? (uint64_t)(int64_t)a.f : (uint64_t)a.f, 0};
    if (!isreal(to))
        return num{wrap(to, a.i), 0};

    return num{0, fit(to, hassign(t) ? (long double)(int64_t)a.i
                                       : (long double)a.i)};
}

#endif /* NUM_H */
