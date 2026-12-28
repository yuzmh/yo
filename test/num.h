/* num.h - Numbers of every type.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   This is the reference for the compiler, for types up to 64 bits.  */

#ifndef NUM_H
#define NUM_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "ops.h"

using std::isfinite;
using std::isinf;
using std::isnan;
using std::signbit;

/* A number.  Integers are in I, extended to 64 bits with their sign, and
   floats are in F, which has each float of up to 64 bits.  */
struct num
{
    uint64_t i;

    long double f;
};

typedef struct num num_t;

/* Return whether T is a float type.  */
static inline bool
isreal (yo_type_t t)
{
    return (t >> 24) >= 3 && t != yo_index;
}

/* Return whether numbers of T have a sign.  */
static inline bool
hassign (yo_type_t t)
{
    return (t >> 24) != 1;
}

/* Return the bits below the width of T.  */
static inline uint64_t
mask (yo_type_t t)
{
    return ~UINT64_C (0) >> (64 - yo_width (t));
}

/* Return X as an integer of type T.  */
static inline uint64_t
wrap (yo_type_t t, uint64_t x)
{
    uint64_t low = x & mask (t);
    bool minus = hassign (t) && low >> (yo_width (t) - 1);

    return minus ? low | ~mask (t) : low;
}

/* Floats of 16 bits, of which MAN are for the digits.  */

/* Return the float of 16 bits BITS, of which MAN are for the digits.  */
static inline long double
fromhalf (unsigned bits, int man)
{
    int most = (1 << (15 - man)) - 1, bias = most / 2;
    int exp = bits >> man & most, low = bits & ((1 << man) - 1);

    long double x;

    if (exp == most)
        x = low ? NAN : INFINITY;
    else if (exp)
        x = ldexpl (low | 1 << man, exp - bias - man);
    else
        x = ldexpl (low, 1 - bias - man);

    return bits >> 15 ? -x : x;
}

/* Return X as a float of 16 bits with MAN for the digits.  */
static inline unsigned
tohalf (long double x, int man)
{
    int most = (1 << (15 - man)) - 1, bias = most / 2, exp;
    unsigned sign = signbit (x) ? 0x8000 : 0, inf = most << man;
    unsigned bits;

    if (isnan (x))
        return inf | 1u << (man - 1);

    if (isinf (x))
        return sign | inf;

    if (x == 0)
        return sign;

    /* X is at least 2 to the power EXP - 1.  */
    frexpl (x, &exp);
    exp += bias - 1;

    if (exp > most)
        return sign | inf;

    if (exp < 1)
        exp = 1;

    /* The highest digit counts as 1 in the exponent.  */
    bits = rintl (ldexpl (fabsl (x), bias + man - exp));
    bits += (exp - 1) << man;

    return sign | (bits < inf ? bits : inf);
}

/* Return X, rounded once to the float type T.  */
static inline long double
fit (yo_type_t t, long double x)
{
    double d = x;
    float s = x;
    int man = t == yo_f16 ? 10 : 7;

    if (t == yo_f80)
        return x;

    if (t == yo_f64)
        return d;

    if (t == yo_f32)
        return s;

    return fromhalf (tohalf (x, man), man);
}

/* Return the distance of 1 to the next float of type T.  */
static inline double
epsilon (yo_type_t t)
{
    return t == yo_f80   ? 0x1p-63
           : t == yo_f64 ? 0x1p-52
           : t == yo_f32 ? 0x1p-23
           : t == yo_f16 ? 0x1p-10
                         : 0x1p-7;
}

/* Return the distance of X to the next float of type T.  */
static inline long double
ulp (yo_type_t t, long double x)
{
    int least = t == yo_f80   ? -16382
                : t == yo_f64 ? -1022
                : t == yo_f16 ? -14
                              : -126;

    int exp = x == 0 || ilogbl (x) < least ? least : ilogbl (x);

    return ldexpl (epsilon (t), exp);
}

/* Memory.  */

/* Return the bits that an element of type T takes.  */
static inline unsigned
room (yo_type_t t)
{
    unsigned bits = 1;

    while (bits < yo_width (t))
        bits *= 2;

    return bits;
}

/* Return the bytes of N elements of type T.  */
static inline size_t
bytes (yo_type_t t, int64_t n)
{
    return (n * room (t) + 7) / 8;
}

/* Return element I of the memory P.  */
static inline num_t
load (const void *p, yo_type_t t, int64_t i)
{
    size_t bit = i * room (t), size = (room (t) + 7) / 8;
    const char *at = static_cast<const char *> (p) + bit / 8;
    uint64_t x = 0;
    num_t v = { 0, 0 };
    float s;
    double d;

    if (t == yo_f80)
    {
        memcpy (&v.f, at, 10);

        return v;
    }

    memcpy (&x, at, size < 8 ? size : 8);
    v.i = wrap (t, x >> bit % 8);

    if (t == yo_f64)
    {
        memcpy (&d, &x, sizeof d);
        v.f = d;
    }
    else if (t == yo_f32)
    {
        memcpy (&s, &x, sizeof s);
        v.f = s;
    }
    else if (isreal (t))
    {
        v.f = fromhalf (x, t == yo_f16 ? 10 : 7);
    }

    return v;
}

/* Make V element I of the memory P.  */
static inline void
save (void *p, yo_type_t t, int64_t i, num_t v)
{
    unsigned bits = room (t);
    size_t bit = i * bits;
    char *at = static_cast<char *> (p) + bit / 8;
    float s = v.f;
    double d = v.f;
    uint64_t x = v.i;

    if (t == yo_f80)
    {
        memcpy (at, &v.f, 10);

        return;
    }

    if (t == yo_f64)
        memcpy (&x, &d, sizeof d);
    else if (t == yo_f32)
        memcpy (&x, &s, sizeof s);
    else if (isreal (t))
        x = tohalf (v.f, t == yo_f16 ? 10 : 7);

    if (bits < 8)
    {
        unsigned keep = ((1u << bits) - 1) << bit % 8;

        *at = (*at & ~keep) | (x << bit % 8 & keep);
    }
    else
    {
        memcpy (at, &x, bits < 64 ? bits / 8 : 8);
    }
}

/* Return whether A is B, or differs by at most TOL * max (1, |B|).  Exact
   comparisons see the sign of zeros.  */
static inline bool
same (yo_type_t t, num_t a, num_t b, double tol)
{
    if (!isreal (t))
        return a.i == b.i;

    if (isnan (a.f) || isnan (b.f))
        return isnan (a.f) && isnan (b.f);

    if (a.f == b.f)
        return tol > 0 || signbit (a.f) == signbit (b.f);

    return fabsl (a.f - b.f) <= tol * fmaxl (1, fabsl (b.f)) && !isinf (a.f);
}

/* Print V as a number of type T.  */
static inline void
show (yo_type_t t, num_t v)
{
    long long i = v.i;
    unsigned long long u = v.i;

    if (isreal (t))
        printf ("%.17Lg", v.f);
    else if (hassign (t))
        printf ("%lld", i);
    else
        printf ("%llu", u);
}

/* Operations.  */

/* Return -X.  */
static inline long double
minus (long double x)
{
    return -x;
}

/* Return 1 / sqrt (X).  */
static inline long double
invsqrt (long double x)
{
    return 1 / sqrtl (x);
}

/* Return OP of A, of type T.  */
static inline num_t
apply1 (yo_unop_t op, yo_type_t t, num_t a)
{
    /* In the order of yo_unop, up to erfc.  */
    static long double (*const math[]) (long double)
        = { minus, nullptr, fabsl,  nullptr, sqrtl,  expl,   logl,    sinl,
            cosl,  tanhl,   floorl, ceill,   rintl,  truncl, invsqrt, cbrtl,
            exp2l, expm1l,  log2l,  log10l,  log1pl, tanl,   asinl,   acosl,
            atanl, sinhl,   coshl,  asinhl,  acoshl, atanhl, erfl,    erfcl };

    uint64_t x = a.i;
    uint64_t width = yo_width (t);

    if (op == yo_op_isnan)
        return { isnan (a.f), 0 };

    if (op == yo_op_isinf)
        return { isinf (a.f) != 0, 0 };

    if (op == yo_op_isfinite)
        return { isfinite (a.f), 0 };

    if (isreal (t))
    {
        double d = a.f;

        return { 0, fit (t, op == yo_op_sqrt && t == yo_f64 ? sqrt (d)
                                                            : math[op](a.f)) };
    }

    switch (op)
    {
    case yo_op_neg:
        x = -x;
        break;
    case yo_op_not:
        x = ~x;
        break;
    case yo_op_abs:
        x = hassign (t) && x >> 63 ? -x : x;
        break;
    case yo_op_clz:
        x &= mask (t);
        x = x ? __builtin_clzll (x) - (64 - width) : width;
        break;
    case yo_op_ctz:
        x &= mask (t);
        x = x ? __builtin_ctzll (x) : width;
        break;
    default:
        x = __builtin_popcountll (x & mask (t));
        break;
    }

    return { wrap (t, x), 0 };
}

/* Return X OP Y for floats, before the result is rounded to 16 or 32 bits.  */
static inline long double
realop (yo_binop_t op, yo_type_t t, long double x, long double y)
{
    /* More digits in between would round results with 64 bits twice.  */
    bool isdouble = t == yo_f64;
    double a = x, b = y;

    if ((op == yo_op_min || op == yo_op_max) && (isnan (x) || isnan (y)))
        return NAN;

    switch (op)
    {
    case yo_op_add:
        return isdouble ? a + b : x + y;
    case yo_op_sub:
        return isdouble ? a - b : x - y;
    case yo_op_mul:
        return isdouble ? a * b : x * y;
    case yo_op_div:
        return isdouble ? a / b : x / y;
    case yo_op_rem:
        return fmodl (x, y);
    case yo_op_pow:
        return powl (x, y);
    case yo_op_atan2:
        return atan2l (x, y);
    case yo_op_copysign:
        return copysignl (x, y);
    case yo_op_min:
        return x < y ? x : y;
    default:
        return x > y ? x : y;
    }
}

/* Return X OP Y for integers of type T, before the result is wrapped.  */
static inline uint64_t
intop (yo_binop_t op, yo_type_t t, uint64_t x, uint64_t y)
{
    int64_t a = x, b = y;
    __int128 wide = a;
    unsigned __int128 uwide = x;
    bool sign = hassign (t), less = sign ? a < b : x < y;

    switch (op)
    {
    case yo_op_add:
        return x + y;
    case yo_op_sub:
        return x - y;
    case yo_op_mul:
        return x * y;
    case yo_op_min:
        return less ? x : y;
    case yo_op_max:
        return less ? y : x;
    case yo_op_and:
        return x & y;
    case yo_op_or:
        return x | y;
    case yo_op_xor:
        return x ^ y;
    case yo_op_mulhi:
        wide = wide * b >> yo_width (t);
        uwide = uwide * y >> yo_width (t);

        if (sign)
            return wide;

        return uwide;
    case yo_op_shl:
        return x << y;
    case yo_op_shr:
        if (sign)
            return a >> b;

        return x >> y;

    /* Division by -1 is separate, as C does not define all of them.  */
    case yo_op_div:
        if (!sign)
            return x / y;

        if (b == -1)
            return -x;

        return a / b;
    case yo_op_rem:
        if (!sign)
            return x % y;

        if (b == -1)
            return 0;

        return a % b;
    default:
        return 0;
    }
}

/* Return whether OP, which is a comparison, is true for A and B.  */
static inline bool
compares (yo_binop_t op, yo_type_t t, num_t a, num_t b)
{
    int64_t i = a.i, j = b.i;
    bool less = isreal (t) ? a.f < b.f : hassign (t) ? i < j : a.i < b.i;

    bool equal = isreal (t) ? a.f == b.f : a.i == b.i;

    switch (op)
    {
    case yo_op_eq:
        return equal;
    case yo_op_ne:
        return !equal;
    case yo_op_lt:
        return less;
    default:
        return less || equal;
    }
}

/* Return A OP B, for operands of type T.  */
static inline num_t
apply2 (yo_binop_t op, yo_type_t t, num_t a, num_t b)
{
    if (op >= yo_op_eq)
        return { compares (op, t, a, b), 0 };

    if (isreal (t))
        return { 0, fit (t, realop (op, t, a.f, b.f)) };

    return { wrap (t, intop (op, t, a.i, b.i)), 0 };
}

/* Return whether the integer type T has the float X after rounding to
   zero.  */
static inline bool
hasreal (yo_type_t t, long double x)
{
    int bits = yo_width (t) - hassign (t);

    long double y = truncl (x), end = ldexpl (1, bits);

    return y < end && y >= (hassign (t) ? -end : 0);
}

/* Convert A from the type T to the type TO, which has to have it.  */
static inline num_t
convert (yo_type_t t, yo_type_t to, num_t a)
{
    int64_t i = a.i;

    long double x = hassign (t) ? static_cast<long double> (i) : a.i;

    if (isreal (t) && isreal (to))
        return { 0, fit (to, a.f) };

    if (!isreal (t))
        return isreal (to) ? num_t{ 0, fit (to, x) }
                           : num_t{ wrap (to, a.i), 0 };

    num_t r = { 0, 0 };

    if (hassign (to))
    {
        i = a.f;
        r.i = i;
    }
    else
    {
        r.i = a.f;
    }

    return r;
}

#endif /* NUM_H */
