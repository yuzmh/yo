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
#include <iterator>

#include "ops.h"

using std::isfinite;
using std::isinf;
using std::isnan;
using std::signbit;

/* A number.  Integers are in I, extended to 64 bits with their sign, and
   floats are in F, which has each float of up to 64 bits.  */
struct Num
{
    uint64_t I;
    long double F;
};

static inline bool
isReal (yo_type_t T)
{
    return (T >> 24) >= 3 && T != yo_index;
}

static inline bool
hasSign (yo_type_t T)
{
    return (T >> 24) != 1;
}

/* Return the bits below the width of T.  */
static inline uint64_t
mask (yo_type_t T)
{
    return ~(uint64_t)0 >> (64 - yo_width (T));
}

/* Return X as an integer of type T.  */
static inline uint64_t
wrap (yo_type_t T, uint64_t X)
{
    uint64_t Low = X & mask (T);
    bool Minus = hasSign (T) && Low >> (yo_width (T) - 1);

    return Minus ? Low | ~mask (T) : Low;
}

/* Floats of 16 bits, of which MAN are for the digits.  */

static inline long double
fromHalf (unsigned Bits, int Man)
{
    int Most = (1 << (15 - Man)) - 1, Bias = Most / 2;
    int Exp = (int)(Bits >> Man) & Most, Low = (int)Bits & ((1 << Man) - 1);
    long double X;

    if (Exp == Most)
        X = Low ? NAN : INFINITY;
    else if (Exp)
        X = ldexpl (Low | 1 << Man, Exp - Bias - Man);
    else
        X = ldexpl (Low, 1 - Bias - Man);

    return Bits >> 15 ? -X : X;
}

static inline unsigned
toHalf (long double X, int Man)
{
    int Most = (1 << (15 - Man)) - 1, Bias = Most / 2, Exp;
    unsigned Sign = signbit (X) ? 0x8000 : 0, Inf = (unsigned)Most << Man;
    unsigned Bits;

    if (isnan (X))
        return Inf | 1u << (Man - 1);

    if (isinf (X))
        return Sign | Inf;

    if (X == 0)
        return Sign;

    /* X is at least 2 to the power EXP - 1.  */
    frexpl (X, &Exp);
    Exp += Bias - 1;

    if (Exp > Most)
        return Sign | Inf;

    if (Exp < 1)
        Exp = 1;

    /* The highest digit counts as 1 in the exponent.  */
    Bits = (unsigned)rintl (ldexpl (fabsl (X), Bias + Man - Exp));
    Bits += (unsigned)(Exp - 1) << Man;

    return Sign | (Bits < Inf ? Bits : Inf);
}

/* Return X, rounded once to the float type T.  */
static inline long double
fit (yo_type_t T, long double X)
{
    if (T == yo_f80)
        return X;

    if (T == yo_f64)
        return (double)X;

    if (T == yo_f32)
        return (float)X;

    int Man = T == yo_f16 ? 10 : 7;

    return fromHalf (toHalf (X, Man), Man);
}

/* Return the distance of 1 to the next float of type T.  */
static inline double
epsilon (yo_type_t T)
{
    return T == yo_f80   ? 0x1p-63
           : T == yo_f64 ? 0x1p-52
           : T == yo_f32 ? 0x1p-23
           : T == yo_f16 ? 0x1p-10
                         : 0x1p-7;
}

/* Return the distance of X to the next float of type T.  */
static inline long double
ulp (yo_type_t T, long double X)
{
    int Least = T == yo_f80   ? -16382
                : T == yo_f64 ? -1022
                : T == yo_f16 ? -14
                              : -126;

    int Exp = X == 0 || ilogbl (X) < Least ? Least : ilogbl (X);

    return ldexpl (epsilon (T), Exp);
}

/* Memory.  */

/* Return the bits that an element of type T takes.  */
static inline unsigned
room (yo_type_t T)
{
    unsigned Bits = 1;

    while (Bits < yo_width (T))
        Bits *= 2;

    return Bits;
}

/* Return the bytes of N elements of type T.  */
static inline size_t
bytes (yo_type_t T, int64_t N)
{
    return ((size_t)N * room (T) + 7) / 8;
}

/* Return element I of the memory P.  */
static inline Num
load (const void *P, yo_type_t T, int64_t I)
{
    size_t Bit = (size_t)I * room (T);
    uint64_t X = 0;
    size_t Size = (room (T) + 7) / 8;
    Num V = { 0, 0 };
    float F;
    double D;

    if (T == yo_f80)
    {
        memcpy (&V.F, (const char *)P + Bit / 8, 10);

        return V;
    }

    memcpy (&X, (const char *)P + Bit / 8, Size < 8 ? Size : 8);
    V.I = wrap (T, X >> Bit % 8);

    if (T == yo_f64)
    {
        memcpy (&D, &X, sizeof D);
        V.F = D;
    }
    else if (T == yo_f32)
    {
        memcpy (&F, &X, sizeof F);
        V.F = F;
    }
    else if (isReal (T))
    {
        V.F = fromHalf ((unsigned)X, T == yo_f16 ? 10 : 7);
    }

    return V;
}

/* Make V element I of the memory P.  */
static inline void
save (void *P, yo_type_t T, int64_t I, Num V)
{
    unsigned Bits = room (T);
    size_t Bit = (size_t)I * Bits;
    char *At = (char *)P + Bit / 8;
    float F = (float)V.F;
    double D = (double)V.F;
    uint64_t X = V.I;

    if (T == yo_f80)
    {
        memcpy (At, &V.F, 10);

        return;
    }

    if (T == yo_f64)
        memcpy (&X, &D, sizeof D);
    else if (T == yo_f32)
        memcpy (&X, &F, sizeof F);
    else if (isReal (T))
        X = toHalf (V.F, T == yo_f16 ? 10 : 7);

    if (Bits < 8)
    {
        unsigned Keep = ((1u << Bits) - 1) << Bit % 8;

        *At = (char)(((unsigned char)*At & ~Keep) | (X << Bit % 8 & Keep));
    }
    else
    {
        memcpy (At, &X, Bits < 64 ? Bits / 8 : 8);
    }
}

/* Return whether A is B, or differs by at most TOL * max (1, |B|).  Exact
   comparisons see the sign of zeros.  */
static inline bool
same (yo_type_t T, Num A, Num B, double Tol)
{
    if (!isReal (T))
        return A.I == B.I;

    if (isnan (A.F) || isnan (B.F))
        return isnan (A.F) && isnan (B.F);

    if (A.F == B.F)
        return Tol > 0 || signbit (A.F) == signbit (B.F);

    return fabsl (A.F - B.F) <= Tol * fmaxl (1, fabsl (B.F)) && !isinf (A.F);
}

static inline void
show (yo_type_t T, Num V)
{
    if (isReal (T))
        printf ("%.17Lg", V.F);
    else if (hasSign (T))
        printf ("%lld", (long long)V.I);
    else
        printf ("%llu", (unsigned long long)V.I);
}

/* Operations.  */

static inline Num
unreal (yo_unop_t Op, yo_type_t T, long double X)
{
    long double Y = 0;

    switch (Op)
    {
    case yo_op_neg:
        Y = -X;
        break;
    case yo_op_abs:
        Y = fabsl (X);
        break;
    case yo_op_sqrt:
        Y = T == yo_f64 ? sqrt ((double)X) : sqrtl (X);
        break;
    case yo_op_exp:
        Y = expl (X);
        break;
    case yo_op_log:
        Y = logl (X);
        break;
    case yo_op_sin:
        Y = sinl (X);
        break;
    case yo_op_cos:
        Y = cosl (X);
        break;
    case yo_op_tanh:
        Y = tanhl (X);
        break;
    case yo_op_floor:
        Y = floorl (X);
        break;
    case yo_op_ceil:
        Y = ceill (X);
        break;
    case yo_op_round:
        Y = rintl (X);
        break;
    case yo_op_trunc:
        Y = truncl (X);
        break;
    case yo_op_rsqrt:
        Y = 1 / sqrtl (X);
        break;
    case yo_op_cbrt:
        Y = cbrtl (X);
        break;
    case yo_op_exp2:
        Y = exp2l (X);
        break;
    case yo_op_expm1:
        Y = expm1l (X);
        break;
    case yo_op_log2:
        Y = log2l (X);
        break;
    case yo_op_log10:
        Y = log10l (X);
        break;
    case yo_op_log1p:
        Y = log1pl (X);
        break;
    case yo_op_tan:
        Y = tanl (X);
        break;
    case yo_op_asin:
        Y = asinl (X);
        break;
    case yo_op_acos:
        Y = acosl (X);
        break;
    case yo_op_atan:
        Y = atanl (X);
        break;
    case yo_op_sinh:
        Y = sinhl (X);
        break;
    case yo_op_cosh:
        Y = coshl (X);
        break;
    case yo_op_asinh:
        Y = asinhl (X);
        break;
    case yo_op_acosh:
        Y = acoshl (X);
        break;
    case yo_op_atanh:
        Y = atanhl (X);
        break;
    case yo_op_erf:
        Y = erfl (X);
        break;
    case yo_op_erfc:
        Y = erfcl (X);
        break;
    default:
        break;
    }

    return Num{ 0, fit (T, Y) };
}

/* Return OP of A, of type T.  */
static inline Num
computeUnary (yo_unop_t Op, yo_type_t T, Num A)
{
    uint64_t X = A.I;
    unsigned Bits = yo_width (T);

    if (Op >= yo_op_isnan)
        return Num{ Op == yo_op_isnan   ? isnan (A.F)
                    : Op == yo_op_isinf ? isinf (A.F) != 0
                                        : isfinite (A.F),
                    0 };

    if (isReal (T))
        return unreal (Op, T, A.F);

    switch (Op)
    {
    case yo_op_neg:
        X = -X;
        break;
    case yo_op_not:
        X = ~X;
        break;
    case yo_op_abs:
        X = hasSign (T) && (int64_t)X < 0 ? -X : X;
        break;
    case yo_op_clz:
        X &= mask (T);
        X = X ? (uint64_t)__builtin_clzll (X) - (64 - Bits) : Bits;
        break;
    case yo_op_ctz:
        X &= mask (T);
        X = X ? (uint64_t)__builtin_ctzll (X) : Bits;
        break;
    default:
        X = (uint64_t)__builtin_popcountll (X & mask (T));
        break;
    }

    return Num{ wrap (T, X), 0 };
}

/* Return X OP Y for floats, before the result is rounded to 16 or 32 bits.  */
static inline long double
computeBinaryReal (yo_binop_t Op, yo_type_t T, long double X, long double Y)
{
    /* More digits in between would round results with 64 bits twice.  */
    bool IsDouble = T == yo_f64;
    double A = (double)X, B = (double)Y;

    if ((Op == yo_op_min || Op == yo_op_max) && (isnan (X) || isnan (Y)))
        return NAN;

    switch (Op)
    {
    case yo_op_add:
        return IsDouble ? A + B : X + Y;
    case yo_op_sub:
        return IsDouble ? A - B : X - Y;
    case yo_op_mul:
        return IsDouble ? A * B : X * Y;
    case yo_op_div:
        return IsDouble ? A / B : X / Y;
    case yo_op_rem:
        return fmodl (X, Y);
    case yo_op_pow:
        return powl (X, Y);
    case yo_op_atan2:
        return atan2l (X, Y);
    case yo_op_copysign:
        return copysignl (X, Y);
    case yo_op_min:
        return X < Y ? X : Y;
    default:
        return X > Y ? X : Y;
    }
}

static inline uint64_t
binint (yo_binop_t Op, yo_type_t T, uint64_t X, uint64_t Y)
{
    int64_t A = (int64_t)X, B = (int64_t)Y;
    bool Sign = hasSign (T), Less = Sign ? A < B : X < Y;

    switch (Op)
    {
    case yo_op_add:
        return X + Y;
    case yo_op_sub:
        return X - Y;
    case yo_op_mul:
        return X * Y;
    case yo_op_min:
        return Less ? X : Y;
    case yo_op_max:
        return Less ? Y : X;
    case yo_op_and:
        return X & Y;
    case yo_op_or:
        return X | Y;
    case yo_op_xor:
        return X ^ Y;
    case yo_op_mulhi:
        return Sign ? (uint64_t)((__int128)A * B >> yo_width (T))
                    : (uint64_t)((unsigned __int128)X * Y >> yo_width (T));
    case yo_op_shl:
        return X << Y;
    case yo_op_shr:
        return Sign ? (uint64_t)(A >> B) : X >> Y;

    /* Division by -1 is separate, as C does not define all of them.  */
    case yo_op_div:
        return !Sign ? X / Y : B == -1 ? -X : (uint64_t)(A / B);
    case yo_op_rem:
        return !Sign ? X % Y : B == -1 ? 0 : (uint64_t)(A % B);
    default:
        return 0;
    }
}

/* Return whether OP, which is a comparison, is true for A and B.  */
static inline bool
compares (yo_binop_t Op, yo_type_t T, Num A, Num B)
{
    bool Less = isReal (T)    ? A.F < B.F
                : hasSign (T) ? (int64_t)A.I < (int64_t)B.I
                              : A.I < B.I;

    bool Equal = isReal (T) ? A.F == B.F : A.I == B.I;

    switch (Op)
    {
    case yo_op_eq:
        return Equal;
    case yo_op_ne:
        return !Equal;
    case yo_op_lt:
        return Less;
    default:
        return Less || Equal;
    }
}

/* Return A OP B, for operands of type T.  */
static inline Num
computeBinary (yo_binop_t Op, yo_type_t T, Num A, Num B)
{
    if (Op >= yo_op_eq)
        return Num{ compares (Op, T, A, B), 0 };

    if (isReal (T))
        return Num{ 0, fit (T, computeBinaryReal (Op, T, A.F, B.F)) };

    return Num{ wrap (T, binint (Op, T, A.I, B.I)), 0 };
}

/* Return whether the integer type T has the float X after rounding to
   zero.  */
static inline bool
hasReal (yo_type_t T, long double X)
{
    int Bits = (int)yo_width (T) - hasSign (T);
    long double Y = truncl (X), End = ldexpl (1, Bits);

    return Y < End && Y >= (hasSign (T) ? -End : 0);
}

/* Convert A from the type T to the type TO, which has to have it.  */
static inline Num
computeCast (yo_type_t T, yo_type_t To, Num A)
{
    if (isReal (T) && isReal (To))
        return Num{ 0, fit (To, A.F) };

    if (isReal (T))
        return Num{ hasSign (To) ? (uint64_t)(int64_t)A.F : (uint64_t)A.F, 0 };

    if (!isReal (To))
        return Num{ wrap (To, A.I), 0 };

    return Num{ 0, fit (To, hasSign (T) ? (long double)(int64_t)A.I
                                        : (long double)A.I) };
}

#endif /* NUM_H */
