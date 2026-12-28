//===- num.h - Numbers of every type ----------------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// This is the reference for the compiler, for types up to 64 bits.
//
//===----------------------------------------------------------------------===//

#ifndef NUM_H
#define NUM_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>

#include "yo/Yo.h"

using namespace yo;
using std::isfinite;
using std::isinf;
using std::isnan;
using std::signbit;

/// A number. Integers are in I, extended to 64 bits with their sign, and
/// floats are in F, which has each float of up to 64 bits.
struct Num {
  uint64_t I;
  long double F;
};

static inline bool isReal(ElementType T) {
  return T.getKind() >= ElementType::IEEE && T != Index;
}

static inline bool hasSign(ElementType T) {
  return T.getKind() != ElementType::UInt;
}

/// Return the bits below the width of T.
static inline uint64_t mask(ElementType T) {
  return ~(uint64_t)0 >> (64 - T.getBitWidth());
}

/// Return X as an integer of type T.
static inline uint64_t wrap(ElementType T, uint64_t X) {
  uint64_t Low = X & mask(T);
  bool Minus = hasSign(T) && Low >> (T.getBitWidth() - 1);

  return Minus ? Low | ~mask(T) : Low;
}

// Floats of 16 bits, of which MAN are for the digits.

static inline long double fromHalf(unsigned Bits, int Man) {
  int Most = (1 << (15 - Man)) - 1, Bias = Most / 2;
  int Exp = (int)(Bits >> Man) & Most, Low = (int)Bits & ((1 << Man) - 1);
  long double X;

  if (Exp == Most)
    X = Low ? NAN : INFINITY;
  else if (Exp)
    X = ldexpl(Low | 1 << Man, Exp - Bias - Man);
  else
    X = ldexpl(Low, 1 - Bias - Man);

  return Bits >> 15 ? -X : X;
}

static inline unsigned toHalf(long double X, int Man) {
  int Most = (1 << (15 - Man)) - 1, Bias = Most / 2, Exp;
  unsigned Sign = signbit(X) ? 0x8000 : 0, Inf = (unsigned)Most << Man;
  unsigned Bits;

  if (isnan(X))
    return Inf | 1u << (Man - 1);
  if (isinf(X))
    return Sign | Inf;
  if (X == 0)
    return Sign;

  // X is at least 2 to the power EXP - 1.
  frexpl(X, &Exp);
  Exp += Bias - 1;
  if (Exp > Most)
    return Sign | Inf;
  if (Exp < 1)
    Exp = 1;

  // The highest digit counts as 1 in the exponent.
  Bits = (unsigned)rintl(ldexpl(fabsl(X), Bias + Man - Exp));
  Bits += (unsigned)(Exp - 1) << Man;

  return Sign | (Bits < Inf ? Bits : Inf);
}

/// Return X, rounded once to the float type T.
static inline long double fit(ElementType T, long double X) {
  if (T == F80)
    return X;
  if (T == F64)
    return (double)X;
  if (T == F32)
    return (float)X;

  int Man = T == F16 ? 10 : 7;

  return fromHalf(toHalf(X, Man), Man);
}

/// Return the distance of 1 to the next float of type T.
static inline double epsilon(ElementType T) {
  return T == F80   ? 0x1p-63
         : T == F64 ? 0x1p-52
         : T == F32 ? 0x1p-23
         : T == F16 ? 0x1p-10
                    : 0x1p-7;
}

/// Return the distance of X to the next float of type T.
static inline long double ulp(ElementType T, long double X) {
  int Least = T == F80 ? -16382 : T == F64 ? -1022 : T == F16 ? -14 : -126;
  int Exp = X == 0 || ilogbl(X) < Least ? Least : ilogbl(X);

  return ldexpl(epsilon(T), Exp);
}

// Memory.

/// Return the bits that an element of type T takes.
static inline unsigned room(ElementType T) {
  unsigned Bits = 1;

  while (Bits < T.getBitWidth())
    Bits *= 2;

  return Bits;
}

/// Return the bytes of N elements of type T.
static inline size_t bytes(ElementType T, int64_t N) {
  return ((size_t)N * room(T) + 7) / 8;
}

/// Return element I of the memory P.
static inline Num load(const void *P, ElementType T, int64_t I) {
  size_t Bit = (size_t)I * room(T);
  uint64_t X = 0;
  size_t Size = (room(T) + 7) / 8;
  Num V = {0, 0};
  float F;
  double D;

  if (T == F80) {
    memcpy(&V.F, (const char *)P + Bit / 8, 10);
    return V;
  }

  memcpy(&X, (const char *)P + Bit / 8, Size < 8 ? Size : 8);
  V.I = wrap(T, X >> Bit % 8);

  if (T == F64) {
    memcpy(&D, &X, sizeof D);
    V.F = D;
  } else if (T == F32) {
    memcpy(&F, &X, sizeof F);
    V.F = F;
  } else if (isReal(T)) {
    V.F = fromHalf((unsigned)X, T == F16 ? 10 : 7);
  }

  return V;
}

/// Make V element I of the memory P.
static inline void save(void *P, ElementType T, int64_t I, Num V) {
  unsigned Bits = room(T);
  size_t Bit = (size_t)I * Bits;
  char *At = (char *)P + Bit / 8;
  float F = (float)V.F;
  double D = (double)V.F;
  uint64_t X = V.I;

  if (T == F80) {
    memcpy(At, &V.F, 10);
    return;
  }

  if (T == F64)
    memcpy(&X, &D, sizeof D);
  else if (T == F32)
    memcpy(&X, &F, sizeof F);
  else if (isReal(T))
    X = toHalf(V.F, T == F16 ? 10 : 7);

  if (Bits < 8) {
    unsigned Keep = ((1u << Bits) - 1) << Bit % 8;

    *At = (char)(((unsigned char)*At & ~Keep) | (X << Bit % 8 & Keep));
  } else {
    memcpy(At, &X, Bits < 64 ? Bits / 8 : 8);
  }
}

/// Return whether A is B, or differs by at most TOL * max (1, |B|). Exact
/// comparisons see the sign of zeros.
static inline bool same(ElementType T, Num A, Num B, double Tol) {
  if (!isReal(T))
    return A.I == B.I;
  if (isnan(A.F) || isnan(B.F))
    return isnan(A.F) && isnan(B.F);
  if (A.F == B.F)
    return Tol > 0 || signbit(A.F) == signbit(B.F);

  return fabsl(A.F - B.F) <= Tol * fmaxl(1, fabsl(B.F)) && !isinf(A.F);
}

static inline void show(ElementType T, Num V) {
  if (isReal(T))
    printf("%.17Lg", V.F);
  else if (hasSign(T))
    printf("%lld", (long long)V.I);
  else
    printf("%llu", (unsigned long long)V.I);
}

// Operations.

static inline Num unreal(UnaryOp Op, ElementType T, long double X) {
  long double Y = 0;

  switch (Op) {
  case UnaryOp::Neg:
    Y = -X;
    break;
  case UnaryOp::Abs:
    Y = fabsl(X);
    break;
  case UnaryOp::Sqrt:
    Y = T == F64 ? sqrt((double)X) : sqrtl(X);
    break;
  case UnaryOp::Exp:
    Y = expl(X);
    break;
  case UnaryOp::Log:
    Y = logl(X);
    break;
  case UnaryOp::Sin:
    Y = sinl(X);
    break;
  case UnaryOp::Cos:
    Y = cosl(X);
    break;
  case UnaryOp::Tanh:
    Y = tanhl(X);
    break;
  case UnaryOp::Floor:
    Y = floorl(X);
    break;
  case UnaryOp::Ceil:
    Y = ceill(X);
    break;
  case UnaryOp::Round:
    Y = rintl(X);
    break;
  case UnaryOp::Trunc:
    Y = truncl(X);
    break;
  case UnaryOp::Rsqrt:
    Y = 1 / sqrtl(X);
    break;
  case UnaryOp::Cbrt:
    Y = cbrtl(X);
    break;
  case UnaryOp::Exp2:
    Y = exp2l(X);
    break;
  case UnaryOp::Expm1:
    Y = expm1l(X);
    break;
  case UnaryOp::Log2:
    Y = log2l(X);
    break;
  case UnaryOp::Log10:
    Y = log10l(X);
    break;
  case UnaryOp::Log1p:
    Y = log1pl(X);
    break;
  case UnaryOp::Tan:
    Y = tanl(X);
    break;
  case UnaryOp::Asin:
    Y = asinl(X);
    break;
  case UnaryOp::Acos:
    Y = acosl(X);
    break;
  case UnaryOp::Atan:
    Y = atanl(X);
    break;
  case UnaryOp::Sinh:
    Y = sinhl(X);
    break;
  case UnaryOp::Cosh:
    Y = coshl(X);
    break;
  case UnaryOp::Asinh:
    Y = asinhl(X);
    break;
  case UnaryOp::Acosh:
    Y = acoshl(X);
    break;
  case UnaryOp::Atanh:
    Y = atanhl(X);
    break;
  case UnaryOp::Erf:
    Y = erfl(X);
    break;
  case UnaryOp::Erfc:
    Y = erfcl(X);
    break;
  default:
    break;
  }

  return Num{0, fit(T, Y)};
}

/// Return OP of A, of type T.
static inline Num computeUnary(UnaryOp Op, ElementType T, Num A) {
  uint64_t X = A.I;
  unsigned Bits = T.getBitWidth();

  if (Op >= UnaryOp::IsNaN)
    return Num{Op == UnaryOp::IsNaN   ? isnan(A.F)
               : Op == UnaryOp::IsInf ? isinf(A.F) != 0
                                      : isfinite(A.F),
               0};
  if (isReal(T))
    return unreal(Op, T, A.F);

  switch (Op) {
  case UnaryOp::Neg:
    X = -X;
    break;
  case UnaryOp::Not:
    X = ~X;
    break;
  case UnaryOp::Abs:
    X = hasSign(T) && (int64_t)X < 0 ? -X : X;
    break;
  case UnaryOp::Clz:
    X &= mask(T);
    X = X ? (uint64_t)__builtin_clzll(X) - (64 - Bits) : Bits;
    break;
  case UnaryOp::Ctz:
    X &= mask(T);
    X = X ? (uint64_t)__builtin_ctzll(X) : Bits;
    break;
  default:
    X = (uint64_t)__builtin_popcountll(X & mask(T));
    break;
  }

  return Num{wrap(T, X), 0};
}

/// Return X OP Y for floats, before the result is rounded to 16 or 32 bits.
static inline long double computeBinaryReal(BinaryOp Op, ElementType T,
                                            long double X, long double Y) {
  // More digits in between would round results with 64 bits twice.
  bool IsDouble = T == F64;
  double A = (double)X, B = (double)Y;

  if ((Op == BinaryOp::Min || Op == BinaryOp::Max) && (isnan(X) || isnan(Y)))
    return NAN;

  switch (Op) {
  case BinaryOp::Add:
    return IsDouble ? A + B : X + Y;
  case BinaryOp::Sub:
    return IsDouble ? A - B : X - Y;
  case BinaryOp::Mul:
    return IsDouble ? A * B : X * Y;
  case BinaryOp::Div:
    return IsDouble ? A / B : X / Y;
  case BinaryOp::Rem:
    return fmodl(X, Y);
  case BinaryOp::Pow:
    return powl(X, Y);
  case BinaryOp::Atan2:
    return atan2l(X, Y);
  case BinaryOp::CopySign:
    return copysignl(X, Y);
  case BinaryOp::Min:
    return X < Y ? X : Y;
  default:
    return X > Y ? X : Y;
  }
}

static inline uint64_t binint(BinaryOp Op, ElementType T, uint64_t X,
                              uint64_t Y) {
  int64_t A = (int64_t)X, B = (int64_t)Y;
  bool Sign = hasSign(T), Less = Sign ? A < B : X < Y;

  switch (Op) {
  case BinaryOp::Add:
    return X + Y;
  case BinaryOp::Sub:
    return X - Y;
  case BinaryOp::Mul:
    return X * Y;
  case BinaryOp::Min:
    return Less ? X : Y;
  case BinaryOp::Max:
    return Less ? Y : X;
  case BinaryOp::And:
    return X & Y;
  case BinaryOp::Or:
    return X | Y;
  case BinaryOp::Xor:
    return X ^ Y;
  case BinaryOp::MulHi:
    return Sign ? (uint64_t)((__int128)A * B >> T.getBitWidth())
                : (uint64_t)((unsigned __int128)X * Y >> T.getBitWidth());
  case BinaryOp::Shl:
    return X << Y;
  case BinaryOp::Shr:
    return Sign ? (uint64_t)(A >> B) : X >> Y;

  // Division by -1 is separate, as C does not define all of them.
  case BinaryOp::Div:
    return !Sign ? X / Y : B == -1 ? -X : (uint64_t)(A / B);
  case BinaryOp::Rem:
    return !Sign ? X % Y : B == -1 ? 0 : (uint64_t)(A % B);
  default:
    return 0;
  }
}

/// Return whether OP, which is a comparison, is true for A and B.
static inline bool compares(BinaryOp Op, ElementType T, Num A, Num B) {
  bool Less = isReal(T)    ? A.F < B.F
              : hasSign(T) ? (int64_t)A.I < (int64_t)B.I
                           : A.I < B.I;
  bool Equal = isReal(T) ? A.F == B.F : A.I == B.I;

  switch (Op) {
  case BinaryOp::Eq:
    return Equal;
  case BinaryOp::Ne:
    return !Equal;
  case BinaryOp::Lt:
    return Less;
  default:
    return Less || Equal;
  }
}

/// Return A OP B, for operands of type T.
static inline Num computeBinary(BinaryOp Op, ElementType T, Num A, Num B) {
  if (Op >= BinaryOp::Eq)
    return Num{compares(Op, T, A, B), 0};
  if (isReal(T))
    return Num{0, fit(T, computeBinaryReal(Op, T, A.F, B.F))};

  return Num{wrap(T, binint(Op, T, A.I, B.I)), 0};
}

/// Return whether the integer type T has the float X after rounding to
/// zero.
static inline bool hasReal(ElementType T, long double X) {
  int Bits = (int)T.getBitWidth() - hasSign(T);
  long double Y = truncl(X), End = ldexpl(1, Bits);

  return Y < End && Y >= (hasSign(T) ? -End : 0);
}

/// Convert A from the type T to the type TO, which has to have it.
static inline Num computeCast(ElementType T, ElementType To, Num A) {
  if (isReal(T) && isReal(To))
    return Num{0, fit(To, A.F)};
  if (isReal(T))
    return Num{hasSign(To) ? (uint64_t)(int64_t)A.F : (uint64_t)A.F, 0};
  if (!isReal(To))
    return Num{wrap(To, A.I), 0};

  return Num{
      0, fit(To, hasSign(T) ? (long double)(int64_t)A.I : (long double)A.I)};
}

#endif // NUM_H
