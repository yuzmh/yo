/* math.cc - Functions like exp in place.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A call in a loop spills all registers, and few systems have such functions
   for vectors.  So steps compute the most common ones in place, with errors
   below 5 units in the last place.  All others come from the C library on
   processors.  A GPU has no library, and computes all of them in place.

   Smaller floats are computed as F32.  */

#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/num.h"
#include "pass/pass.h"
#include <cmath>

using namespace mlir;

namespace yo
{

namespace
{

Num
abs (Num x)
{
    return x.apply<math::AbsFOp> ();
}

/* The size of X with the sign of Y.  */
Num
sign (Num x, Num y)
{
    return Num::join<math::CopySignOp> (x.as (y), y);
}

/* X * Y + Z, always as one operation.  */
Num
fma (Num x, Num y, Num z)
{
    return Num::join<math::FmaOp> (x, y, Value (z));
}

/* The polynomial of X with the coefficients LIST, the highest first.  */
Num
polynomial (Num x, ArrayRef<double> list)
{
    Num sum = list[0];

    for (double c : list.drop_front ())
        sum = sum * x + c;

    return sum;
}

/* Return the integer that is nearest to X as a float, and N as its number.
   In this sum, the last digit counts ones.  It is certain for NaN too,
   unlike a cast.  */
Num
round_to_nearest (Num x, Num &n)
{
    Num big = x.is_wide () ? 0x1.8p52 : 0x1.8p23;
    Num sum = x + big;

    n = sum.bits ()
        - (x.is_wide () ? 0x4338000000000000 : int64_t (0x4b400000));

    return sum - big;
}

/* Return 2 to the power N, for normal results.  */
Num
power (Num n)
{
    return (n.is_wide () ? (n + 1023) << 52 : (n + 127) << 23).real ();
}

/* exp (x) = 2^n exp (r), with a remainder R of at most log (2) / 2.  */
Num
compute_exp (Num x)
{
    /* Beyond these, the result is 0 or infinite.  NaN stays.  */
    x = select (x < -105, -105, x);
    x = select (x > 90, 90, x);

    /* log (2) in two parts, so that the first product is exact.  */
    Num n = 0, count = round_to_nearest (x * 0x1.715476p0, n);
    Num r = count * -0.693359375 + x;

    r = count * 2.12194440e-4 + r;
    Num p = polynomial (r, { 0x1.0e4020p-7, 0x1.573e2ep-5, 0x1.555e66p-3,
                             0x1.fffdb6p-2, 0x1.ffffecp-1 })
            * r;

    /* Two factors, so that small results lose their digits only once.  */
    Num half = n >> 1, rest = n - half, scale = power (half);

    return (scale * p + scale) * power (rest);
}

/* sin and cos of x = n pi / 2 + r, with a remainder R of at most pi / 4.  */
template <int shift>
Num
compute_sincos (Num x)
{
    Num n = 0, count = round_to_nearest (x * 0x1.45f306p-1, n), r = x;

    for (double part : { -0x1.921fb6p0, 0x1.777a5cp-25, 0x1.ee59dap-50 })
        r = fma (count, part, r);

    Num square = r * r;
    Num sine = polynomial (
        square, { 2.7183114939898219064e-6, -1.98393348360966317347e-4,
                  8.3333293858894631756e-3, -0.166666666416265235595 });

    sine = sine * square * r + r;
    Num cosine = polynomial (
        square, { 2.44331571e-5, -1.38873162e-3, 4.16666456e-2, -0.5, 1 });

    /* A quarter of a turn exchanges them, and a half turns the sign.  */
    n = n + shift;
    Num out = select ((n & 1) != 0, cosine, sine);

    return (out.bits () ^ ((n & 2) << 30)).real ();
}

/* The root of the third degree: a first guess from the bits, which divides
   the exponent by three, and two steps of Halley.  */
Num
compute_cbrt (Num x)
{
    /* Small numbers become larger, so that a quarter of them is normal.  */
    constexpr double low = 0x1p-100;
    Num size = abs (x), a = select (size < low, size * 0x1p24, size);
    Num y = (Num::join<arith::DivUIOp> (a.bits (), 3) + 0x2a5137a0).real ();

    for (int i = 0; i < 2; ++i)
    {
        Num cube = y * y * y;

        /* The quarters keep the sum finite.  */
        y = y - y * ((cube - a) * 0.25 / (cube * 0.5 + a * 0.25));
    }

    y = select (size < low, y * 0x1p-8, y);

    /* 0, infinity and NaN stay.  */
    y = select (x + x == x, x, sign (y, x));

    return select (x != x, x, y);
}

/* sinh from expm1, so that small numbers keep their digits.  */
Num
compute_sinh (Num x)
{
    Num a = abs (x), e = a.apply<math::ExpM1Op> ();
    Num low = (e + e / (e + 1)) * 0.5;

    /* The result may be finite where exp (a) is not.  */
    Num root = (a * 0.5).apply<math::ExpOp> ();
    Num y = select (a > 40, root * 0.5 * root, low);

    /* These have no other digits.  */
    return sign (select (a < 0x1p-13, a, y), x);
}

/* asinh from log1p, for the same reason.  */
Num
compute_asinh (Num x)
{
    Num a = abs (x), square = a * a;
    Num root = (square + 1).apply<math::SqrtOp> ();
    Num low = (a + square / (root + 1)).apply<math::Log1pOp> ();
    Num high = a.apply<math::LogOp> () + 0x1.62e43p-1;

    return sign (select (a > 1e9, high, low), x);
}

/* The angle in the first eighth of the circle, and then in the right one.  */
Num
compute_atan2 (Num y, Num x)
{
    Num up = abs (y), side = abs (x);
    Num most = Num::join<arith::MaximumFOp> (up, side);
    Num least = Num::join<arith::MinimumFOp> (up, side);

    /* Also for two zeros and for two infinite sides.  */
    Num equal = select (up == 0, Num (0).as (x), 1);
    Num part = select (up == side, equal, least / most);

    /* atan (t) = pi / 4 + atan ((t - 1) / (t + 1)), for the larger t.  */
    Value is_far = part > 0x1.a8279ap-2;
    Num t = select (is_far, (part - 1) / (part + 1), part);
    Num start = select (is_far, Num (0x1.921fb6p-1).as (x), 0);
    Num square = t * t;
    Num sum = polynomial (square, { 8.05374449538e-2, -1.38776856032e-1,
                                    1.99777106478e-1, -3.33329491539e-1 });

    Num turn = start + (sum * square * t + t);

    turn = select (up > side, 0x1.921fb6p0 - turn, turn);
    turn = select (sign (1, x) < 0, 0x1.921fb6p1 - turn, turn);

    return sign (turn, y);
}

Num
compute_atan (Num x)
{
    return compute_atan2 (x, Num (1).as (x));
}

/* a^y = 2^(y log2 (a)).  The product needs more digits than F32 has, so
   all of this is computed with F64.  */
Num
compute_pow (Num x, Num y)
{
    Type wide = Float64Type::get (Value (x).getContext ());
    Num a = abs (x);

    /* a = 2^e f, with f from sqrt (1/2) to sqrt (2).  */
    Num i = a.convert<arith::ExtFOp> (wide).bits ();
    Num e = (i - int64_t (0x3fe6a09e667f3bcd)) >> 52;
    Num f = (i - (e << 52)).real ();

    /* log (f) = 2 atanh (s), as a series.  */
    Num s = (f - 1) / (f + 1);
    Num series = polynomial (
        s * s, { 2.0 / 13, 2.0 / 11, 2.0 / 9, 2.0 / 7, 2.0 / 5, 2.0 / 3, 2.0 });

    Num log
        = series * s * 0x1.71547652b82fep0 + e.convert<arith::SIToFPOp> (wide);

    log = select (a == 0, -HUGE_VAL, log);
    log = select (a == HUGE_VAL, HUGE_VAL, log);

    /* 2^t = 2^n 2^r.  Beyond these limits, the result is 0 or infinite.  */
    Num t = log * y.convert<arith::ExtFOp> (wide);

    t = select (t < -200, -200, t);
    t = select (t > 200, 200, t);
    Num n = 0, r = (t - round_to_nearest (t, n)) * 0x1.62e42fefa39efp-1;
    Num p = polynomial (r, { 1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120,
                             1.0 / 24, 1.0 / 6, 0.5, 1, 1 });

    Num out
        = (p * power (n))
              .convert<arith::TruncFOp> (Float32Type::get (wide.getContext ()));

    /* Negative numbers only have powers with whole exponents.  */
    Num half = y * 0.5, whole = y.apply<math::TruncOp> ();
    Num odd = select (half.apply<math::FloorOp> () != half, sign (1, x), 1);
    Num minus = select (whole == y, sign (out, odd), out);
    Num bad = select (whole != y, NAN, minus);

    bad = select (a == 0, minus, bad);
    bad = select (a == HUGE_VAL, minus, bad);
    out = select (sign (1, x) < 0, bad, out);

    /* The standard of C wants 1 in these cases, even with NaN.  */
    out = select (x != x, NAN, out);
    out = select (x == -1, select (abs (y) == HUGE_VAL, 1, out), out);
    out = select (x == 1, 1, out);

    return select (y == 0, 1, out);
}

/* Replace OP on F32 by the formula Compute.  */
template <typename op_t, auto compute>
LogicalResult
lower (op_t op, PatternRewriter &rewriter)
{
    if (!getElementTypeOrSelf (op.getType ()).isF32 ())
        return failure ();

    OpBuilder &b = rewriter;
    Value out;

    if constexpr (std::is_invocable_v<decltype (compute), Num>)
        out = compute ({ b, op->getOperand (0) });
    else
        out = compute ({ b, op->getOperand (0) }, { b, op->getOperand (1) });

    rewriter.replaceOp (op, out);

    return success ();
}

}

LogicalResult
lower_math (func::FuncOp func, const yo_target_t &target)
{
    /* Those that every device has as instructions.  */
    auto is_math_function = [] (StringRef name)
    {
        static const llvm::StringSet<> others
            = { "math.absf",  "math.ceil",     "math.floor",   "math.roundeven",
                "math.trunc", "math.copysign", "math.sqrt",    "math.fma",
                "math.isnan", "math.isinf",    "math.isfinite" };

        return !others.contains (name);
    };

    /* The logarithm of the library is as fast, and right for subnormal
       numbers too.  */
    auto is_own_file = [&] (StringRef name)
    {
        static const llvm::StringSet<> gpu
            = { "math.tanh", "math.asin",  "math.acos", "math.erf",
                "math.erfc", "math.expm1", "math.log1p" };

        return target.isgpu ? gpu.contains (name)
                            : name == "math.tanh"
                                  || (!target.vectormath && name == "math.log");
    };

    RewritePatternSet set (func.getContext ());
    populateMathF32ExpansionPatterns (set, is_math_function);
    populateMathPolynomialApproximationPatterns (set, is_own_file);
    set.add (lower<math::ExpOp, compute_exp>);

    if (target.isgpu)
    {
        set.add (lower<math::SinOp, compute_sincos<0>>)
            .add (lower<math::CosOp, compute_sincos<1>>)
            .add (lower<math::CbrtOp, compute_cbrt>)
            .add (lower<math::SinhOp, compute_sinh>)
            .add (lower<math::AsinhOp, compute_asinh>)
            .add (lower<math::AtanOp, compute_atan>)
            .add (lower<math::Atan2Op, compute_atan2>)
            .add (lower<math::PowFOp, compute_pow>);

        math::populateExpansionPatterns (
            set, { "tan", "cosh", "acosh", "atanh", "rsqrt" });
    }

    return applyPatternsGreedily (func, std::move (set));
}

}
