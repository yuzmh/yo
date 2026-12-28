/* math.cc - Functions like exp in place.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A call in a loop spills all registers, and few systems have such functions
   for vectors.  So steps compute the most common ones in place, with errors
   below 5 units in the last place.  All others come from the C library on
   processors.  A GPU has no library, and computes all of them in place.

   Smaller floats are computed as F32.  */

#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "pass/num.h"
#include "pass/pass.h"
#include <cmath>

using namespace mlir;

namespace yo
{

namespace
{

/* Return the result of the operation OP_T for X.  */
template <typename op_t>
num_t
apply (num_t x)
{
    return { *x.b, op_t::create (*x.b, x.v.getLoc (), x.v) };
}

/* Return the conversion OP_T of X to elements of type ELEMENT.  */
template <typename op_t>
num_t
convert (num_t x, Type element)
{
    auto shaped = dyn_cast<ShapedType> (x.v.getType ());
    Type t = shaped ? Type (shaped.clone (element)) : element;

    return { *x.b, op_t::create (*x.b, x.v.getLoc (), t, x.v) };
}

/* Return whether X has 64 bits, and not 32.  */
bool
is_wide (num_t x)
{
    return getElementTypeOrSelf (x.v).getIntOrFloatBitWidth () == 64;
}

/* Return the integer with the bits of X.  */
num_t
to_bits (num_t x)
{
    return convert<arith::BitcastOp> (x, is_wide (x) ? x.b->getI64Type ()
                                                     : x.b->getI32Type ());
}

/* Return the float with the bits of X.  */
num_t
to_float (num_t x)
{
    return convert<arith::BitcastOp> (x, is_wide (x) ? Type (x.b->getF64Type ())
                                                     : x.b->getF32Type ());
}

/* Return the size of X.  */
num_t
abs (num_t x)
{
    return apply<math::AbsFOp> (x);
}

/* Return the size of X with the sign of Y.  */
num_t
sign (num_t x, num_t y)
{
    return join<math::CopySignOp> (x, y);
}

/* Return X * Y + Z, always as one operation.  */
num_t
fma (num_t x, num_t y, num_t z)
{
    return join<math::FmaOp> (x, y, Value (z));
}

/* Return the polynomial of X with the coefficients LIST, the highest first.  */
num_t
polynomial (num_t x, ArrayRef<double> list)
{
    num_t sum = list[0];

    for (double c : list.drop_front ())
        sum = sum * x + c;

    return sum;
}

/* Return the integer that is nearest to X as a float, and N as its number.
   In this sum, the last digit counts ones.  It is certain for NaN too,
   unlike a cast.  */
num_t
round_to_nearest (num_t x, num_t &n)
{
    num_t big = is_wide (x) ? 0x1.8p52 : 0x1.8p23;
    num_t sum = x + big;

    n = to_bits (sum)
        - (is_wide (x) ? 0x4338000000000000 : int64_t (0x4b400000));

    return sum - big;
}

/* Return 2 to the power N, for normal results.  */
num_t
power (num_t n)
{
    return to_float (is_wide (n) ? (n + 1023) << 52 : (n + 127) << 23);
}

/* Return exp (X) = 2^n exp (r), with a remainder R of at most log (2) / 2.  */
num_t
compute_exp (num_t x)
{
    /* Beyond these, the result is 0 or infinite.  NaN stays.  */
    x = select (x < -105, -105, x);
    x = select (x > 90, 90, x);

    /* log (2) in two parts, so that the first product is exact.  */
    num_t n = 0, count = round_to_nearest (x * 0x1.715476p0, n);
    num_t r = count * -0.693359375 + x;

    r = count * 2.12194440e-4 + r;
    num_t p = polynomial (r, { 0x1.0e4020p-7, 0x1.573e2ep-5, 0x1.555e66p-3,
                               0x1.fffdb6p-2, 0x1.ffffecp-1 })
              * r;

    /* Two factors, so that small results lose their digits only once.  */
    num_t half = n >> 1, rest = n - half, scale = power (half);

    return (scale * p + scale) * power (rest);
}

/* Return the sine of X = n pi / 2 + r, or with SHIFT 1 the cosine, with a
 * remainder R of at most pi / 4.  */
template <int shift>
num_t
compute_sincos (num_t x)
{
    num_t n = 0, count = round_to_nearest (x * 0x1.45f306p-1, n), r = x;

    for (double part : { -0x1.921fb6p0, 0x1.777a5cp-25, 0x1.ee59dap-50 })
        r = fma (count, part, r);

    num_t square = r * r;
    num_t sine = polynomial (
        square, { 2.7183114939898219064e-6, -1.98393348360966317347e-4,
                  8.3333293858894631756e-3, -0.166666666416265235595 });

    sine = sine * square * r + r;
    num_t cosine = polynomial (
        square, { 2.44331571e-5, -1.38873162e-3, 4.16666456e-2, -0.5, 1 });

    /* A quarter of a turn exchanges them, and a half turns the sign.  */
    n = n + shift;
    num_t out = select ((n & 1) != 0, cosine, sine);

    return to_float (to_bits (out) ^ ((n & 2) << 30));
}

/* Return the third root of X: a first guess from the bits, which divides
   the exponent by three, and two steps of Halley.  */
num_t
compute_cbrt (num_t x)
{
    /* Small numbers become larger, so that a quarter of them is normal.  */
    constexpr double low = 0x1p-100;
    num_t size = abs (x), a = select (size < low, size * 0x1p24, size);
    num_t y = to_float (to_bits (a) / 3 + 0x2a5137a0);

    for (int i = 0; i < 2; ++i)
    {
        num_t cube = y * y * y;

        /* The quarters keep the sum finite.  */
        y = y - y * ((cube - a) * 0.25 / (cube * 0.5 + a * 0.25));
    }

    y = select (size < low, y * 0x1p-8, y);

    /* 0, infinity and NaN stay.  */
    y = select (x + x == x, x, sign (y, x));

    return select (x != x, x, y);
}

/* Return sinh (X) from expm1, so that small numbers keep their digits.  */
num_t
compute_sinh (num_t x)
{
    num_t a = abs (x), e = apply<math::ExpM1Op> (a);
    num_t low = (e + e / (e + 1)) * 0.5;

    /* The result may be finite where exp (a) is not.  */
    num_t root = apply<math::ExpOp> (a * 0.5);
    num_t y = select (a > 40, root * 0.5 * root, low);

    /* These have no other digits.  */
    return sign (select (a < 0x1p-13, a, y), x);
}

/* Return asinh (X) from log1p, for the same reason.  */
num_t
compute_asinh (num_t x)
{
    num_t a = abs (x), square = a * a;
    num_t root = apply<math::SqrtOp> (square + 1);
    num_t low = apply<math::Log1pOp> (a + square / (root + 1));
    num_t high = apply<math::LogOp> (a) + 0x1.62e43p-1;

    return sign (select (a > 1e9, high, low), x);
}

/* Return the angle of the point (X, Y): that in the first eighth of the
   circle, and then the right one.  */
num_t
compute_atan2 (num_t y, num_t x)
{
    num_t up = abs (y), side = abs (x);
    num_t most = join<arith::MaximumFOp> (up, side);
    num_t least = join<arith::MinimumFOp> (up, side);

    /* Also for two zeros and for two infinite sides.  */
    num_t equal = select (up == 0, match (0, x), 1);
    num_t part = select (up == side, equal, least / most);

    /* atan (t) = pi / 4 + atan ((t - 1) / (t + 1)), for the larger t.  */
    Value is_far = part > 0x1.a8279ap-2;
    num_t t = select (is_far, (part - 1) / (part + 1), part);
    num_t start = select (is_far, match (0x1.921fb6p-1, x), 0);
    num_t square = t * t;
    num_t sum = polynomial (square, { 8.05374449538e-2, -1.38776856032e-1,
                                      1.99777106478e-1, -3.33329491539e-1 });

    num_t turn = start + (sum * square * t + t);

    turn = select (up > side, 0x1.921fb6p0 - turn, turn);
    turn = select (sign (1, x) < 0, 0x1.921fb6p1 - turn, turn);

    return sign (turn, y);
}

/* Return the angle of the slope X.  */
num_t
compute_atan (num_t x)
{
    return compute_atan2 (x, match (1, x));
}

/* Return X^Y = 2^(y log2 (x)).  The product needs more digits than F32 has, so
   all of this is computed with F64.  */
num_t
compute_pow (num_t x, num_t y)
{
    Type wide = x.b->getF64Type ();
    num_t a = abs (x);

    /* a = 2^e f, with f from sqrt (1/2) to sqrt (2).  */
    num_t i = to_bits (convert<arith::ExtFOp> (a, wide));
    num_t e = (i - int64_t (0x3fe6a09e667f3bcd)) >> 52;
    num_t f = to_float (i - (e << 52));

    /* log (f) = 2 atanh (s), as a series.  */
    num_t s = (f - 1) / (f + 1);
    num_t series = polynomial (
        s * s, { 2.0 / 13, 2.0 / 11, 2.0 / 9, 2.0 / 7, 2.0 / 5, 2.0 / 3, 2.0 });

    num_t log
        = series * s * 0x1.71547652b82fep0 + convert<arith::SIToFPOp> (e, wide);

    log = select (a == 0, -HUGE_VAL, log);
    log = select (a == HUGE_VAL, HUGE_VAL, log);

    /* 2^t = 2^n 2^r.  Beyond these limits, the result is 0 or infinite.  */
    num_t t = log * convert<arith::ExtFOp> (y, wide);

    t = select (t < -200, -200, t);
    t = select (t > 200, 200, t);
    num_t n = 0, r = (t - round_to_nearest (t, n)) * 0x1.62e42fefa39efp-1;
    num_t p = polynomial (r, { 1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120,
                               1.0 / 24, 1.0 / 6, 0.5, 1, 1 });

    num_t out = convert<arith::TruncFOp> (p * power (n), x.b->getF32Type ());

    /* Negative numbers only have powers with whole exponents.  */
    num_t half = y * 0.5, whole = apply<math::TruncOp> (y);
    num_t odd = select (apply<math::FloorOp> (half) != half, sign (1, x), 1);
    num_t minus = select (whole == y, sign (out, odd), out);
    num_t bad = select (whole != y, NAN, minus);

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

    if constexpr (std::is_invocable_v<decltype (compute), num_t>)
        out = compute ({ b, op->getOperand (0) });
    else
        out = compute ({ b, op->getOperand (0) }, { b, op->getOperand (1) });

    rewriter.replaceOp (op, out);

    return success ();
}

}

/* Replace the functions in FUNC that TARGET has no fast code for by formulas.
   This fails if the rewrites do not come to an end.  */
LogicalResult
lower_math (func::FuncOp func, const yo_target_t &target)
{
    /* Those that every device has as instructions.  */
    auto is_function = [] (StringRef name)
    {
        return !llvm::is_contained<StringRef> (
            { "math.absf", "math.ceil", "math.floor", "math.roundeven",
              "math.trunc", "math.copysign", "math.sqrt", "math.fma",
              "math.isnan", "math.isinf", "math.isfinite" },
            name);
    };

    /* The formulas of MLIR that are used.  The logarithm of the library is
       as fast, and right for subnormal numbers too.  */
    auto is_used = [&] (StringRef name)
    {
        if (!target.isgpu)
            return name == "math.tanh"
                   || (name == "math.log" && !target.vectormath);

        return llvm::is_contained<StringRef> (
            { "math.tanh", "math.asin", "math.acos", "math.erf", "math.erfc",
              "math.expm1", "math.log1p" },
            name);
    };

    RewritePatternSet set (func.getContext ());
    populateMathF32ExpansionPatterns (set, is_function);
    populateMathPolynomialApproximationPatterns (set, is_used);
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
