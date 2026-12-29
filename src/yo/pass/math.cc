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
#include "mlir/Dialect/SCF/IR/SCF.h"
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

/* Return the remainder R of X = n pi / 2 + r, and set N to the lower bits of n.
   X is finite and not below 2^22.  Only the bits of 2 / pi that decide about n
   modulo 4 and the digits of R are multiplied, with integers.  */
num_t
reduce_far (num_t x, num_t &n)
{
    Type wide = x.b->getI64Type ();
    num_t bits = to_bits (x), low = 0xffffffff;

    /* The size of X is m 2^(e - 30).  */
    num_t m = convert<arith::ExtUIOp> ((bits & 0x7fffff) | 0x800000, wide);
    num_t e = (shift_zeros (bits, 23) & 0xff) - 120;
    num_t place = e >> 5;
    num_t shift = num_t (32) - convert<arith::ExtUIOp> (e & 31, wide);

    /* Return word number PLACE + I of 2 / pi, which begins with one of zeros
       here.  */
    auto get_word = [&] (int i)
    {
        constexpr int64_t digits[]
            = { 0xa2f9836e, 0x4e441529, 0xfc2757d1, 0xf534ddc0,
                0xdb629599, 0x3c439041, 0xfe5163ab };
        num_t word = match (0, m);

        for (int k = 0; k < int (std::size (digits)); k++)
            word = select (place == k + 1 - i, digits[k], word);

        return word;
    };

    num_t words[4] = { get_word (0), get_word (1), get_word (2), get_word (3) };
    auto join_words = [&] (int i)
    {
        return shift_zeros ((words[i] << 32) | words[i + 1], shift) & low;
    };

    /* The turns in quarters, with 62 digits after the point.  */
    num_t turns = m * ((join_words (0) << 32) | join_words (1))
                  + shift_zeros (m * join_words (2), 32);
    num_t whole = (turns + (int64_t (1) << 61)) >> 62;
    num_t r = convert<arith::SIToFPOp> (turns - (whole << 62), x.v.getType ())
              * (0x1.921fb6p0 * 0x1p-62);

    n = convert<arith::TruncIOp> (whole, x.b->getI32Type ());
    n = select (bits < 0, num_t (0) - n, n);

    return select (bits < 0, r * -1, r);
}

/* Return the sine of X = n pi / 2 + r, or with SHIFT 1 the cosine, with a
   remainder R of at most pi / 4.  */
template <int shift>
num_t
compute_sincos (num_t x)
{
    num_t n = 0, count = round_to_nearest (x * 0x1.45f306p-1, n), r = x;

    for (double part : { -0x1.921fb6p0, 0x1.777a5cp-25, 0x1.ee59dap-50 })
        r = fma (count, part, r);

    /* That is exact while N has less than 22 bits.  Larger angles are rare, so
       this is a branch.  */
    num_t size = abs (x);
    num_t is_large = (size > 0x1p22) & (size < HUGE_VAL), is_any = is_large;
    Location loc = x.v.getLoc ();

    if (isa<VectorType> (is_large.v.getType ()))
        is_any = { *x.b, vector::ReductionOp::create (
                             *x.b, loc, vector::CombiningKind::OR, is_large) };

    auto branch = scf::IfOp::create (
        *x.b, loc, is_any,
        [&] (OpBuilder &b, Location)
        {
            num_t m = 0, far = reduce_far ({ b, x.v }, m);

            scf::YieldOp::create (b, loc,
                                  ValueRange{ select (is_large, far, r),
                                              select (is_large, m, n) });
        },
        [&] (OpBuilder &b, Location)
        { scf::YieldOp::create (b, loc, ValueRange{ r, n }); });

    r = { *x.b, branch.getResult (0) };
    n = { *x.b, branch.getResult (1) };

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

/* Return 1 / sqrt (X).  */
num_t
compute_rsqrt (num_t x)
{
    return num_t (1) / apply<math::SqrtOp> (x);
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

    for (int i = 0; i < 2; i++)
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

/* The logarithm with a base: log (2) in two parts, of which the first one has
   few digits, and the logarithm of e.  */
struct base
{
    double two, rest, e;
};

typedef struct base base_t;

constexpr base_t natural = { 0.693359375, -2.12194440e-4, 1 };
constexpr base_t binary = { 1, 0, 1.4426950408889634 };
constexpr base_t decimal
    = { 0.301025390625, 4.6050389811952e-6, 0.4342944819032518 };

/* Return the logarithm of X = 2^n (1 + f), where 1 + f is between the roots of
   1/2 and 2.  */
template <base_t base>
num_t
compute_log (num_t x)
{
    /* Numbers with less digits get all of them.  */
    num_t is_tiny = x < 0x1p-126;
    num_t bits = to_bits (select (is_tiny, x * 0x1p23, x)) - 0x3f3504f3;
    num_t k = bits >> 23;
    num_t f = to_float (bits - (k << 23) + 0x3f3504f3) - 1;
    num_t n = convert<arith::SIToFPOp> (k, getElementTypeOrSelf (x.v));

    n = select (is_tiny, n - 23, n);

    num_t p = polynomial (
        f, { 7.0376836292e-2, -1.1514610310e-1, 1.1676998740e-1,
             -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1,
             2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1 });

    /* The smallest parts come first, so that they keep their digits.  */
    num_t square = f * f;
    num_t low = p * f * square - square * 0.5;
    num_t y = low * base.e + n * base.rest + f * base.e + n * base.two;

    y = select (x == 0, -HUGE_VAL, y);
    y = select (x == HUGE_VAL, x, y);

    return select ((x < 0) | (x != x), NAN, y);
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

/* Return X^Y = 2^(y log2 (x)).  The product needs more digits than F32 has, so
   all of this is computed with F64.  */
num_t
compute_pow (num_t x, num_t y)
{
    Type wide = x.b->getF64Type ();
    num_t a = abs (x);

    /* a = 2^e f, with f from sqrt (1/2) to sqrt (2).  */
    num_t i = to_bits (convert<arith::ExtFOp> (a, wide));
    num_t e = (i - 0x3fe6a09e667f3bcd) >> 52;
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

/* Return the exponent in the bits of X, which is an F64 and not negative, also
   if X is too small to have one.  */
num_t
exponent (num_t x)
{
    num_t is_tiny = x < 0x1p-1022;
    num_t e = to_bits (select (is_tiny, x * 0x1p54, x)) >> 52;

    return select (is_tiny, e - 54, e);
}

/* Return the rest of X / Y, with the sign of X.  F64 has all digits of the
   whole part below 2^53.  Larger ones are rare, so they take a loop, which
   removes as much as is exact in each round.  */
num_t
compute_rem (num_t x, num_t y)
{
    Location loc = x.v.getLoc ();
    Type wide = x.b->getF64Type ();
    num_t a = convert<arith::ExtFOp> (abs (x), wide);
    num_t d = convert<arith::ExtFOp> (abs (y), wide);

    /* Without these, the loop below ends at once.  */
    num_t is_bad = (abs (y) == 0) | (abs (x) == HUGE_VAL) | (x != x) | (y != y);

    a = select (is_bad, 0, a);
    d = select (is_bad, 1, d);

    /* Take the largest D 2^K that keeps the whole part exact.  */
    auto reduce = [&] (num_t a, num_t scaled)
    {
        num_t whole = apply<math::TruncOp> (a / scaled);
        num_t rest = fma (whole * -1, scaled, a);

        return select (rest < 0, rest + scaled, rest);
    };

    auto loop = scf::WhileOp::create (
        *x.b, loc, a.v.getType (), a.v,
        [&] (OpBuilder &b, Location, ValueRange args)
        {
            num_t is_any = num_t (b, args[0]) >= num_t (b, d.v) * 0x1p50;

            if (isa<VectorType> (is_any.v.getType ()))
                is_any = { b, vector::ReductionOp::create (
                                  b, loc, vector::CombiningKind::OR, is_any) };

            scf::ConditionOp::create (b, loc, is_any, args);
        },
        [&] (OpBuilder &b, Location, ValueRange args)
        {
            num_t rest = { b, args[0] }, by = { b, d.v };
            num_t k = max (exponent (rest) - exponent (by) - 51, 0);

            /* 2^K alone may be too large.  */
            num_t half = k >> 1;
            num_t scaled = by * power (half) * power (k - half);

            scf::YieldOp::create (b, loc, reduce (rest, scaled).v);
        });

    num_t rest = reduce ({ *x.b, loop.getResult (0) }, d);
    num_t out = convert<arith::TruncFOp> (rest, getElementTypeOrSelf (x.v));

    out = select (abs (y) == HUGE_VAL, abs (x), out);

    return select (is_bad, NAN, sign (out, x));
}

/* Replace OP on F32 by the formula COMPUTE, with the help of REWRITER.  The one
   for the rest of a division is also for F64.  This fails for other types.  */
template <typename op_t, auto compute>
LogicalResult
lower (op_t op, PatternRewriter &rewriter)
{
    constexpr bool is_rest = std::is_same_v<op_t, arith::RemFOp>;
    Type t = getElementTypeOrSelf (op.getType ());

    if (!t.isF32 () && !(is_rest && t.isF64 ()))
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
        if (name == "math.log")
            return !target.isgpu && !target.vectormath;

        return llvm::is_contained<StringRef> (
            { "math.tanh", "math.atan", "math.asin", "math.acos", "math.erf",
              "math.erfc", "math.expm1", "math.log1p" },
            name);
    };

    RewritePatternSet set (func.getContext ());
    populateMathF32ExpansionPatterns (set, is_function);
    populateMathPolynomialApproximationPatterns (set, is_used);
    set.add (lower<math::ExpOp, compute_exp>)
        .add (lower<math::RsqrtOp, compute_rsqrt>)
        .add (lower<math::CbrtOp, compute_cbrt>)
        .add (lower<math::SinhOp, compute_sinh>)
        .add (lower<math::AsinhOp, compute_asinh>)
        .add (lower<math::Atan2Op, compute_atan2>);

    if (target.isgpu)
    {
        set.add (lower<math::SinOp, compute_sincos<0>>)
            .add (lower<math::CosOp, compute_sincos<1>>)
            .add (lower<math::PowFOp, compute_pow>);

        /* LLVM has no logarithms for GPUs of NVIDIA, and only a rough rest of
           a division.  */
        if (is_nvidia (target))
            set.add (lower<math::LogOp, compute_log<natural>>)
                .add (lower<math::Log2Op, compute_log<binary>>)
                .add (lower<math::Log10Op, compute_log<decimal>>)
                .add (lower<arith::RemFOp, compute_rem>);

        math::populateExpansionPatterns (
            set, { "tan", "cosh", "acosh", "atanh", "rsqrt" });
    }
    else
        set.add (lower<arith::RemFOp, compute_rem>);

    return applyPatternsGreedily (func, std::move (set));
}

}
