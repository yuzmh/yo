/* Functions like exp in place.
   SPDX-License-Identifier: MIT

   A call in a loop spills all registers, and few systems have such functions
   for vectors.  So steps compute the most common ones in place, with errors
   below 5 units in the last place.  All others come from the C library on
   processors.  A GPU has no library, and computes all of them in place.

   Smaller floats are computed as F32.  */

#include "gen.h"

#include <cmath>

#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace yo {

namespace {

/* Writes arithmetic with F32, for a number or a vector of the type of LIKE.  */
struct Math {
    ImplicitLocOpBuilder b;
    Type real, integer;

    Math(Operation *op, PatternRewriter &rewriter)
        : b(op->getLoc(), rewriter), real(op->getResult(0).getType()),
          integer(b.getI32Type())
    {
        if (auto shaped = dyn_cast<ShapedType>(real))
            integer = shaped.clone(integer);
    }

    Value make(Type t, TypedAttr one)
    {
        if (auto shaped = dyn_cast<ShapedType>(t))
            one = DenseElementsAttr::get(shaped, Attribute(one));

        return arith::ConstantOp::create(b, one);
    }

    Value num(double x) { return make(real, b.getF32FloatAttr(float(x))); }
    Value bits(int32_t x) { return make(integer, b.getI32IntegerAttr(x)); }

    Value add(Value x, Value y)
    {
        return arith::AddFOp::create(b, x, y, arith::FastMathFlags::contract);
    }
    Value mul(Value x, Value y)
    {
        return arith::MulFOp::create(b, x, y, arith::FastMathFlags::contract);
    }

    Value div(Value x, Value y) { return arith::DivFOp::create(b, x, y); }
    Value neg(Value x) { return arith::NegFOp::create(b, x); }
    Value abs(Value x) { return math::AbsFOp::create(b, x); }

    /* The size of X with the sign of Y.  */
    Value sign(Value x, Value y) { return math::CopySignOp::create(b, x, y); }

    /* X * Y + Z, joined where the device can.  */
    Value fma(Value x, Value y, Value z) { return add(mul(x, y), z); }

    /* The polynomial of X with the coefficients LIST, the highest first.  */
    Value poly(Value x, ArrayRef<double> list)
    {
        Value sum = num(list[0]);
        for (double c : list.drop_front())
            sum = fma(sum, x, num(c));

        return sum;
    }

    Value choose(arith::CmpFPredicate how, Value x, Value y, Value a, Value b_)
    {
        return arith::SelectOp::create(b, arith::CmpFOp::create(b, how, x, y),
                                       a, b_);
    }

    Value asint(Value x) { return arith::BitcastOp::create(b, integer, x); }
    Value asreal(Value x) { return arith::BitcastOp::create(b, real, x); }

    /* Return the integer that is nearest to X as a float, and N as its number.
       In this sum, the last digit counts ones.  It is certain for NaN too,
       unlike a cast.  */
    Value nearest(Value x, Value &n)
    {
        Value big = num(0x1.8p23);
        Value sum = arith::AddFOp::create(b, x, big);

        n = arith::SubIOp::create(b, asint(sum), bits(0x4b400000));

        return arith::SubFOp::create(b, sum, big);
    }

    /* Return 2 to the power N, for normal results.  */
    Value power(Value n)
    {
        n = arith::AddIOp::create(b, n, bits(127));

        return asreal(arith::ShLIOp::create(b, n, bits(23)));
    }
};

/* exp (x) = 2^n exp (r), with a remainder R of at most log (2) / 2.  */
struct Exp : OpRewritePattern<math::ExpOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::ExpOp op, PatternRewriter &b) const final
    {
        if (!getElementTypeOrSelf(op.getType()).isF32())
            return failure();

        Math m(op, b);
        using arith::CmpFPredicate;

        /* Beyond these, the result is 0 or infinite.  NaN stays.  */
        Value x = op.getOperand(), lo = m.num(-105), hi = m.num(90);
        x = m.choose(CmpFPredicate::OLT, x, lo, lo, x);
        x = m.choose(CmpFPredicate::OGT, x, hi, hi, x);

        Value n;
        Value count = m.nearest(m.mul(x, m.num(0x1.715476p0)), n);

        /* log (2) in two parts, so that the first product is exact.  */
        Value r = m.fma(count, m.num(-0.693359375), x);
        r = m.fma(count, m.num(2.12194440e-4), r);

        Value p = m.poly(r, {0x1.0e4020p-7, 0x1.573e2ep-5, 0x1.555e66p-3,
                             0x1.fffdb6p-2, 0x1.ffffecp-1});
        p = m.mul(p, r);

        /* Two factors, so that small results lose their digits only once.  */
        Value half = arith::ShRSIOp::create(m.b, n, m.bits(1));
        Value rest = arith::SubIOp::create(m.b, n, half);
        Value scale = m.power(half);

        b.replaceOp(op, arith::MulFOp::create(m.b, m.fma(scale, p, scale),
                                              m.power(rest)));

        return success();
    }
};

/* sin and cos of x = n pi / 2 + r, with a remainder R of at most pi / 4.  */
template <typename Op, int shift> struct Wave : OpRewritePattern<Op> {
    using OpRewritePattern<Op>::OpRewritePattern;

    LogicalResult matchAndRewrite(Op op, PatternRewriter &b) const final
    {
        if (!getElementTypeOrSelf(op.getType()).isF32())
            return failure();

        Math m(op, b);
        Value x = op.getOperand(), n;
        Value count = m.nearest(m.mul(x, m.num(0x1.45f306p-1)), n);
        auto join = [&](double part, Value sum) -> Value {
            return math::FmaOp::create(m.b, count, m.num(part), sum);
        };
        Value r = join(-0x1.921fb6p0, x);
        r = join(0x1.777a5cp-25, r);
        r = join(0x1.ee59dap-50, r);

        Value square = m.mul(r, r);
        Value sine = m.poly(square, {2.7183114939898219064e-6,
                                     -1.98393348360966317347e-4,
                                     8.3333293858894631756e-3,
                                     -0.166666666416265235595});
        sine = m.fma(m.mul(sine, square), r, r);
        Value cosine = m.poly(square, {2.44331571e-5, -1.38873162e-3,
                                       4.16666456e-2, -0.5, 1});

        /* A quarter of a turn exchanges them, and a half turns the sign.  */
        n = arith::AddIOp::create(m.b, n, m.bits(shift));
        Value odd = arith::CmpIOp::create(
            m.b, arith::CmpIPredicate::ne,
            arith::AndIOp::create(m.b, n, m.bits(1)), m.bits(0));
        Value out = arith::SelectOp::create(m.b, odd, cosine, sine);
        Value sign = arith::ShLIOp::create(
            m.b, arith::AndIOp::create(m.b, n, m.bits(2)), m.bits(30));

        b.replaceOp(op, m.asreal(arith::XOrIOp::create(m.b, m.asint(out), sign)));

        return success();
    }
};

/* The root of the third degree: a first guess from the bits, which divides the
   exponent by three, and two steps of Halley.  */
struct Cbrt : OpRewritePattern<math::CbrtOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::CbrtOp op, PatternRewriter &b) const final
    {
        if (!op.getType().isF32())
            return failure();

        Math m(op, b);
        using arith::CmpFPredicate;
        Value x = op.getOperand(), size = m.abs(x);

        /* Subnormal numbers become normal.  */
        Value low = m.num(0x1p-126);
        Value a = m.choose(CmpFPredicate::OLT, size, low,
                           m.mul(size, m.num(0x1p24)), size);
        Value y = m.asreal(arith::AddIOp::create(
            m.b, arith::DivUIOp::create(m.b, m.asint(a), m.bits(3)),
            m.bits(0x2a5137a0)));

        for (int i = 0; i < 2; i++) {
            Value cube = m.mul(m.mul(y, y), y);
            Value off = m.add(cube, m.neg(a));
            Value sum = m.add(m.mul(cube, m.num(2)), a);
            y = m.add(y, m.neg(m.mul(y, m.div(off, sum))));
        }

        y = m.choose(CmpFPredicate::OLT, size, low, m.mul(y, m.num(0x1p-8)), y);

        /* 0, infinity and NaN stay.  */
        y = m.choose(CmpFPredicate::OEQ, m.add(x, x), x, x, m.sign(y, x));
        b.replaceOp(op, m.choose(CmpFPredicate::UNO, x, x, x, y));

        return success();
    }
};

/* sinh from expm1, so that small numbers keep their digits.  */
struct Sinh : OpRewritePattern<math::SinhOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::SinhOp op, PatternRewriter &b) const final
    {
        if (!op.getType().isF32())
            return failure();

        Math m(op, b);
        Value x = op.getOperand(), a = m.abs(x), half = m.num(0.5);
        Value e = math::ExpM1Op::create(m.b, a);
        Value low = m.mul(half, m.add(e, m.div(e, m.add(e, m.num(1)))));

        /* The result may be finite where exp (a) is not.  */
        Value root = math::ExpOp::create(m.b, m.mul(half, a));
        Value high = m.mul(m.mul(half, root), root);
        Value y = m.choose(arith::CmpFPredicate::OGT, a, m.num(40), high, low);

        /* These have no other digits.  */
        y = m.choose(arith::CmpFPredicate::OLT, a, m.num(0x1p-13), a, y);
        b.replaceOp(op, m.sign(y, x));

        return success();
    }
};

/* asinh from log1p, for the same reason.  */
struct Asinh : OpRewritePattern<math::AsinhOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::AsinhOp op, PatternRewriter &b) const final
    {
        if (!op.getType().isF32())
            return failure();

        Math m(op, b);
        Value x = op.getOperand(), a = m.abs(x), one = m.num(1);
        Value square = m.mul(a, a);
        Value root = math::SqrtOp::create(m.b, m.add(square, one));
        Value low = math::Log1pOp::create(
            m.b, m.add(a, m.div(square, m.add(one, root))));
        Value high = m.add(math::LogOp::create(m.b, a), m.num(0x1.62e43p-1));

        b.replaceOp(op, m.sign(m.choose(arith::CmpFPredicate::OGT, a, m.num(1e9),
                                        high, low),
                               x));

        return success();
    }
};

/* The angle in the first eighth of the circle, and then in the right one.  */
struct Angle : OpRewritePattern<math::Atan2Op> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::Atan2Op op, PatternRewriter &b) const final
    {
        if (!op.getType().isF32())
            return failure();

        Math m(op, b);
        using arith::CmpFPredicate;
        Value y = op.getLhs(), x = op.getRhs(), zero = m.num(0);
        Value up = m.abs(y), side = m.abs(x);
        Value most = arith::MaximumFOp::create(m.b, up, side);
        Value least = arith::MinimumFOp::create(m.b, up, side);

        /* Also for two zeros and for two infinite sides.  */
        Value equal = m.choose(CmpFPredicate::OEQ, up, zero, zero, m.num(1));
        Value part = m.choose(CmpFPredicate::OEQ, up, side, equal,
                              m.div(least, most));

        /* atan (t) = pi / 4 + atan ((t - 1) / (t + 1)), for the larger t.  */
        Value far = m.num(0x1.a8279ap-2), one = m.num(1), quarter = m.num(0);
        Value t = m.choose(CmpFPredicate::OGT, part, far,
                           m.div(m.add(part, m.num(-1)), m.add(part, one)), part);
        quarter = m.choose(CmpFPredicate::OGT, part, far, m.num(0x1.921fb6p-1),
                           quarter);
        Value square = m.mul(t, t);
        Value sum = m.poly(square, {8.05374449538e-2, -1.38776856032e-1,
                                    1.99777106478e-1, -3.33329491539e-1});
        Value turn = m.add(quarter, m.fma(m.mul(sum, square), t, t));

        turn = m.choose(CmpFPredicate::OGT, up, side,
                        m.add(m.num(0x1.921fb6p0), m.neg(turn)), turn);
        turn = m.choose(CmpFPredicate::OLT, m.sign(m.num(1), x), zero,
                        m.add(m.num(0x1.921fb6p1), m.neg(turn)), turn);
        b.replaceOp(op, m.sign(turn, y));

        return success();
    }
};

struct Atan : OpRewritePattern<math::AtanOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::AtanOp op, PatternRewriter &b) const final
    {
        if (!op.getType().isF32())
            return failure();

        Math m(op, b);
        b.replaceOpWithNewOp<math::Atan2Op>(op, op.getOperand(), m.num(1));

        return success();
    }
};

/* a^y = 2^(y log2 (a)).  The product needs more digits than F32 has, so all of
   this is computed with F64.  */
struct Power : OpRewritePattern<math::PowFOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::PowFOp op, PatternRewriter &b) const final;
};

LogicalResult Power::matchAndRewrite(math::PowFOp op, PatternRewriter &b) const
{
    if (!op.getType().isF32())
        return failure();

    Math m(op, b);
    using arith::CmpFPredicate;
    Value x = op.getLhs(), y = op.getRhs(), a = m.abs(x);
    Value one = m.num(1), zero = m.num(0);

    Type wide = m.b.getF64Type(), word = m.b.getI64Type();
    auto num = [&](double v) { return m.make(wide, m.b.getF64FloatAttr(v)); };
    auto bits = [&](int64_t v) { return m.make(word, m.b.getI64IntegerAttr(v)); };
    auto poly = [&](Value v, ArrayRef<double> list) {
        Value sum = num(list[0]);
        for (double c : list.drop_front())
            sum = m.fma(sum, v, num(c));
        return sum;
    };

    /* a = 2^e f, with f from sqrt (1/2) to sqrt (2).  */
    Value i = arith::BitcastOp::create(m.b, word,
                                       arith::ExtFOp::create(m.b, wide, a));
    Value start = bits(0x3fe6a09e667f3bcd);
    Value e = arith::ShRSIOp::create(
        m.b, arith::SubIOp::create(m.b, i, start), bits(52));
    Value f = arith::BitcastOp::create(
        m.b, wide,
        arith::SubIOp::create(m.b, i, arith::ShLIOp::create(m.b, e, bits(52))));

    /* log (f) = 2 atanh (s), as a series.  */
    Value s = m.div(m.add(f, num(-1)), m.add(f, num(1)));
    Value series = poly(m.mul(s, s), {2.0 / 13, 2.0 / 11, 2.0 / 9, 2.0 / 7,
                                      2.0 / 5, 2.0 / 3, 2.0});
    Value lg = m.fma(m.mul(series, s), num(0x1.71547652b82fep0),
                     arith::SIToFPOp::create(m.b, wide, e));
    Value inf = num(HUGE_VAL);
    lg = m.choose(CmpFPredicate::OEQ, a, zero, m.neg(inf), lg);
    lg = m.choose(CmpFPredicate::OEQ, a, m.num(HUGE_VAL), inf, lg);

    /* 2^t = 2^n 2^r.  Beyond these limits, the result is 0 or infinite.  */
    Value t = m.mul(lg, arith::ExtFOp::create(m.b, wide, y));
    t = m.choose(CmpFPredicate::OLT, t, num(-200), num(-200), t);
    t = m.choose(CmpFPredicate::OGT, t, num(200), num(200), t);
    Value big = num(0x1.8p52);
    Value sum = arith::AddFOp::create(m.b, t, big);
    Value n = arith::SubIOp::create(
        m.b, arith::BitcastOp::create(m.b, word, sum), bits(0x4338000000000000));
    Value r = m.mul(m.add(t, m.neg(arith::SubFOp::create(m.b, sum, big))),
                    num(0x1.62e42fefa39efp-1));
    Value p = poly(r, {1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24,
                       1.0 / 6, 0.5, 1, 1});
    Value scale = arith::BitcastOp::create(
        m.b, wide,
        arith::ShLIOp::create(m.b, arith::AddIOp::create(m.b, n, bits(1023)),
                              bits(52)));
    Value out = arith::TruncFOp::create(m.b, m.real, m.mul(p, scale));

    /* Negative numbers only have powers with whole exponents.  */
    Value half = m.mul(y, m.num(0.5));
    Value odd = m.choose(CmpFPredicate::ONE, math::FloorOp::create(m.b, half),
                         half, m.sign(one, x), one);
    Value isnan = m.num(NAN);
    Value whole = math::TruncOp::create(m.b, y);
    Value minus = m.choose(CmpFPredicate::OEQ, whole, y, m.sign(out, odd), out);
    Value bad = m.choose(CmpFPredicate::ONE, whole, y, isnan, minus);
    bad = m.choose(CmpFPredicate::OEQ, a, zero, minus, bad);
    bad = m.choose(CmpFPredicate::OEQ, a, m.num(HUGE_VAL), minus, bad);
    out = m.choose(CmpFPredicate::OLT, m.sign(one, x), zero, bad, out);

    /* The standard of C wants 1 in these cases, even with NaN.  */
    out = m.choose(CmpFPredicate::UNO, x, x, isnan, out);
    Value side = m.choose(CmpFPredicate::OEQ, m.abs(y), m.num(HUGE_VAL), one, out);
    out = m.choose(CmpFPredicate::OEQ, x, m.num(-1), side, out);
    out = m.choose(CmpFPredicate::OEQ, x, one, one, out);
    b.replaceOp(op, m.choose(CmpFPredicate::OEQ, y, zero, one, out));

    return success();
}

struct Inline : PassWrapper<Inline, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Inline)

    bool isgpu, haslog;

    explicit Inline(const Target &target)
        : isgpu(target.isgpu), haslog(target.vectormath)
    {
    }

    StringRef getArgument() const final { return "yo-func"; }
    StringRef getDescription() const final { return "Compute functions"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<arith::ArithDialect, math::MathDialect,
                 vector::VectorDialect>();
    }

    void runOnOperation() final;
};

void Inline::runOnOperation()
{
    /* Those that every device has as instructions.  */
    auto isfunction = [](StringRef name) {
        static const llvm::StringSet<> others = {
            "math.absf",  "math.ceil",     "math.floor",    "math.roundeven",
            "math.trunc", "math.copysign", "math.sqrt",     "math.fma",
            "math.isnan", "math.isinf",    "math.isfinite"};

        return !others.contains(name);
    };

    /* The logarithm of the library is as fast, and right for subnormal numbers
       too.  */
    auto isours = [this](StringRef name) {
        static const llvm::StringSet<> gpu = {
            "math.tanh", "math.asin",  "math.acos", "math.erf",
            "math.erfc", "math.expm1", "math.log1p"};

        return isgpu ? gpu.contains(name)
                     : name == "math.tanh" || (!haslog && name == "math.log");
    };

    RewritePatternSet set(&getContext());
    populateMathF32ExpansionPatterns(set, isfunction);
    populateMathPolynomialApproximationPatterns(set, isours);
    set.add<Exp>(&getContext());

    if (isgpu) {
        set.add<Wave<math::SinOp, 0>, Wave<math::CosOp, 1>, Cbrt, Sinh, Asinh,
                Atan, Angle, Power>(&getContext());
        math::populateExpansionPatterns(
            set, {"tan", "cosh", "acosh", "atanh", "rsqrt"});
    }

    if (failed(applyPatternsGreedily(getOperation(), std::move(set))))
        signalPassFailure();
}

} // namespace

std::unique_ptr<Pass> newfunc(const Target &target)
{
    return std::make_unique<Inline>(target);
}

} // namespace yo
