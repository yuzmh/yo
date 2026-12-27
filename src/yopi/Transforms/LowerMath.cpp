//===- LowerMath.cpp - Functions like exp in place ------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A call in a loop spills all registers, and few systems have such functions
// for vectors. So steps compute the most common ones in place, with errors
// below 5 units in the last place. All others come from the C library on
// processors. A GPU has no library, and computes all of them in place.
//
// Smaller floats are computed as F32.
//
//===----------------------------------------------------------------------===//

#include "yopi/Pipeline.h"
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

namespace yopi {

namespace {

/// Writes arithmetic with F32, for a number or a vector of the type of Like.
struct MathBuilder {
    ImplicitLocOpBuilder B;
    Type Real, Integer;

    MathBuilder(Operation *Op, PatternRewriter &Rewriter)
        : B(Op->getLoc(), Rewriter), Real(Op->getResult(0).getType()),
          Integer(B.getI32Type())
    {
        if (auto Shaped = dyn_cast<ShapedType>(Real))
            Integer = Shaped.clone(Integer);
    }

    Value make(Type T, TypedAttr One)
    {
        if (auto Shaped = dyn_cast<ShapedType>(T))
            One = DenseElementsAttr::get(Shaped, Attribute(One));

        return arith::ConstantOp::create(B, One);
    }

    Value constant(double X) { return make(Real, B.getF32FloatAttr(float(X))); }
    Value getBits(int32_t X) { return make(Integer, B.getI32IntegerAttr(X)); }

    Value add(Value X, Value Y)
    {
        return arith::AddFOp::create(B, X, Y, arith::FastMathFlags::contract);
    }
    Value mul(Value X, Value Y)
    {
        return arith::MulFOp::create(B, X, Y, arith::FastMathFlags::contract);
    }

    Value div(Value X, Value Y) { return arith::DivFOp::create(B, X, Y); }
    Value neg(Value X) { return arith::NegFOp::create(B, X); }
    Value abs(Value X) { return math::AbsFOp::create(B, X); }

    /// The size of \p X with the sign of \p Y.
    Value sign(Value X, Value Y) { return math::CopySignOp::create(B, X, Y); }

    /// \p X * \p Y + \p Z, joined where the device can.
    Value fma(Value X, Value Y, Value Z) { return add(mul(X, Y), Z); }

    /// The polynomial of \p X with the coefficients \p List, the highest first.
    Value polynomial(Value X, ArrayRef<double> List)
    {
        Value Sum = constant(List[0]);
        for (double C : List.drop_front())
            Sum = fma(Sum, X, constant(C));

        return Sum;
    }

    Value choose(arith::CmpFPredicate How, Value X, Value Y, Value IfTrue,
                 Value IfFalse)
    {
        return arith::SelectOp::create(B, arith::CmpFOp::create(B, How, X, Y),
                                       IfTrue, IfFalse);
    }

    Value asInt(Value X) { return arith::BitcastOp::create(B, Integer, X); }
    Value asReal(Value X) { return arith::BitcastOp::create(B, Real, X); }

    /// Return the integer that is nearest to \p X as a float, and \p N as its
    /// number. In this sum, the last digit counts ones. It is certain for NaN
    /// too, unlike a cast.
    Value roundToNearest(Value X, Value &N)
    {
        Value Big = constant(0x1.8p23);
        Value Sum = arith::AddFOp::create(B, X, Big);

        N = arith::SubIOp::create(B, asInt(Sum), getBits(0x4b400000));

        return arith::SubFOp::create(B, Sum, Big);
    }

    /// Return 2 to the power \p N, for normal results.
    Value power(Value N)
    {
        N = arith::AddIOp::create(B, N, getBits(127));

        return asReal(arith::ShLIOp::create(B, N, getBits(23)));
    }
};

/// exp (x) = 2^n exp (r), with a remainder R of at most log (2) / 2.
struct LowerExp : OpRewritePattern<math::ExpOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::ExpOp Op, PatternRewriter &B) const final
    {
        if (!getElementTypeOrSelf(Op.getType()).isF32())
            return failure();

        MathBuilder M(Op, B);
        using arith::CmpFPredicate;

        // Beyond these, the result is 0 or infinite. NaN stays.
        Value X = Op.getOperand(), Lo = M.constant(-105), Hi = M.constant(90);
        X = M.choose(CmpFPredicate::OLT, X, Lo, Lo, X);
        X = M.choose(CmpFPredicate::OGT, X, Hi, Hi, X);

        Value N;
        Value Count = M.roundToNearest(M.mul(X, M.constant(0x1.715476p0)), N);

        // log (2) in two parts, so that the first product is exact.
        Value R = M.fma(Count, M.constant(-0.693359375), X);
        R = M.fma(Count, M.constant(2.12194440e-4), R);

        Value P = M.polynomial(R, {0x1.0e4020p-7, 0x1.573e2ep-5, 0x1.555e66p-3,
                             0x1.fffdb6p-2, 0x1.ffffecp-1});
        P = M.mul(P, R);

        // Two factors, so that small results lose their digits only once.
        Value Half = arith::ShRSIOp::create(M.B, N, M.getBits(1));
        Value Rest = arith::SubIOp::create(M.B, N, Half);
        Value Scale = M.power(Half);

        B.replaceOp(Op, arith::MulFOp::create(M.B, M.fma(Scale, P, Scale),
                                              M.power(Rest)));

        return success();
    }
};

/// sin and cos of x = n pi / 2 + r, with a remainder R of at most pi / 4.
template <typename OpTy, int shift> struct LowerSinCos : OpRewritePattern<OpTy> {
    using OpRewritePattern<OpTy>::OpRewritePattern;

    LogicalResult matchAndRewrite(OpTy Op, PatternRewriter &B) const final
    {
        if (!getElementTypeOrSelf(Op.getType()).isF32())
            return failure();

        MathBuilder M(Op, B);
        Value X = Op.getOperand(), N;
        Value Count = M.roundToNearest(M.mul(X, M.constant(0x1.45f306p-1)), N);
        auto Join = [&](double Part, Value Sum) -> Value {
            return math::FmaOp::create(M.B, Count, M.constant(Part), Sum);
        };
        Value R = Join(-0x1.921fb6p0, X);
        R = Join(0x1.777a5cp-25, R);
        R = Join(0x1.ee59dap-50, R);

        Value Square = M.mul(R, R);
        Value Sine = M.polynomial(Square, {2.7183114939898219064e-6,
                                     -1.98393348360966317347e-4,
                                     8.3333293858894631756e-3,
                                     -0.166666666416265235595});
        Sine = M.fma(M.mul(Sine, Square), R, R);
        Value Cosine = M.polynomial(Square, {2.44331571e-5, -1.38873162e-3,
                                       4.16666456e-2, -0.5, 1});

        // A quarter of a turn exchanges them, and a half turns the sign.
        N = arith::AddIOp::create(M.B, N, M.getBits(shift));
        Value Odd = arith::CmpIOp::create(
            M.B, arith::CmpIPredicate::ne,
            arith::AndIOp::create(M.B, N, M.getBits(1)), M.getBits(0));
        Value Out = arith::SelectOp::create(M.B, Odd, Cosine, Sine);
        Value Sign = arith::ShLIOp::create(
            M.B, arith::AndIOp::create(M.B, N, M.getBits(2)), M.getBits(30));

        B.replaceOp(Op, M.asReal(arith::XOrIOp::create(M.B, M.asInt(Out), Sign)));

        return success();
    }
};

/// The root of the third degree: a first guess from the bits, which divides the
/// exponent by three, and two steps of Halley.
struct LowerCbrt : OpRewritePattern<math::CbrtOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::CbrtOp Op, PatternRewriter &B) const final
    {
        if (!Op.getType().isF32())
            return failure();

        MathBuilder M(Op, B);
        using arith::CmpFPredicate;
        Value X = Op.getOperand(), Size = M.abs(X);

        // Subnormal numbers become normal.
        Value Low = M.constant(0x1p-126);
        Value A = M.choose(CmpFPredicate::OLT, Size, Low,
                           M.mul(Size, M.constant(0x1p24)), Size);
        Value Y = M.asReal(arith::AddIOp::create(
            M.B, arith::DivUIOp::create(M.B, M.asInt(A), M.getBits(3)),
            M.getBits(0x2a5137a0)));

        for (int I = 0; I < 2; I++) {
            Value Cube = M.mul(M.mul(Y, Y), Y);
            Value Off = M.add(Cube, M.neg(A));
            Value Sum = M.add(M.mul(Cube, M.constant(2)), A);
            Y = M.add(Y, M.neg(M.mul(Y, M.div(Off, Sum))));
        }

        Y = M.choose(CmpFPredicate::OLT, Size, Low, M.mul(Y, M.constant(0x1p-8)), Y);

        // 0, infinity and NaN stay.
        Y = M.choose(CmpFPredicate::OEQ, M.add(X, X), X, X, M.sign(Y, X));
        B.replaceOp(Op, M.choose(CmpFPredicate::UNO, X, X, X, Y));

        return success();
    }
};

/// sinh from expm1, so that small numbers keep their digits.
struct LowerSinh : OpRewritePattern<math::SinhOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::SinhOp Op, PatternRewriter &B) const final
    {
        if (!Op.getType().isF32())
            return failure();

        MathBuilder M(Op, B);
        Value X = Op.getOperand(), A = M.abs(X), Half = M.constant(0.5);
        Value E = math::ExpM1Op::create(M.B, A);
        Value Low = M.mul(Half, M.add(E, M.div(E, M.add(E, M.constant(1)))));

        // The result may be finite where exp (a) is not.
        Value Root = math::ExpOp::create(M.B, M.mul(Half, A));
        Value High = M.mul(M.mul(Half, Root), Root);
        Value Y = M.choose(arith::CmpFPredicate::OGT, A, M.constant(40), High, Low);

        // These have no other digits.
        Y = M.choose(arith::CmpFPredicate::OLT, A, M.constant(0x1p-13), A, Y);
        B.replaceOp(Op, M.sign(Y, X));

        return success();
    }
};

/// asinh from log1p, for the same reason.
struct LowerAsinh : OpRewritePattern<math::AsinhOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::AsinhOp Op, PatternRewriter &B) const final
    {
        if (!Op.getType().isF32())
            return failure();

        MathBuilder M(Op, B);
        Value X = Op.getOperand(), A = M.abs(X), One = M.constant(1);
        Value Square = M.mul(A, A);
        Value Root = math::SqrtOp::create(M.B, M.add(Square, One));
        Value Low = math::Log1pOp::create(
            M.B, M.add(A, M.div(Square, M.add(One, Root))));
        Value High = M.add(math::LogOp::create(M.B, A), M.constant(0x1.62e43p-1));

        B.replaceOp(Op, M.sign(M.choose(arith::CmpFPredicate::OGT, A, M.constant(1e9),
                                        High, Low),
                               X));

        return success();
    }
};

/// The angle in the first eighth of the circle, and then in the right one.
struct LowerAtan2 : OpRewritePattern<math::Atan2Op> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::Atan2Op Op, PatternRewriter &B) const final
    {
        if (!Op.getType().isF32())
            return failure();

        MathBuilder M(Op, B);
        using arith::CmpFPredicate;
        Value Y = Op.getLhs(), X = Op.getRhs(), Zero = M.constant(0);
        Value Up = M.abs(Y), Side = M.abs(X);
        Value Most = arith::MaximumFOp::create(M.B, Up, Side);
        Value Least = arith::MinimumFOp::create(M.B, Up, Side);

        // Also for two zeros and for two infinite sides.
        Value Equal = M.choose(CmpFPredicate::OEQ, Up, Zero, Zero, M.constant(1));
        Value Part = M.choose(CmpFPredicate::OEQ, Up, Side, Equal,
                              M.div(Least, Most));

        // atan (t) = pi / 4 + atan ((t - 1) / (t + 1)), for the larger t.
        Value Far = M.constant(0x1.a8279ap-2), One = M.constant(1), Quarter = M.constant(0);
        Value T = M.choose(CmpFPredicate::OGT, Part, Far,
                           M.div(M.add(Part, M.constant(-1)), M.add(Part, One)), Part);
        Quarter = M.choose(CmpFPredicate::OGT, Part, Far, M.constant(0x1.921fb6p-1),
                           Quarter);
        Value Square = M.mul(T, T);
        Value Sum = M.polynomial(Square, {8.05374449538e-2, -1.38776856032e-1,
                                    1.99777106478e-1, -3.33329491539e-1});
        Value Turn = M.add(Quarter, M.fma(M.mul(Sum, Square), T, T));

        Turn = M.choose(CmpFPredicate::OGT, Up, Side,
                        M.add(M.constant(0x1.921fb6p0), M.neg(Turn)), Turn);
        Turn = M.choose(CmpFPredicate::OLT, M.sign(M.constant(1), X), Zero,
                        M.add(M.constant(0x1.921fb6p1), M.neg(Turn)), Turn);
        B.replaceOp(Op, M.sign(Turn, Y));

        return success();
    }
};

struct LowerAtan : OpRewritePattern<math::AtanOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::AtanOp Op, PatternRewriter &B) const final
    {
        if (!Op.getType().isF32())
            return failure();

        MathBuilder M(Op, B);
        B.replaceOpWithNewOp<math::Atan2Op>(Op, Op.getOperand(), M.constant(1));

        return success();
    }
};

/// a^y = 2^(y log2 (a)). The product needs more digits than F32 has, so all of
/// this is computed with F64.
struct LowerPow : OpRewritePattern<math::PowFOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(math::PowFOp Op, PatternRewriter &B) const final;
};

LogicalResult LowerPow::matchAndRewrite(math::PowFOp Op, PatternRewriter &B) const
{
    if (!Op.getType().isF32())
        return failure();

    MathBuilder M(Op, B);
    using arith::CmpFPredicate;
    Value X = Op.getLhs(), Y = Op.getRhs(), A = M.abs(X);
    Value One = M.constant(1), Zero = M.constant(0);

    Type Wide = M.B.getF64Type(), Word = M.B.getI64Type();
    auto Num = [&](double V) { return M.make(Wide, M.B.getF64FloatAttr(V)); };
    auto Bits = [&](int64_t V) { return M.make(Word, M.B.getI64IntegerAttr(V)); };
    auto Poly = [&](Value V, ArrayRef<double> List) {
        Value Sum = Num(List[0]);
        for (double C : List.drop_front())
            Sum = M.fma(Sum, V, Num(C));
        return Sum;
    };

    // a = 2^e f, with f from sqrt (1/2) to sqrt (2).
    Value I = arith::BitcastOp::create(M.B, Word,
                                       arith::ExtFOp::create(M.B, Wide, A));
    Value Start = Bits(0x3fe6a09e667f3bcd);
    Value E = arith::ShRSIOp::create(
        M.B, arith::SubIOp::create(M.B, I, Start), Bits(52));
    Value F = arith::BitcastOp::create(
        M.B, Wide,
        arith::SubIOp::create(M.B, I, arith::ShLIOp::create(M.B, E, Bits(52))));

    // log (f) = 2 atanh (s), as a series.
    Value S = M.div(M.add(F, Num(-1)), M.add(F, Num(1)));
    Value Series = Poly(M.mul(S, S), {2.0 / 13, 2.0 / 11, 2.0 / 9, 2.0 / 7,
                                      2.0 / 5, 2.0 / 3, 2.0});
    Value Lg = M.fma(M.mul(Series, S), Num(0x1.71547652b82fep0),
                     arith::SIToFPOp::create(M.B, Wide, E));
    Value Inf = Num(HUGE_VAL);
    Lg = M.choose(CmpFPredicate::OEQ, A, Zero, M.neg(Inf), Lg);
    Lg = M.choose(CmpFPredicate::OEQ, A, M.constant(HUGE_VAL), Inf, Lg);

    // 2^t = 2^n 2^r. Beyond these limits, the result is 0 or infinite.
    Value T = M.mul(Lg, arith::ExtFOp::create(M.B, Wide, Y));
    T = M.choose(CmpFPredicate::OLT, T, Num(-200), Num(-200), T);
    T = M.choose(CmpFPredicate::OGT, T, Num(200), Num(200), T);
    Value Big = Num(0x1.8p52);
    Value Sum = arith::AddFOp::create(M.B, T, Big);
    Value N = arith::SubIOp::create(
        M.B, arith::BitcastOp::create(M.B, Word, Sum), Bits(0x4338000000000000));
    Value R = M.mul(M.add(T, M.neg(arith::SubFOp::create(M.B, Sum, Big))),
                    Num(0x1.62e42fefa39efp-1));
    Value P = Poly(R, {1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24,
                       1.0 / 6, 0.5, 1, 1});
    Value Scale = arith::BitcastOp::create(
        M.B, Wide,
        arith::ShLIOp::create(M.B, arith::AddIOp::create(M.B, N, Bits(1023)),
                              Bits(52)));
    Value Out = arith::TruncFOp::create(M.B, M.Real, M.mul(P, Scale));

    // Negative numbers only have powers with whole exponents.
    Value Half = M.mul(Y, M.constant(0.5));
    Value Odd = M.choose(CmpFPredicate::ONE, math::FloorOp::create(M.B, Half),
                         Half, M.sign(One, X), One);
    Value IsNaN = M.constant(NAN);
    Value Whole = math::TruncOp::create(M.B, Y);
    Value Minus = M.choose(CmpFPredicate::OEQ, Whole, Y, M.sign(Out, Odd), Out);
    Value Bad = M.choose(CmpFPredicate::ONE, Whole, Y, IsNaN, Minus);
    Bad = M.choose(CmpFPredicate::OEQ, A, Zero, Minus, Bad);
    Bad = M.choose(CmpFPredicate::OEQ, A, M.constant(HUGE_VAL), Minus, Bad);
    Out = M.choose(CmpFPredicate::OLT, M.sign(One, X), Zero, Bad, Out);

    // The standard of C wants 1 in these cases, even with NaN.
    Out = M.choose(CmpFPredicate::UNO, X, X, IsNaN, Out);
    Value Side = M.choose(CmpFPredicate::OEQ, M.abs(Y), M.constant(HUGE_VAL), One, Out);
    Out = M.choose(CmpFPredicate::OEQ, X, M.constant(-1), Side, Out);
    Out = M.choose(CmpFPredicate::OEQ, X, One, One, Out);
    B.replaceOp(Op, M.choose(CmpFPredicate::OEQ, Y, Zero, One, Out));

    return success();
}

struct InlineBind : PassWrapper<InlineBind, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InlineBind)

    bool IsGPU, HasLog;

    explicit InlineBind(const TargetInfo &Target)
        : IsGPU(Target.IsGPU), HasLog(Target.HasVectorMath)
    {
    }

    StringRef getArgument() const final { return "yopi-func"; }
    StringRef getDescription() const final { return "Compute functions"; }

    void getDependentDialects(DialectRegistry &R) const final
    {
        R.insert<arith::ArithDialect, math::MathDialect,
                 vector::VectorDialect>();
    }

    void runOnOperation() final;
};

void InlineBind::runOnOperation()
{
    // Those that every device has as instructions.
    auto IsMathFunction = [](StringRef Name) {
        static const llvm::StringSet<> Others = {
            "math.absf",  "math.ceil",     "math.floor",    "math.roundeven",
            "math.trunc", "math.copysign", "math.sqrt",     "math.fma",
            "math.isnan", "math.isinf",    "math.isfinite"};

        return !Others.contains(Name);
    };

    // The logarithm of the library is as fast, and right for subnormal numbers
    // too.
    auto IsOwnFile = [this](StringRef Name) {
        static const llvm::StringSet<> GPU = {
            "math.tanh", "math.asin",  "math.acos", "math.erf",
            "math.erfc", "math.expm1", "math.log1p"};

        return IsGPU ? GPU.contains(Name)
                     : Name == "math.tanh" || (!HasLog && Name == "math.log");
    };

    RewritePatternSet Set(&getContext());
    populateMathF32ExpansionPatterns(Set, IsMathFunction);
    populateMathPolynomialApproximationPatterns(Set, IsOwnFile);
    Set.add<LowerExp>(&getContext());

    if (IsGPU) {
        Set.add<LowerSinCos<math::SinOp, 0>, LowerSinCos<math::CosOp, 1>, LowerCbrt, LowerSinh, LowerAsinh,
                LowerAtan, LowerAtan2, LowerPow>(&getContext());
        math::populateExpansionPatterns(
            Set, {"tan", "cosh", "acosh", "atanh", "rsqrt"});
    }

    if (failed(applyPatternsGreedily(getOperation(), std::move(Set))))
        signalPassFailure();
}

} // namespace

std::unique_ptr<Pass> createLowerMathPass(const TargetInfo &Target)
{
    return std::make_unique<InlineBind>(Target);
}

} // namespace yopi
