//===- LowerMath.cpp - Functions like exp in place ------------------------===//
//
// Part of the Yo project, under the MIT License.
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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "yo/Pipeline.h"
#include "llvm/ADT/StringSet.h"
#include <cmath>

using namespace mlir;

namespace yo {

namespace {

/// A number of a formula: a value, or a literal that takes the type of what it
/// is combined with. The values are floats or integers, or vectors of them.
class Num {
public:
  Num(ImplicitLocOpBuilder &B, Value V) : B(&B), V(V) {}
  Num(double X) : Real(X) {}
  Num(int64_t X) : Real(double(X)), Integer(X) {}
  Num(int X) : Num(int64_t(X)) {}

  operator Value() const { return V; }

  bool isWide() const {
    return getElementTypeOrSelf(V).getIntOrFloatBitWidth() == 64;
  }

  /// Return this number as a value of the type of \p Like.
  Num as(Num Like) const {
    if (V)
      return *this;
    Type Element = getElementTypeOrSelf(Like.V);
    TypedAttr One = isa<FloatType>(Element)
                        ? TypedAttr(Like.B->getFloatAttr(Element, Real))
                        : Like.B->getIntegerAttr(Element, Integer);
    if (auto Shaped = dyn_cast<ShapedType>(Like.V.getType()))
      One = DenseElementsAttr::get(Shaped, Attribute(One));
    return {*Like.B, arith::ConstantOp::create(*Like.B, One)};
  }

  /// Return the result of OpT, which has this type.
  template <typename OpT> Num apply() const { return {*B, OpT::create(*B, V)}; }

  /// Return the result of the conversion OpT to elements of type \p Element.
  template <typename OpT> Num convert(Type Element) const {
    auto Shaped = dyn_cast<ShapedType>(V.getType());
    return {*B,
            OpT::create(*B, Shaped ? Type(Shaped.clone(Element)) : Element, V)};
  }

  /// Return the integer with the same bits, and the float.
  Num bits() const {
    return convert<arith::BitcastOp>(B->getIntegerType(isWide() ? 64 : 32));
  }
  Num real() const {
    return convert<arith::BitcastOp>(isWide() ? Type(B->getF64Type())
                                              : B->getF32Type());
  }

  /// Return the results of the operations for floats and for integers.
  template <typename Float, typename Int> static Num join(Num X, Num Y) {
    X = X.as(Y);
    Y = Y.as(X);
    if (isa<FloatType>(getElementTypeOrSelf(X.V)))
      return {*X.B,
              Float::create(*X.B, X.V, Y.V, arith::FastMathFlags::contract)};
    return {*X.B, Int::create(*X.B, X.V, Y.V)};
  }
  template <typename OpT> static Num join(Num X, Num Y) {
    X = X.as(Y);
    return {*X.B, OpT::create(*X.B, X.V, Y.as(X).V)};
  }
  static Value compare(arith::CmpFPredicate How, Num X, Num Y) {
    return arith::CmpFOp::create(*X.B, How, X.V, Y.as(X).V);
  }

  static Num fused(Num X, Num Y, Num Z) {
    return {*X.B, math::FmaOp::create(*X.B, X.V, Y.V, Z.V)};
  }

  /// Return whether this integer is not 0.
  Value isSet() const {
    return arith::CmpIOp::create(*B, arith::CmpIPredicate::ne, V,
                                 Num(0).as(*this));
  }

  friend Num operator+(Num X, Num Y) {
    return join<arith::AddFOp, arith::AddIOp>(X, Y);
  }
  friend Num operator-(Num X, Num Y) {
    return join<arith::SubFOp, arith::SubIOp>(X, Y);
  }
  friend Num operator*(Num X, Num Y) {
    return join<arith::MulFOp, arith::MulIOp>(X, Y);
  }
  friend Num operator/(Num X, Num Y) { return join<arith::DivFOp>(X, Y); }
  friend Num operator&(Num X, Num Y) { return join<arith::AndIOp>(X, Y); }
  friend Num operator^(Num X, Num Y) { return join<arith::XOrIOp>(X, Y); }
  friend Num operator<<(Num X, Num Y) { return join<arith::ShLIOp>(X, Y); }
  friend Num operator>>(Num X, Num Y) { return join<arith::ShRSIOp>(X, Y); }

  friend Value operator<(Num X, Num Y) {
    return compare(arith::CmpFPredicate::OLT, X, Y);
  }
  friend Value operator>(Num X, Num Y) {
    return compare(arith::CmpFPredicate::OGT, X, Y);
  }
  friend Value operator==(Num X, Num Y) {
    return compare(arith::CmpFPredicate::OEQ, X, Y);
  }
  friend Value operator!=(Num X, Num Y) {
    return compare(arith::CmpFPredicate::UNE, X, Y);
  }

  friend Num select(Value If, Num X, Num Y) {
    X = X.as(Y);
    return {*X.B, arith::SelectOp::create(*X.B, If, X.V, Y.as(X).V)};
  }

private:
  ImplicitLocOpBuilder *B = nullptr;
  Value V;
  double Real = 0;
  int64_t Integer = 0;
};

Num abs(Num X) { return X.apply<math::AbsFOp>(); }

/// The size of \p X with the sign of \p Y.
Num sign(Num X, Num Y) { return Num::join<math::CopySignOp>(X.as(Y), Y); }

/// \p X * \p Y + \p Z, always as one operation.
Num fma(Num X, Num Y, Num Z) { return Num::fused(X, Y.as(X), Z); }

/// Return whether the integer \p N is odd.
Value isOdd(Num N) { return (N & 1).isSet(); }

/// The polynomial of \p X with the coefficients \p List, the highest first.
Num polynomial(Num X, ArrayRef<double> List) {
  Num Sum = List[0];
  for (double C : List.drop_front())
    Sum = Sum * X + C;
  return Sum;
}

/// Return the integer that is nearest to \p X as a float, and \p N as its
/// number. In this sum, the last digit counts ones. It is certain for NaN too,
/// unlike a cast.
Num roundToNearest(Num X, Num &N) {
  Num Big = X.isWide() ? 0x1.8p52 : 0x1.8p23;
  Num Sum = X + Big;
  N = Sum.bits() - (X.isWide() ? 0x4338000000000000 : int64_t(0x4b400000));
  return Sum - Big;
}

/// Return 2 to the power \p N, for normal results.
Num power(Num N) {
  return (N.isWide() ? (N + 1023) << 52 : (N + 127) << 23).real();
}

/// exp (x) = 2^n exp (r), with a remainder R of at most log (2) / 2.
Num computeExp(Num X) {
  // Beyond these, the result is 0 or infinite. NaN stays.
  X = select(X < -105, -105, X);
  X = select(X > 90, 90, X);

  // log (2) in two parts, so that the first product is exact.
  Num N = 0, Count = roundToNearest(X * 0x1.715476p0, N);
  Num R = Count * -0.693359375 + X;
  R = Count * 2.12194440e-4 + R;
  Num P = polynomial(R, {0x1.0e4020p-7, 0x1.573e2ep-5, 0x1.555e66p-3,
                         0x1.fffdb6p-2, 0x1.ffffecp-1}) *
          R;

  // Two factors, so that small results lose their digits only once.
  Num Half = N >> 1, Rest = N - Half, Scale = power(Half);
  return (Scale * P + Scale) * power(Rest);
}

/// sin and cos of x = n pi / 2 + r, with a remainder R of at most pi / 4.
template <int Shift> Num computeSinCos(Num X) {
  Num N = 0, Count = roundToNearest(X * 0x1.45f306p-1, N), R = X;
  for (double Part : {-0x1.921fb6p0, 0x1.777a5cp-25, 0x1.ee59dap-50})
    R = fma(Count, Part, R);

  Num Square = R * R;
  Num Sine =
      polynomial(Square, {2.7183114939898219064e-6, -1.98393348360966317347e-4,
                          8.3333293858894631756e-3, -0.166666666416265235595});
  Sine = Sine * Square * R + R;
  Num Cosine = polynomial(
      Square, {2.44331571e-5, -1.38873162e-3, 4.16666456e-2, -0.5, 1});

  // A quarter of a turn exchanges them, and a half turns the sign.
  N = N + Shift;
  Num Out = select(isOdd(N), Cosine, Sine);
  return (Out.bits() ^ ((N & 2) << 30)).real();
}

/// The root of the third degree: a first guess from the bits, which divides the
/// exponent by three, and two steps of Halley.
Num computeCbrt(Num X) {
  // Small numbers become larger, so that a quarter of them is normal.
  constexpr double Low = 0x1p-100;
  Num Size = abs(X), A = select(Size < Low, Size * 0x1p24, Size);
  Num Y = (Num::join<arith::DivUIOp>(A.bits(), 3) + 0x2a5137a0).real();
  for (int I = 0; I < 2; ++I) {
    Num Cube = Y * Y * Y;
    // The quarters keep the sum finite.
    Y = Y - Y * ((Cube - A) * 0.25 / (Cube * 0.5 + A * 0.25));
  }
  Y = select(Size < Low, Y * 0x1p-8, Y);

  // 0, infinity and NaN stay.
  Y = select(X + X == X, X, sign(Y, X));
  return select(X != X, X, Y);
}

/// sinh from expm1, so that small numbers keep their digits.
Num computeSinh(Num X) {
  Num A = abs(X), E = A.apply<math::ExpM1Op>();
  Num Low = (E + E / (E + 1)) * 0.5;

  // The result may be finite where exp (a) is not.
  Num Root = (A * 0.5).apply<math::ExpOp>();
  Num Y = select(A > 40, Root * 0.5 * Root, Low);

  // These have no other digits.
  return sign(select(A < 0x1p-13, A, Y), X);
}

/// asinh from log1p, for the same reason.
Num computeAsinh(Num X) {
  Num A = abs(X), Square = A * A;
  Num Root = (Square + 1).apply<math::SqrtOp>();
  Num Low = (A + Square / (Root + 1)).apply<math::Log1pOp>();
  Num High = A.apply<math::LogOp>() + 0x1.62e43p-1;
  return sign(select(A > 1e9, High, Low), X);
}

/// The angle in the first eighth of the circle, and then in the right one.
Num computeAtan2(Num Y, Num X) {
  Num Up = abs(Y), Side = abs(X);
  Num Most = Num::join<arith::MaximumFOp>(Up, Side);
  Num Least = Num::join<arith::MinimumFOp>(Up, Side);

  // Also for two zeros and for two infinite sides.
  Num Equal = select(Up == 0, Num(0).as(X), 1);
  Num Part = select(Up == Side, Equal, Least / Most);

  // atan (t) = pi / 4 + atan ((t - 1) / (t + 1)), for the larger t.
  Value IsFar = Part > 0x1.a8279ap-2;
  Num T = select(IsFar, (Part - 1) / (Part + 1), Part);
  Num Start = select(IsFar, Num(0x1.921fb6p-1).as(X), 0);
  Num Square = T * T;
  Num Sum = polynomial(Square, {8.05374449538e-2, -1.38776856032e-1,
                                1.99777106478e-1, -3.33329491539e-1});
  Num Turn = Start + (Sum * Square * T + T);

  Turn = select(Up > Side, 0x1.921fb6p0 - Turn, Turn);
  Turn = select(sign(1, X) < 0, 0x1.921fb6p1 - Turn, Turn);
  return sign(Turn, Y);
}

Num computeAtan(Num X) { return computeAtan2(X, Num(1).as(X)); }

/// a^y = 2^(y log2 (a)). The product needs more digits than F32 has, so all of
/// this is computed with F64.
Num computePow(Num X, Num Y) {
  Type Wide = Float64Type::get(Value(X).getContext());
  Num A = abs(X);

  // a = 2^e f, with f from sqrt (1/2) to sqrt (2).
  Num I = A.convert<arith::ExtFOp>(Wide).bits();
  Num E = (I - int64_t(0x3fe6a09e667f3bcd)) >> 52;
  Num F = (I - (E << 52)).real();

  // log (f) = 2 atanh (s), as a series.
  Num S = (F - 1) / (F + 1);
  Num Series = polynomial(
      S * S, {2.0 / 13, 2.0 / 11, 2.0 / 9, 2.0 / 7, 2.0 / 5, 2.0 / 3, 2.0});
  Num Log = Series * S * 0x1.71547652b82fep0 + E.convert<arith::SIToFPOp>(Wide);
  Log = select(A == 0, -HUGE_VAL, Log);
  Log = select(A == HUGE_VAL, HUGE_VAL, Log);

  // 2^t = 2^n 2^r. Beyond these limits, the result is 0 or infinite.
  Num T = Log * Y.convert<arith::ExtFOp>(Wide);
  T = select(T < -200, -200, T);
  T = select(T > 200, 200, T);
  Num N = 0, R = (T - roundToNearest(T, N)) * 0x1.62e42fefa39efp-1;
  Num P = polynomial(R, {1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120,
                         1.0 / 24, 1.0 / 6, 0.5, 1, 1});
  Num Out = (P * power(N))
                .convert<arith::TruncFOp>(Float32Type::get(Wide.getContext()));

  // Negative numbers only have powers with whole exponents.
  Num Half = Y * 0.5, Whole = Y.apply<math::TruncOp>();
  Num Odd = select(Half.apply<math::FloorOp>() != Half, sign(1, X), 1);
  Num Minus = select(Whole == Y, sign(Out, Odd), Out);
  Num Bad = select(Whole != Y, NAN, Minus);
  Bad = select(A == 0, Minus, Bad);
  Bad = select(A == HUGE_VAL, Minus, Bad);
  Out = select(sign(1, X) < 0, Bad, Out);

  // The standard of C wants 1 in these cases, even with NaN.
  Out = select(X != X, NAN, Out);
  Out = select(X == -1, select(abs(Y) == HUGE_VAL, 1, Out), Out);
  Out = select(X == 1, 1, Out);
  return select(Y == 0, 1, Out);
}

/// Replace \p Op on F32 by the formula Compute.
template <typename OpT, auto Compute>
LogicalResult lower(OpT Op, PatternRewriter &Rewriter) {
  if (!getElementTypeOrSelf(Op.getType()).isF32())
    return failure();
  ImplicitLocOpBuilder B(Op.getLoc(), Rewriter);
  Value Out;
  if constexpr (std::is_invocable_v<decltype(Compute), Num>)
    Out = Compute({B, Op->getOperand(0)});
  else
    Out = Compute({B, Op->getOperand(0)}, {B, Op->getOperand(1)});
  Rewriter.replaceOp(Op, Out);
  return success();
}

} // namespace

LogicalResult lowerMath(func::FuncOp Func, const TargetInfo &Target) {
  // Those that every device has as instructions.
  auto IsMathFunction = [](StringRef Name) {
    static const llvm::StringSet<> Others = {
        "math.absf",  "math.ceil",     "math.floor",   "math.roundeven",
        "math.trunc", "math.copysign", "math.sqrt",    "math.fma",
        "math.isnan", "math.isinf",    "math.isfinite"};

    return !Others.contains(Name);
  };

  // The logarithm of the library is as fast, and right for subnormal numbers
  // too.
  auto IsOwnFile = [&](StringRef Name) {
    static const llvm::StringSet<> GPU = {
        "math.tanh", "math.asin",  "math.acos", "math.erf",
        "math.erfc", "math.expm1", "math.log1p"};

    return Target.IsGPU ? GPU.contains(Name)
                        : Name == "math.tanh" ||
                              (!Target.HasVectorMath && Name == "math.log");
  };

  RewritePatternSet Set(Func.getContext());
  populateMathF32ExpansionPatterns(Set, IsMathFunction);
  populateMathPolynomialApproximationPatterns(Set, IsOwnFile);
  Set.add(lower<math::ExpOp, computeExp>);

  if (Target.IsGPU) {
    Set.add(lower<math::SinOp, computeSinCos<0>>)
        .add(lower<math::CosOp, computeSinCos<1>>)
        .add(lower<math::CbrtOp, computeCbrt>)
        .add(lower<math::SinhOp, computeSinh>)
        .add(lower<math::AsinhOp, computeAsinh>)
        .add(lower<math::AtanOp, computeAtan>)
        .add(lower<math::Atan2Op, computeAtan2>)
        .add(lower<math::PowFOp, computePow>);
    math::populateExpansionPatterns(Set,
                                    {"tan", "cosh", "acosh", "atanh", "rsqrt"});
  }

  return applyPatternsGreedily(Func, std::move(Set));
}

} // namespace yo
