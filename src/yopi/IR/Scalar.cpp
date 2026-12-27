//===- Scalar.cpp - Numbers in memory and in MLIR -------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/TypeUtilities.h"
#include "yopi/IR/YopiDialect.h"

using namespace mlir;

namespace yopi {

bool isSmallFloat(Type T)
{
    return isa<FloatType>(T) && T.getIntOrFloatBitWidth() <= 8;
}

/// Return the integer without a sign that has the bits of the small float \p T,
/// and other types as they are.
static Type getBitWidth(Type T)
{
    return isSmallFloat(T) ? IntegerType::get(T.getContext(), T.getIntOrFloatBitWidth(),
                                         IntegerType::Unsigned)
                      : T;
}

Type getSignlessType(Type T)
{
    T = getBitWidth(T);
    if (auto Integer = dyn_cast<IntegerType>(T))
        return IntegerType::get(T.getContext(), Integer.getWidth());

    return T;
}

unsigned getStorageWidth(Type T)
{
    return unsigned(llvm::PowerOf2Ceil(T.getIntOrFloatBitWidth()));
}

Type getStoredType(Type T)
{
    T = getBitWidth(T);
    if (isa<IndexType>(T))
        return IntegerType::get(T.getContext(), 64);
    if (auto Integer = dyn_cast<IntegerType>(T))
        return IntegerType::get(T.getContext(),
                                unsigned(llvm::PowerOf2Ceil(Integer.getWidth())));

    return T;
}

/// Return the element type of \p V.
static Type convertType(Value V)
{
    return getElementTypeOrSelf(V.getType());
}

/// Whether numbers of type \p T have a sign.
static bool isSigned(Type T)
{
    return !T.isUnsignedInteger();
}

/// The changes of numbers that the interface permits.
static arith::FastMathFlagsAttr joined(OpBuilder &B)
{
    return arith::FastMathFlagsAttr::get(B.getContext(),
                                         arith::FastMathFlags::contract);
}

// Conversions.

/// Convert the integer \p V to the type \p To.
static Value resize(OpBuilder &B, Value V, Type To, bool Sign)
{
    unsigned Old = V.getType().getIntOrFloatBitWidth();
    unsigned Bits = To.getIntOrFloatBitWidth();

    if (Bits < Old)
        return arith::TruncIOp::create(B, V.getLoc(), To, V);
    if (Bits > Old && Sign)
        return arith::ExtSIOp::create(B, V.getLoc(), To, V);
    if (Bits > Old)
        return arith::ExtUIOp::create(B, V.getLoc(), To, V);

    return V;
}

/// Convert the float \p V to the type \p To.
static Value refloat(OpBuilder &B, Value V, Type To)
{
    unsigned Old = V.getType().getIntOrFloatBitWidth();
    unsigned Bits = To.getIntOrFloatBitWidth();

    if (V.getType() == To)
        return V;
    if (Bits > Old)
        return arith::ExtFOp::create(B, V.getLoc(), To, V);
    if (Bits < Old)
        return arith::TruncFOp::create(B, V.getLoc(), To, V);

    // The two types with 16 bits have no direct conversion.
    return refloat(B, refloat(B, V, B.getF32Type()), To);
}

Value convertNumber(OpBuilder &B, Value V, Type From, Type To)
{
    Location Loc = V.getLoc();

    if (From == To)
        return V;

    // Small floats go through F32, for which devices have instructions.
    if (isSmallFloat(From)) {
        V = arith::BitcastOp::create(B, Loc, From, V);
        return convertNumber(B, refloat(B, V, B.getF32Type()), B.getF32Type(), To);
    }
    if (isSmallFloat(To)) {
        V = refloat(B, convertNumber(B, V, From, B.getF32Type()), To);
        return arith::BitcastOp::create(B, Loc, getSignlessType(To), V);
    }

    // Positions are integers with 64 bits and a sign.
    Type Position = IntegerType::get(B.getContext(), 64, IntegerType::Signed);

    if (isa<IndexType>(From)) {
        V = arith::IndexCastOp::create(B, Loc, B.getI64Type(), V);
        return convertNumber(B, V, Position, To);
    }

    if (isa<IndexType>(To))
        return arith::IndexCastOp::create(B, Loc, To,
                                          convertNumber(B, V, From, Position));

    bool IsFloat = isa<FloatType>(From), ToFloat = isa<FloatType>(To);

    if (IsFloat && ToFloat)
        return refloat(B, V, To);
    if (!IsFloat && !ToFloat)
        return resize(B, V, getSignlessType(To), isSigned(From));

    // Processors only convert to 32 bits and more. Smaller integers are the
    // lowest bits of these.
    if (IsFloat) {
        unsigned Bits = std::max(getSignlessType(To).getIntOrFloatBitWidth(), 32u);
        Type Wide = B.getIntegerType(Bits);

        if (isSigned(To) || Bits > getSignlessType(To).getIntOrFloatBitWidth())
            V = arith::FPToSIOp::create(B, Loc, Wide, V);
        else
            V = arith::FPToUIOp::create(B, Loc, Wide, V);

        return resize(B, V, getSignlessType(To), isSigned(To));
    }

    if (isSigned(From))
        return arith::SIToFPOp::create(B, Loc, To, V);

    return arith::UIToFPOp::create(B, Loc, To, V);
}

/// Return the type of the dialect whose plain type is in memory for \p T.
static Type getMemoryType(Type T)
{
    auto Integer = dyn_cast<IntegerType>(getStoredType(T));
    if (!Integer)
        return T;

    return IntegerType::get(T.getContext(), Integer.getWidth(),
                            isSigned(T) ? IntegerType::Signed
                                        : IntegerType::Unsigned);
}

Value convertToMemory(OpBuilder &B, Value V, Type T)
{
    T = getBitWidth(T);

    return convertNumber(B, V, T, getMemoryType(T));
}

Value convertFromMemory(OpBuilder &B, Value V, Type T)
{
    T = getBitWidth(T);

    return convertNumber(B, V, getMemoryType(T), T);
}

// Reductions.

arith::AtomicRMWKind getArithKind(ReductionKind Kind, Type T)
{
    using arith::AtomicRMWKind;

    bool Real = isa<FloatType>(T), Sign = isSigned(T);

    switch (Kind) {
    case ReductionKind::Add:
        return Real ? AtomicRMWKind::addf : AtomicRMWKind::addi;
    case ReductionKind::Mul:
        return Real ? AtomicRMWKind::mulf : AtomicRMWKind::muli;
    case ReductionKind::Min:
        return Real   ? AtomicRMWKind::minimumf
               : Sign ? AtomicRMWKind::mins
                      : AtomicRMWKind::minu;
    case ReductionKind::Max:
        return Real   ? AtomicRMWKind::maximumf
               : Sign ? AtomicRMWKind::maxs
                      : AtomicRMWKind::maxu;
    case ReductionKind::And:
        return AtomicRMWKind::andi;
    case ReductionKind::Or:
        return AtomicRMWKind::ori;
    case ReductionKind::Xor:
        return AtomicRMWKind::xori;
    }

    llvm_unreachable("unknown kind");
}

// Operations. Each helper takes the operations for floats and integers.

template <typename Float, typename Int>
static Value either(OpBuilder &B, Location Loc, ValueRange In)
{
    if (isa<FloatType>(In[0].getType()))
        return Float::create(B, Loc, In[0], In[1], joined(B));

    return Int::create(B, Loc, In[0], In[1]);
}

template <typename Signed, typename Unsigned>
static Value bySign(OpBuilder &B, Location Loc, ValueRange In, bool Sign)
{
    if (Sign)
        return Signed::create(B, Loc, In[0], In[1]);

    return Unsigned::create(B, Loc, In[0], In[1]);
}

Value AddOp::emit(OpBuilder &B, ValueRange In)
{
    return either<arith::AddFOp, arith::AddIOp>(B, getLoc(), In);
}

Value SubOp::emit(OpBuilder &B, ValueRange In)
{
    return either<arith::SubFOp, arith::SubIOp>(B, getLoc(), In);
}

Value MulOp::emit(OpBuilder &B, ValueRange In)
{
    return either<arith::MulFOp, arith::MulIOp>(B, getLoc(), In);
}

Value MinOp::emit(OpBuilder &B, ValueRange In)
{
    auto Kind = getArithKind(ReductionKind::Min, convertType(getA()));

    return arith::getReductionOp(Kind, B, getLoc(), In[0], In[1]);
}

Value MaxOp::emit(OpBuilder &B, ValueRange In)
{
    auto Kind = getArithKind(ReductionKind::Max, convertType(getA()));

    return arith::getReductionOp(Kind, B, getLoc(), In[0], In[1]);
}

Value AndOp::emit(OpBuilder &B, ValueRange In)
{
    return arith::AndIOp::create(B, getLoc(), In[0], In[1]);
}

Value OrOp::emit(OpBuilder &B, ValueRange In)
{
    return arith::OrIOp::create(B, getLoc(), In[0], In[1]);
}

Value XorOp::emit(OpBuilder &B, ValueRange In)
{
    return arith::XOrIOp::create(B, getLoc(), In[0], In[1]);
}

Value ShlOp::emit(OpBuilder &B, ValueRange In)
{
    return arith::ShLIOp::create(B, getLoc(), In[0], In[1]);
}

Value ShrOp::emit(OpBuilder &B, ValueRange In)
{
    return bySign<arith::ShRSIOp, arith::ShRUIOp>(B, getLoc(), In,
                                                  isSigned(convertType(getA())));
}

Value DivOp::emit(OpBuilder &B, ValueRange In)
{
    if (isa<FloatType>(In[0].getType()))
        return arith::DivFOp::create(B, getLoc(), In[0], In[1]);

    return bySign<arith::DivSIOp, arith::DivUIOp>(B, getLoc(), In,
                                                  isSigned(convertType(getA())));
}

Value RemOp::emit(OpBuilder &B, ValueRange In)
{
    // The rest is exact, also if it is computed with more digits.
    if (Type T = In[0].getType(); T.isBF16()) {
        Value X = refloat(B, In[0], B.getF32Type());
        Value Y = refloat(B, In[1], B.getF32Type());
        return refloat(B, arith::RemFOp::create(B, getLoc(), X, Y), T);
    }
    if (isa<FloatType>(In[0].getType()))
        return arith::RemFOp::create(B, getLoc(), In[0], In[1]);

    return bySign<arith::RemSIOp, arith::RemUIOp>(B, getLoc(), In,
                                                  isSigned(convertType(getA())));
}

/// Compare numbers of type \p T. The predicates are for floats, and for
/// integers with and without a sign.
static Value compare(OpBuilder &B, Location Loc, ValueRange In, Type T,
                     arith::CmpFPredicate Real, arith::CmpIPredicate Sign,
                     arith::CmpIPredicate NoSign)
{
    if (isa<FloatType>(T))
        return arith::CmpFOp::create(B, Loc, Real, In[0], In[1]);

    return arith::CmpIOp::create(B, Loc, isSigned(T) ? Sign : NoSign, In[0],
                                 In[1]);
}

Value EqOp::emit(OpBuilder &B, ValueRange In)
{
    return compare(B, getLoc(), In, convertType(getA()), arith::CmpFPredicate::OEQ,
                   arith::CmpIPredicate::eq, arith::CmpIPredicate::eq);
}

Value NeOp::emit(OpBuilder &B, ValueRange In)
{
    return compare(B, getLoc(), In, convertType(getA()), arith::CmpFPredicate::UNE,
                   arith::CmpIPredicate::ne, arith::CmpIPredicate::ne);
}

Value LtOp::emit(OpBuilder &B, ValueRange In)
{
    return compare(B, getLoc(), In, convertType(getA()), arith::CmpFPredicate::OLT,
                   arith::CmpIPredicate::slt, arith::CmpIPredicate::ult);
}

Value LeOp::emit(OpBuilder &B, ValueRange In)
{
    return compare(B, getLoc(), In, convertType(getA()), arith::CmpFPredicate::OLE,
                   arith::CmpIPredicate::sle, arith::CmpIPredicate::ule);
}

/// Return the integer \p X with the type of \p V.
static Value number(OpBuilder &B, Value V, int64_t X)
{
    TypedAttr Attr = isa<IndexType>(V.getType())
                         ? B.getIndexAttr(X)
                         : B.getIntegerAttr(V.getType(), X);

    return arith::ConstantOp::create(B, V.getLoc(), Attr);
}

Value NegOp::emit(OpBuilder &B, ValueRange In)
{
    if (isa<FloatType>(In[0].getType()))
        return arith::NegFOp::create(B, getLoc(), In[0]);

    return arith::SubIOp::create(B, getLoc(), number(B, In[0], 0), In[0]);
}

Value NotOp::emit(OpBuilder &B, ValueRange In)
{
    return arith::XOrIOp::create(B, getLoc(), In[0], number(B, In[0], -1));
}

Value AbsOp::emit(OpBuilder &B, ValueRange In)
{
    if (isa<FloatType>(In[0].getType()))
        return math::AbsFOp::create(B, getLoc(), In[0]);
    if (isSigned(convertType(getA())))
        return math::AbsIOp::create(B, getLoc(), In[0]);

    return In[0];
}

Value SelectOp::emit(OpBuilder &B, ValueRange In)
{
    return arith::SelectOp::create(B, getLoc(), In[0], In[1], In[2]);
}

Value FmaOp::emit(OpBuilder &B, ValueRange In)
{
    return math::FmaOp::create(B, getLoc(), In[0], In[1], In[2]);
}

Value PowOp::emit(OpBuilder &B, ValueRange In)
{
    return math::PowFOp::create(B, getLoc(), In[0], In[1]);
}

Value Atan2Op::emit(OpBuilder &B, ValueRange In)
{
    return math::Atan2Op::create(B, getLoc(), In[0], In[1]);
}

Value CopysignOp::emit(OpBuilder &B, ValueRange In)
{
    return math::CopySignOp::create(B, getLoc(), In[0], In[1]);
}

Value MulhiOp::emit(OpBuilder &B, ValueRange In)
{
    if (isSigned(convertType(getA())))
        return arith::MulSIExtendedOp::create(B, getLoc(), In[0], In[1])
            .getHigh();

    return arith::MulUIExtendedOp::create(B, getLoc(), In[0], In[1]).getHigh();
}

Value CastOp::emit(OpBuilder &B, ValueRange In)
{
    return convertNumber(B, In[0], convertType(getA()), convertType(getResult()));
}

Value BitsOp::emit(OpBuilder &B, ValueRange In)
{
    Type To = getSignlessType(convertType(getResult()));
    if (In[0].getType() == To)
        return In[0];

    return arith::BitcastOp::create(B, getLoc(), To, In[0]);
}

/// MLIR has no translation of math.isinf.
Value IsinfOp::emit(OpBuilder &B, ValueRange In)
{
    auto Ty = cast<FloatType>(In[0].getType());
    Value Most = arith::ConstantOp::create(
        B, getLoc(),
        B.getFloatAttr(Ty, APFloat::getInf(Ty.getFloatSemantics())));

    return arith::CmpFOp::create(B, getLoc(), arith::CmpFPredicate::OEQ,
                                 math::AbsFOp::create(B, getLoc(), In[0]), Most);
}

// These are the same in the dialect math.
#define YOPI_MATH(Op, Math)                                                      \
    Value Op::emit(OpBuilder &b, ValueRange in)                                \
    {                                                                          \
        return math::Math::create(b, getLoc(), in[0]);                         \
    }

YOPI_MATH(PopcntOp, CtPopOp)
YOPI_MATH(SqrtOp, SqrtOp)
YOPI_MATH(ExpOp, ExpOp)
YOPI_MATH(LogOp, LogOp)
YOPI_MATH(SinOp, SinOp)
YOPI_MATH(CosOp, CosOp)
YOPI_MATH(TanhOp, TanhOp)
YOPI_MATH(FloorOp, FloorOp)
YOPI_MATH(CeilOp, CeilOp)
YOPI_MATH(RoundOp, RoundEvenOp)
YOPI_MATH(TruncOp, TruncOp)
YOPI_MATH(RsqrtOp, RsqrtOp)
YOPI_MATH(CbrtOp, CbrtOp)
YOPI_MATH(Exp2Op, Exp2Op)
YOPI_MATH(Expm1Op, ExpM1Op)
YOPI_MATH(Log2Op, Log2Op)
YOPI_MATH(Log10Op, Log10Op)
YOPI_MATH(Log1pOp, Log1pOp)
YOPI_MATH(TanOp, TanOp)
YOPI_MATH(AsinOp, AsinOp)
YOPI_MATH(AcosOp, AcosOp)
YOPI_MATH(AtanOp, AtanOp)
YOPI_MATH(SinhOp, SinhOp)
YOPI_MATH(CoshOp, CoshOp)
YOPI_MATH(AsinhOp, AsinhOp)
YOPI_MATH(AcoshOp, AcoshOp)
YOPI_MATH(AtanhOp, AtanhOp)
YOPI_MATH(ErfOp, ErfOp)
YOPI_MATH(ErfcOp, ErfcOp)
YOPI_MATH(ClzOp, CountLeadingZerosOp)
YOPI_MATH(CtzOp, CountTrailingZerosOp)
YOPI_MATH(IsnanOp, IsNaNOp)
YOPI_MATH(IsfiniteOp, IsFiniteOp)

#undef YOPI_MATH

} // namespace yopi
