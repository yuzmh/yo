/* What the operations on elements mean in the dialects arith and math.
   SPDX-License-Identifier: MIT  */

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/TypeUtilities.h"

#include "ir.h"

using namespace mlir;

namespace yo {

bool issmall(Type t)
{
    return isa<FloatType>(t) && t.getIntOrFloatBitWidth() <= 8;
}

/* Return the integer without a sign that has the bits of the small float T, and
   other types as they are.  */
static Type bitsof(Type t)
{
    return issmall(t) ? IntegerType::get(t.getContext(), t.getIntOrFloatBitWidth(),
                                         IntegerType::Unsigned)
                      : t;
}

Type plain(Type t)
{
    t = bitsof(t);
    if (auto integer = dyn_cast<IntegerType>(t))
        return IntegerType::get(t.getContext(), integer.getWidth());

    return t;
}

unsigned roomof(Type t)
{
    return unsigned(llvm::PowerOf2Ceil(t.getIntOrFloatBitWidth()));
}

Type stored(Type t)
{
    t = bitsof(t);
    if (isa<IndexType>(t))
        return IntegerType::get(t.getContext(), 64);
    if (auto integer = dyn_cast<IntegerType>(t))
        return IntegerType::get(t.getContext(),
                                unsigned(llvm::PowerOf2Ceil(integer.getWidth())));

    return t;
}

/* Return the element type of V.  */
static Type typeof(Value v)
{
    return getElementTypeOrSelf(v.getType());
}

/* Whether numbers of type T have a sign.  */
static bool issigned(Type t)
{
    return !t.isUnsignedInteger();
}

/* The changes of numbers that the interface permits.  */
static arith::FastMathFlagsAttr joined(OpBuilder &b)
{
    return arith::FastMathFlagsAttr::get(b.getContext(),
                                         arith::FastMathFlags::contract);
}

/* Conversions.  */

/* Convert the integer V to the type TO.  */
static Value resize(OpBuilder &b, Value v, Type to, bool sign)
{
    unsigned old = v.getType().getIntOrFloatBitWidth();
    unsigned bits = to.getIntOrFloatBitWidth();

    if (bits < old)
        return arith::TruncIOp::create(b, v.getLoc(), to, v);
    if (bits > old && sign)
        return arith::ExtSIOp::create(b, v.getLoc(), to, v);
    if (bits > old)
        return arith::ExtUIOp::create(b, v.getLoc(), to, v);

    return v;
}

/* Convert the float V to the type TO.  */
static Value refloat(OpBuilder &b, Value v, Type to)
{
    unsigned old = v.getType().getIntOrFloatBitWidth();
    unsigned bits = to.getIntOrFloatBitWidth();

    if (v.getType() == to)
        return v;
    if (bits > old)
        return arith::ExtFOp::create(b, v.getLoc(), to, v);
    if (bits < old)
        return arith::TruncFOp::create(b, v.getLoc(), to, v);

    /* The two types with 16 bits have no direct conversion.  */
    return refloat(b, refloat(b, v, b.getF32Type()), to);
}

Value change(OpBuilder &b, Value v, Type from, Type to)
{
    Location loc = v.getLoc();

    if (from == to)
        return v;

    /* Small floats go through F32, for which devices have instructions.  */
    if (issmall(from)) {
        v = arith::BitcastOp::create(b, loc, from, v);
        return change(b, refloat(b, v, b.getF32Type()), b.getF32Type(), to);
    }
    if (issmall(to)) {
        v = refloat(b, change(b, v, from, b.getF32Type()), to);
        return arith::BitcastOp::create(b, loc, plain(to), v);
    }

    /* Positions are integers with 64 bits and a sign.  */
    Type position = IntegerType::get(b.getContext(), 64, IntegerType::Signed);

    if (isa<IndexType>(from)) {
        v = arith::IndexCastOp::create(b, loc, b.getI64Type(), v);
        return change(b, v, position, to);
    }

    if (isa<IndexType>(to))
        return arith::IndexCastOp::create(b, loc, to,
                                          change(b, v, from, position));

    bool isfloat = isa<FloatType>(from), tofloat = isa<FloatType>(to);

    if (isfloat && tofloat)
        return refloat(b, v, to);
    if (!isfloat && !tofloat)
        return resize(b, v, plain(to), issigned(from));

    /* Processors only convert to 32 bits and more.  Smaller integers are the
       lowest bits of these.  */
    if (isfloat) {
        unsigned bits = std::max(plain(to).getIntOrFloatBitWidth(), 32u);
        Type wide = b.getIntegerType(bits);

        if (issigned(to) || bits > plain(to).getIntOrFloatBitWidth())
            v = arith::FPToSIOp::create(b, loc, wide, v);
        else
            v = arith::FPToUIOp::create(b, loc, wide, v);

        return resize(b, v, plain(to), issigned(to));
    }

    if (issigned(from))
        return arith::SIToFPOp::create(b, loc, to, v);

    return arith::UIToFPOp::create(b, loc, to, v);
}

/* Return the type of the dialect whose plain type is in memory for T.  */
static Type memorytype(Type t)
{
    auto integer = dyn_cast<IntegerType>(stored(t));
    if (!integer)
        return t;

    return IntegerType::get(t.getContext(), integer.getWidth(),
                            issigned(t) ? IntegerType::Signed
                                        : IntegerType::Unsigned);
}

Value tomemory(OpBuilder &b, Value v, Type t)
{
    t = bitsof(t);

    return change(b, v, t, memorytype(t));
}

Value frommemory(OpBuilder &b, Value v, Type t)
{
    t = bitsof(t);

    return change(b, v, memorytype(t), t);
}

/* Reductions.  */

arith::AtomicRMWKind kindof(Kind kind, Type t)
{
    using arith::AtomicRMWKind;

    bool real = isa<FloatType>(t), sign = issigned(t);

    switch (kind) {
    case Kind::Add:
        return real ? AtomicRMWKind::addf : AtomicRMWKind::addi;
    case Kind::Mul:
        return real ? AtomicRMWKind::mulf : AtomicRMWKind::muli;
    case Kind::Min:
        return real   ? AtomicRMWKind::minimumf
               : sign ? AtomicRMWKind::mins
                      : AtomicRMWKind::minu;
    case Kind::Max:
        return real   ? AtomicRMWKind::maximumf
               : sign ? AtomicRMWKind::maxs
                      : AtomicRMWKind::maxu;
    case Kind::And:
        return AtomicRMWKind::andi;
    case Kind::Or:
        return AtomicRMWKind::ori;
    case Kind::Xor:
        return AtomicRMWKind::xori;
    }

    llvm_unreachable("unknown kind");
}

/* Operations.  Each helper takes the operations for floats and integers.  */

template <typename Float, typename Int>
static Value either(OpBuilder &b, Location loc, ValueRange in)
{
    if (isa<FloatType>(in[0].getType()))
        return Float::create(b, loc, in[0], in[1], joined(b));

    return Int::create(b, loc, in[0], in[1]);
}

template <typename Signed, typename Unsigned>
static Value bysign(OpBuilder &b, Location loc, ValueRange in, bool sign)
{
    if (sign)
        return Signed::create(b, loc, in[0], in[1]);

    return Unsigned::create(b, loc, in[0], in[1]);
}

Value AddOp::emit(OpBuilder &b, ValueRange in)
{
    return either<arith::AddFOp, arith::AddIOp>(b, getLoc(), in);
}

Value SubOp::emit(OpBuilder &b, ValueRange in)
{
    return either<arith::SubFOp, arith::SubIOp>(b, getLoc(), in);
}

Value MulOp::emit(OpBuilder &b, ValueRange in)
{
    return either<arith::MulFOp, arith::MulIOp>(b, getLoc(), in);
}

Value MinOp::emit(OpBuilder &b, ValueRange in)
{
    auto kind = kindof(Kind::Min, typeof(getA()));

    return arith::getReductionOp(kind, b, getLoc(), in[0], in[1]);
}

Value MaxOp::emit(OpBuilder &b, ValueRange in)
{
    auto kind = kindof(Kind::Max, typeof(getA()));

    return arith::getReductionOp(kind, b, getLoc(), in[0], in[1]);
}

Value AndOp::emit(OpBuilder &b, ValueRange in)
{
    return arith::AndIOp::create(b, getLoc(), in[0], in[1]);
}

Value OrOp::emit(OpBuilder &b, ValueRange in)
{
    return arith::OrIOp::create(b, getLoc(), in[0], in[1]);
}

Value XorOp::emit(OpBuilder &b, ValueRange in)
{
    return arith::XOrIOp::create(b, getLoc(), in[0], in[1]);
}

Value ShlOp::emit(OpBuilder &b, ValueRange in)
{
    return arith::ShLIOp::create(b, getLoc(), in[0], in[1]);
}

Value ShrOp::emit(OpBuilder &b, ValueRange in)
{
    return bysign<arith::ShRSIOp, arith::ShRUIOp>(b, getLoc(), in,
                                                  issigned(typeof(getA())));
}

Value DivOp::emit(OpBuilder &b, ValueRange in)
{
    if (isa<FloatType>(in[0].getType()))
        return arith::DivFOp::create(b, getLoc(), in[0], in[1]);

    return bysign<arith::DivSIOp, arith::DivUIOp>(b, getLoc(), in,
                                                  issigned(typeof(getA())));
}

Value RemOp::emit(OpBuilder &b, ValueRange in)
{
    /* The rest is exact, also if it is computed with more digits.  */
    if (Type t = in[0].getType(); t.isBF16()) {
        Value x = refloat(b, in[0], b.getF32Type());
        Value y = refloat(b, in[1], b.getF32Type());
        return refloat(b, arith::RemFOp::create(b, getLoc(), x, y), t);
    }
    if (isa<FloatType>(in[0].getType()))
        return arith::RemFOp::create(b, getLoc(), in[0], in[1]);

    return bysign<arith::RemSIOp, arith::RemUIOp>(b, getLoc(), in,
                                                  issigned(typeof(getA())));
}

/* Compare numbers of type T.  The predicates are for floats, and for integers
   with and without a sign.  */
static Value compare(OpBuilder &b, Location loc, ValueRange in, Type t,
                     arith::CmpFPredicate real, arith::CmpIPredicate sign,
                     arith::CmpIPredicate nosign)
{
    if (isa<FloatType>(t))
        return arith::CmpFOp::create(b, loc, real, in[0], in[1]);

    return arith::CmpIOp::create(b, loc, issigned(t) ? sign : nosign, in[0],
                                 in[1]);
}

Value EqOp::emit(OpBuilder &b, ValueRange in)
{
    return compare(b, getLoc(), in, typeof(getA()), arith::CmpFPredicate::OEQ,
                   arith::CmpIPredicate::eq, arith::CmpIPredicate::eq);
}

Value NeOp::emit(OpBuilder &b, ValueRange in)
{
    return compare(b, getLoc(), in, typeof(getA()), arith::CmpFPredicate::UNE,
                   arith::CmpIPredicate::ne, arith::CmpIPredicate::ne);
}

Value LtOp::emit(OpBuilder &b, ValueRange in)
{
    return compare(b, getLoc(), in, typeof(getA()), arith::CmpFPredicate::OLT,
                   arith::CmpIPredicate::slt, arith::CmpIPredicate::ult);
}

Value LeOp::emit(OpBuilder &b, ValueRange in)
{
    return compare(b, getLoc(), in, typeof(getA()), arith::CmpFPredicate::OLE,
                   arith::CmpIPredicate::sle, arith::CmpIPredicate::ule);
}

/* Return the integer X with the type of V.  */
static Value number(OpBuilder &b, Value v, int64_t x)
{
    TypedAttr attr = isa<IndexType>(v.getType())
                         ? b.getIndexAttr(x)
                         : b.getIntegerAttr(v.getType(), x);

    return arith::ConstantOp::create(b, v.getLoc(), attr);
}

Value NegOp::emit(OpBuilder &b, ValueRange in)
{
    if (isa<FloatType>(in[0].getType()))
        return arith::NegFOp::create(b, getLoc(), in[0]);

    return arith::SubIOp::create(b, getLoc(), number(b, in[0], 0), in[0]);
}

Value NotOp::emit(OpBuilder &b, ValueRange in)
{
    return arith::XOrIOp::create(b, getLoc(), in[0], number(b, in[0], -1));
}

Value AbsOp::emit(OpBuilder &b, ValueRange in)
{
    if (isa<FloatType>(in[0].getType()))
        return math::AbsFOp::create(b, getLoc(), in[0]);
    if (issigned(typeof(getA())))
        return math::AbsIOp::create(b, getLoc(), in[0]);

    return in[0];
}

Value SelectOp::emit(OpBuilder &b, ValueRange in)
{
    return arith::SelectOp::create(b, getLoc(), in[0], in[1], in[2]);
}

Value FmaOp::emit(OpBuilder &b, ValueRange in)
{
    return math::FmaOp::create(b, getLoc(), in[0], in[1], in[2]);
}

Value PowOp::emit(OpBuilder &b, ValueRange in)
{
    return math::PowFOp::create(b, getLoc(), in[0], in[1]);
}

Value Atan2Op::emit(OpBuilder &b, ValueRange in)
{
    return math::Atan2Op::create(b, getLoc(), in[0], in[1]);
}

Value CopysignOp::emit(OpBuilder &b, ValueRange in)
{
    return math::CopySignOp::create(b, getLoc(), in[0], in[1]);
}

Value MulhiOp::emit(OpBuilder &b, ValueRange in)
{
    if (issigned(typeof(getA())))
        return arith::MulSIExtendedOp::create(b, getLoc(), in[0], in[1])
            .getHigh();

    return arith::MulUIExtendedOp::create(b, getLoc(), in[0], in[1]).getHigh();
}

Value CastOp::emit(OpBuilder &b, ValueRange in)
{
    return change(b, in[0], typeof(getA()), typeof(getResult()));
}

Value BitsOp::emit(OpBuilder &b, ValueRange in)
{
    Type to = plain(typeof(getResult()));
    if (in[0].getType() == to)
        return in[0];

    return arith::BitcastOp::create(b, getLoc(), to, in[0]);
}

/* MLIR has no translation of math.isinf.  */
Value IsinfOp::emit(OpBuilder &b, ValueRange in)
{
    auto type = cast<FloatType>(in[0].getType());
    Value most = arith::ConstantOp::create(
        b, getLoc(),
        b.getFloatAttr(type, APFloat::getInf(type.getFloatSemantics())));

    return arith::CmpFOp::create(b, getLoc(), arith::CmpFPredicate::OEQ,
                                 math::AbsFOp::create(b, getLoc(), in[0]), most);
}

/* These are the same in the dialect math.  */
#define YO_MATH(Op, Math)                                                      \
    Value Op::emit(OpBuilder &b, ValueRange in)                                \
    {                                                                          \
        return math::Math::create(b, getLoc(), in[0]);                         \
    }

YO_MATH(PopcntOp, CtPopOp)
YO_MATH(SqrtOp, SqrtOp)
YO_MATH(ExpOp, ExpOp)
YO_MATH(LogOp, LogOp)
YO_MATH(SinOp, SinOp)
YO_MATH(CosOp, CosOp)
YO_MATH(TanhOp, TanhOp)
YO_MATH(FloorOp, FloorOp)
YO_MATH(CeilOp, CeilOp)
YO_MATH(RoundOp, RoundEvenOp)
YO_MATH(TruncOp, TruncOp)
YO_MATH(RsqrtOp, RsqrtOp)
YO_MATH(CbrtOp, CbrtOp)
YO_MATH(Exp2Op, Exp2Op)
YO_MATH(Expm1Op, ExpM1Op)
YO_MATH(Log2Op, Log2Op)
YO_MATH(Log10Op, Log10Op)
YO_MATH(Log1pOp, Log1pOp)
YO_MATH(TanOp, TanOp)
YO_MATH(AsinOp, AsinOp)
YO_MATH(AcosOp, AcosOp)
YO_MATH(AtanOp, AtanOp)
YO_MATH(SinhOp, SinhOp)
YO_MATH(CoshOp, CoshOp)
YO_MATH(AsinhOp, AsinhOp)
YO_MATH(AcoshOp, AcoshOp)
YO_MATH(AtanhOp, AtanhOp)
YO_MATH(ErfOp, ErfOp)
YO_MATH(ErfcOp, ErfcOp)
YO_MATH(ClzOp, CountLeadingZerosOp)
YO_MATH(CtzOp, CountTrailingZerosOp)
YO_MATH(IsnanOp, IsNaNOp)
YO_MATH(IsfiniteOp, IsFiniteOp)

#undef YO_MATH

} // namespace yo
