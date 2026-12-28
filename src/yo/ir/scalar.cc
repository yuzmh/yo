/* scalar.cc - Numbers in memory and in MLIR.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "ir/ir.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;

namespace yo
{

bool
is_small_float (Type t)
{
    return isa<FloatType> (t) && t.getIntOrFloatBitWidth () <= 8;
}

/* Return the integer without a sign that has the bits of the small float
   T, and other types as they are.  */
static Type
get_plain_type (Type t)
{
    return is_small_float (t)
               ? IntegerType::get (t.getContext (), t.getIntOrFloatBitWidth (),
                                   IntegerType::Unsigned)
               : t;
}

Type
get_signless_type (Type t)
{
    t = get_plain_type (t);

    if (auto integer = dyn_cast<IntegerType> (t))
        return IntegerType::get (t.getContext (), integer.getWidth ());

    return t;
}

unsigned
get_storage_width (Type t)
{
    return unsigned (llvm::PowerOf2Ceil (t.getIntOrFloatBitWidth ()));
}

Type
get_stored_type (Type t)
{
    t = get_plain_type (t);

    if (isa<IndexType> (t))
        return IntegerType::get (t.getContext (), 64);

    if (auto integer = dyn_cast<IntegerType> (t))
        return IntegerType::get (t.getContext (), unsigned (llvm::PowerOf2Ceil (
                                                      integer.getWidth ())));

    return t;
}

/* Return the element type of V.  */
static Type
getNumberType (Value v)
{
    return getElementTypeOrSelf (v.getType ());
}

/* Whether numbers of type T have a sign.  */
static bool
is_signed (Type t)
{
    return !t.isUnsignedInteger ();
}

/* The changes of numbers that the interface permits.  */
static arith::FastMathFlagsAttr
get_fast_math (OpBuilder &b)
{
    return arith::FastMathFlagsAttr::get (b.getContext (),
                                          arith::FastMathFlags::contract);
}

/* Conversions.  */

/* Convert the integer V to the type TO.  */
static Value
resize (OpBuilder &b, Value v, Type to, bool sign)
{
    unsigned old = v.getType ().getIntOrFloatBitWidth ();
    unsigned bits = to.getIntOrFloatBitWidth ();

    if (bits < old)
        return arith::TruncIOp::create (b, v.getLoc (), to, v);

    if (bits > old && sign)
        return arith::ExtSIOp::create (b, v.getLoc (), to, v);

    if (bits > old)
        return arith::ExtUIOp::create (b, v.getLoc (), to, v);

    return v;
}

/* Convert the float V to the type TO.  */
static Value
refloat (OpBuilder &b, Value v, Type to)
{
    unsigned old = v.getType ().getIntOrFloatBitWidth ();
    unsigned bits = to.getIntOrFloatBitWidth ();

    if (v.getType () == to)
        return v;

    if (bits > old)
        return arith::ExtFOp::create (b, v.getLoc (), to, v);

    if (bits < old)
        return arith::TruncFOp::create (b, v.getLoc (), to, v);

    /* The two types with 16 bits have no direct conversion.  */
    return refloat (b, refloat (b, v, b.getF32Type ()), to);
}

Value
convert_number (OpBuilder &b, Value v, Type from, Type to)
{
    Location loc = v.getLoc ();

    if (from == to)
        return v;

    /* Small floats go through F32, for which devices have instructions.  */
    if (is_small_float (from))
    {
        v = arith::BitcastOp::create (b, loc, from, v);

        return convert_number (b, refloat (b, v, b.getF32Type ()),
                               b.getF32Type (), to);
    }

    if (is_small_float (to))
    {
        v = refloat (b, convert_number (b, v, from, b.getF32Type ()), to);

        return arith::BitcastOp::create (b, loc, get_signless_type (to), v);
    }

    /* Positions are integers with 64 bits and a sign.  */
    Type position = IntegerType::get (b.getContext (), 64, IntegerType::Signed);

    if (isa<IndexType> (from))
    {
        v = arith::IndexCastOp::create (b, loc, b.getI64Type (), v);

        return convert_number (b, v, position, to);
    }

    if (isa<IndexType> (to))
        return arith::IndexCastOp::create (
            b, loc, to, convert_number (b, v, from, position));

    bool is_float = isa<FloatType> (from), to_float = isa<FloatType> (to);

    if (is_float && to_float)
        return refloat (b, v, to);

    if (!is_float && !to_float)
        return resize (b, v, get_signless_type (to), is_signed (from));

    /* Processors only convert to 32 bits and more.  Smaller integers are the
       lowest bits of these.  */
    if (is_float)
    {
        unsigned bits
            = std::max (get_signless_type (to).getIntOrFloatBitWidth (), 32u);

        Type wide = b.getIntegerType (bits);

        if (is_signed (to)
            || bits > get_signless_type (to).getIntOrFloatBitWidth ())
            v = arith::FPToSIOp::create (b, loc, wide, v);
        else
            v = arith::FPToUIOp::create (b, loc, wide, v);

        return resize (b, v, get_signless_type (to), is_signed (to));
    }

    if (is_signed (from))
        return arith::SIToFPOp::create (b, loc, to, v);

    return arith::UIToFPOp::create (b, loc, to, v);
}

/* Return the type of the dialect whose plain type is in memory for T.  */
static Type
get_memory_type (Type t)
{
    auto integer = dyn_cast<IntegerType> (get_stored_type (t));

    if (!integer)
        return t;

    return IntegerType::get (t.getContext (), integer.getWidth (),
                             is_signed (t) ? IntegerType::Signed
                                           : IntegerType::Unsigned);
}

Value
convert_to_memory (OpBuilder &b, Value v, Type t)
{
    t = get_plain_type (t);

    return convert_number (b, v, t, get_memory_type (t));
}

Value
convert_from_memory (OpBuilder &b, Value v, Type t)
{
    t = get_plain_type (t);

    return convert_number (b, v, get_memory_type (t), t);
}

/* Reductions.  */

arith::AtomicRMWKind
get_arith_kind (ReductionKind kind, Type t)
{
    using arith::AtomicRMWKind;

    bool real = isa<FloatType> (t), sign = is_signed (t);

    switch (kind)
    {
    case ReductionKind::Add:
        return real ? AtomicRMWKind::addf : AtomicRMWKind::addi;
    case ReductionKind::Mul:
        return real ? AtomicRMWKind::mulf : AtomicRMWKind::muli;
    case ReductionKind::Min:
        return real   ? AtomicRMWKind::minimumf
               : sign ? AtomicRMWKind::mins
                      : AtomicRMWKind::minu;
    case ReductionKind::Max:
        return real   ? AtomicRMWKind::maximumf
               : sign ? AtomicRMWKind::maxs
                      : AtomicRMWKind::maxu;
    case ReductionKind::And:
        return AtomicRMWKind::andi;
    case ReductionKind::Or:
        return AtomicRMWKind::ori;
    case ReductionKind::Xor:
        return AtomicRMWKind::xori;
    }

    llvm_unreachable ("unknown kind");
}

/* Operations.  */

template <typename SignedOp, typename UnsignedOp>
static Value
by_sign (OpBuilder &b, Location loc, ValueRange in, bool sign)
{
    if (sign)
        return SignedOp::create (b, loc, in[0], in[1]);

    return UnsignedOp::create (b, loc, in[0], in[1]);
}

Value
ShrOp::emit (OpBuilder &b, ValueRange in)
{
    return by_sign<arith::ShRSIOp, arith::ShRUIOp> (
        b, getLoc (), in, is_signed (getNumberType (getA ())));
}

Value
DivOp::emit (OpBuilder &b, ValueRange in)
{
    if (isa<FloatType> (in[0].getType ()))
        return arith::DivFOp::create (b, getLoc (), in[0], in[1]);

    return by_sign<arith::DivSIOp, arith::DivUIOp> (
        b, getLoc (), in, is_signed (getNumberType (getA ())));
}

Value
RemOp::emit (OpBuilder &b, ValueRange in)
{
    /* The rest is exact, also if it is computed with more digits.  */
    if (Type t = in[0].getType (); t.isBF16 ())
    {
        Value x = refloat (b, in[0], b.getF32Type ());
        Value y = refloat (b, in[1], b.getF32Type ());

        return refloat (b, arith::RemFOp::create (b, getLoc (), x, y), t);
    }

    if (isa<FloatType> (in[0].getType ()))
        return arith::RemFOp::create (b, getLoc (), in[0], in[1]);

    return by_sign<arith::RemSIOp, arith::RemUIOp> (
        b, getLoc (), in, is_signed (getNumberType (getA ())));
}

/* Each has an operation for floats, and one for integers.  */
#define YO_ARITH(Op, Float, Int)                                               \
    Value Op::emit (OpBuilder &B, ValueRange In)                               \
    {                                                                          \
        if (isa<FloatType> (In[0].getType ()))                                 \
            return arith::Float::create (B, getLoc (), In[0], In[1],           \
                                         get_fast_math (B));                   \
        return arith::Int::create (B, getLoc (), In[0], In[1]);                \
    }

YO_ARITH (AddOp, AddFOp, AddIOp)
YO_ARITH (SubOp, SubFOp, SubIOp)
YO_ARITH (MulOp, MulFOp, MulIOp)

#undef YO_ARITH

#define YO_EXTREME(Op, Kind)                                                   \
    Value Op::emit (OpBuilder &B, ValueRange In)                               \
    {                                                                          \
        return arith::getReductionOp (                                         \
            get_arith_kind (ReductionKind::Kind, getNumberType (getA ())), B,  \
            getLoc (), In[0], In[1]);                                          \
    }

YO_EXTREME (MinOp, Min)
YO_EXTREME (MaxOp, Max)

#undef YO_EXTREME

/* The predicates are for floats, and for integers with and without a sign.  */
#define YO_COMPARE(Op, Real, Sign, NoSign)                                     \
    Value Op::emit (OpBuilder &B, ValueRange In)                               \
    {                                                                          \
        Type T = getNumberType (getA ());                                      \
        if (isa<FloatType> (T))                                                \
            return arith::CmpFOp::create (                                     \
                B, getLoc (), arith::CmpFPredicate::Real, In[0], In[1]);       \
        return arith::CmpIOp::create (B, getLoc (),                            \
                                      is_signed (T)                            \
                                          ? arith::CmpIPredicate::Sign         \
                                          : arith::CmpIPredicate::NoSign,      \
                                      In[0], In[1]);                           \
    }

YO_COMPARE (EqOp, OEQ, eq, eq)
YO_COMPARE (NeOp, UNE, ne, ne)
YO_COMPARE (LtOp, OLT, slt, ult)
YO_COMPARE (LeOp, OLE, sle, ule)

#undef YO_COMPARE

/* Return the integer X with the type of V.  */
static Value
number (OpBuilder &b, Value v, int64_t x)
{
    TypedAttr attr = isa<IndexType> (v.getType ())
                         ? b.getIndexAttr (x)
                         : b.getIntegerAttr (v.getType (), x);

    return arith::ConstantOp::create (b, v.getLoc (), attr);
}

Value
NegOp::emit (OpBuilder &b, ValueRange in)
{
    if (isa<FloatType> (in[0].getType ()))
        return arith::NegFOp::create (b, getLoc (), in[0]);

    return arith::SubIOp::create (b, getLoc (), number (b, in[0], 0), in[0]);
}

Value
NotOp::emit (OpBuilder &b, ValueRange in)
{
    return arith::XOrIOp::create (b, getLoc (), in[0], number (b, in[0], -1));
}

Value
AbsOp::emit (OpBuilder &b, ValueRange in)
{
    if (isa<FloatType> (in[0].getType ()))
        return math::AbsFOp::create (b, getLoc (), in[0]);

    if (is_signed (getNumberType (getA ())))
        return math::AbsIOp::create (b, getLoc (), in[0]);

    return in[0];
}

Value
MulhiOp::emit (OpBuilder &b, ValueRange in)
{
    if (is_signed (getNumberType (getA ())))
        return arith::MulSIExtendedOp::create (b, getLoc (), in[0], in[1])
            .getHigh ();

    return arith::MulUIExtendedOp::create (b, getLoc (), in[0], in[1])
        .getHigh ();
}

Value
CastOp::emit (OpBuilder &b, ValueRange in)
{
    return convert_number (b, in[0], getNumberType (getA ()),
                           getNumberType (getResult ()));
}

Value
BitsOp::emit (OpBuilder &b, ValueRange in)
{
    Type to = get_signless_type (getNumberType (getResult ()));

    if (in[0].getType () == to)
        return in[0];

    return arith::BitcastOp::create (b, getLoc (), to, in[0]);
}

/* MLIR has no translation of math.isinf.  */
Value
IsinfOp::emit (OpBuilder &b, ValueRange in)
{
    auto ty = cast<FloatType> (in[0].getType ());
    Value most = arith::ConstantOp::create (
        b, getLoc (),
        b.getFloatAttr (ty, APFloat::getInf (ty.getFloatSemantics ())));

    return arith::CmpFOp::create (b, getLoc (), arith::CmpFPredicate::OEQ,
                                  math::AbsFOp::create (b, getLoc (), in[0]),
                                  most);
}

/* These are the same in another dialect.  */
#define YO_SAME(Op, Other)                                                     \
    Value Op::emit (OpBuilder &B, ValueRange In)                               \
    {                                                                          \
        return Other::create (B, getLoc (), In);                               \
    }

YO_SAME (AndOp, arith::AndIOp)
YO_SAME (OrOp, arith::OrIOp)
YO_SAME (XorOp, arith::XOrIOp)
YO_SAME (ShlOp, arith::ShLIOp)
YO_SAME (SelectOp, arith::SelectOp)
YO_SAME (FmaOp, math::FmaOp)
YO_SAME (PowOp, math::PowFOp)
YO_SAME (Atan2Op, math::Atan2Op)
YO_SAME (CopysignOp, math::CopySignOp)
YO_SAME (PopcountOp, math::CtPopOp)
YO_SAME (SqrtOp, math::SqrtOp)
YO_SAME (ExpOp, math::ExpOp)
YO_SAME (LogOp, math::LogOp)
YO_SAME (SinOp, math::SinOp)
YO_SAME (CosOp, math::CosOp)
YO_SAME (TanhOp, math::TanhOp)
YO_SAME (FloorOp, math::FloorOp)
YO_SAME (CeilOp, math::CeilOp)
YO_SAME (RoundOp, math::RoundEvenOp)
YO_SAME (TruncOp, math::TruncOp)
YO_SAME (RsqrtOp, math::RsqrtOp)
YO_SAME (CbrtOp, math::CbrtOp)
YO_SAME (Exp2Op, math::Exp2Op)
YO_SAME (Expm1Op, math::ExpM1Op)
YO_SAME (Log2Op, math::Log2Op)
YO_SAME (Log10Op, math::Log10Op)
YO_SAME (Log1pOp, math::Log1pOp)
YO_SAME (TanOp, math::TanOp)
YO_SAME (AsinOp, math::AsinOp)
YO_SAME (AcosOp, math::AcosOp)
YO_SAME (AtanOp, math::AtanOp)
YO_SAME (SinhOp, math::SinhOp)
YO_SAME (CoshOp, math::CoshOp)
YO_SAME (AsinhOp, math::AsinhOp)
YO_SAME (AcoshOp, math::AcoshOp)
YO_SAME (AtanhOp, math::AtanhOp)
YO_SAME (ErfOp, math::ErfOp)
YO_SAME (ErfcOp, math::ErfcOp)
YO_SAME (ClzOp, math::CountLeadingZerosOp)
YO_SAME (CtzOp, math::CountTrailingZerosOp)
YO_SAME (IsnanOp, math::IsNaNOp)
YO_SAME (IsfiniteOp, math::IsFiniteOp)

#undef YO_SAME

}
