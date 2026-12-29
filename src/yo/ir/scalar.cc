/* scalar.cc - Numbers in memory and in MLIR.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "ir/ir.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"

using namespace mlir;

namespace yo
{

bool
is_small_float (Type t)
{
    return isa<FloatType> (t) && t.getIntOrFloatBitWidth () <= 8;
}

/* Return whether integers of type T have a sign, which positions have, too.  */
static bool
is_signed (Type t)
{
    return !t.isUnsignedInteger ();
}

/* Return the integer without a sign that has the bits of the small float
   T, and other types as they are.  */
static Type
get_plain_type (Type t)
{
    if (!is_small_float (t))
        return t;

    return IntegerType::get (t.getContext (), t.getIntOrFloatBitWidth (),
                             IntegerType::Unsigned);
}

Type
get_signless_type (Type t)
{
    t = get_plain_type (t);

    if (!isa<IntegerType> (t))
        return t;

    return IntegerType::get (t.getContext (), t.getIntOrFloatBitWidth ());
}

unsigned
get_storage_width (Type t)
{
    return unsigned (llvm::PowerOf2Ceil (t.getIntOrFloatBitWidth ()));
}

/* Return the type of the dialect whose plain type is in memory for T.  */
static Type
get_memory_type (Type t)
{
    t = get_plain_type (t);

    if (isa<FloatType> (t))
        return t;

    return IntegerType::get (
        t.getContext (), isa<IndexType> (t) ? 64 : get_storage_width (t),
        is_signed (t) ? IntegerType::Signed : IntegerType::Unsigned);
}

Type
get_stored_type (Type t)
{
    return get_signless_type (get_memory_type (t));
}

/* Conversions.  */

Value
convert_number (OpBuilder &b, Value v, Type from, Type to)
{
    Location loc = v.getLoc ();
    Type f32 = b.getF32Type ();

    if (from == to)
        return v;

    /* Small floats go through F32, for which devices have instructions.  */
    if (is_small_float (from))
    {
        v = arith::BitcastOp::create (b, loc, from, v);
        v = arith::ExtFOp::create (b, loc, f32, v);

        return convert_number (b, v, f32, to);
    }

    if (is_small_float (to))
    {
        v = convert_number (b, v, from, f32);
        v = arith::TruncFOp::create (b, loc, to, v);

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

    unsigned bits = to.getIntOrFloatBitWidth ();
    bool is_float = isa<FloatType> (from), to_float = isa<FloatType> (to);

    /* The two floats with 16 bits have no direct conversion.  */
    if (is_float && to_float && bits == from.getIntOrFloatBitWidth ())
        return convert_number (b, convert_number (b, v, from, f32), f32, to);

    /* Processors only convert floats to 32 bits and more.  Smaller integers are
       the lowest bits of these.  */
    if (is_float && !to_float && bits < 32)
    {
        v = arith::FPToSIOp::create (b, loc, b.getI32Type (), v);

        return arith::TruncIOp::create (b, loc, get_signless_type (to), v);
    }

    return convertScalarToDtype (b, loc, v, get_signless_type (to),
                                 !is_signed (is_float ? to : from));
}

Value
convert_to_memory (OpBuilder &b, Value v, Type t)
{
    return convert_number (b, v, get_plain_type (t), get_memory_type (t));
}

Value
convert_from_memory (OpBuilder &b, Value v, Type t)
{
    return convert_number (b, v, get_memory_type (t), get_plain_type (t));
}

/* Reductions.  */

arith::AtomicRMWKind
get_arith_kind (ReductionKind kind, Type t)
{
    using arith::AtomicRMWKind;

    /* For floats, and for integers with and without a sign.  */
    static constexpr AtomicRMWKind kinds[][3] = {
        { AtomicRMWKind::addf, AtomicRMWKind::addi, AtomicRMWKind::addi },
        { AtomicRMWKind::mulf, AtomicRMWKind::muli, AtomicRMWKind::muli },
        { AtomicRMWKind::minimumf, AtomicRMWKind::mins, AtomicRMWKind::minu },
        { AtomicRMWKind::maximumf, AtomicRMWKind::maxs, AtomicRMWKind::maxu },
        { {}, AtomicRMWKind::andi, AtomicRMWKind::andi },
        { {}, AtomicRMWKind::ori, AtomicRMWKind::ori },
        { {}, AtomicRMWKind::xori, AtomicRMWKind::xori },
    };

    int column = isa<FloatType> (t) ? 0 : is_signed (t) ? 1 : 2;

    return kinds[unsigned (kind)][column];
}

/* Operations.  Each emit function computes one element from the operands IN,
   which have no sign, while the operands of the operation itself still tell it.
 */

Value
emit_same (OpBuilder &b, Operation *op, ValueRange in, StringRef real,
           StringRef sign, StringRef nosign)
{
    Type t = op->getOperand (0).getType ();
    StringRef name = isa<FloatType> (t) ? real : is_signed (t) ? sign : nosign;

    OperationState state (op->getLoc (), name, in,
                          get_signless_type (op->getResult (0).getType ()));

    Operation *same = b.create (state);

    /* The changes of numbers that the interface permits.  */
    if (auto fast = dyn_cast<arith::ArithFastMathInterface> (same))
        same->setAttr (fast.getFastMathAttrName (),
                       arith::FastMathFlagsAttr::get (
                           b.getContext (), arith::FastMathFlags::contract));

    return same->getResult (0);
}

Value
emit_compare (OpBuilder &b, Value a, ValueRange in, arith::CmpFPredicate real,
              arith::CmpIPredicate sign, arith::CmpIPredicate nosign)
{
    if (isa<FloatType> (a.getType ()))
        return arith::CmpFOp::create (b, a.getLoc (), real, in[0], in[1]);

    return arith::CmpIOp::create (
        b, a.getLoc (), is_signed (a.getType ()) ? sign : nosign, in[0], in[1]);
}

/* Return the rest of a division.  It is exact, so that floats with 16 bits can
   use the one for F32.  */
Value
RemOp::emit (OpBuilder &b, ValueRange in)
{
    Type t = in[0].getType ();

    if (!isa<FloatType> (t) || t.getIntOrFloatBitWidth () != 16)
        return emit_same (b, *this, in, "arith.remf", "arith.remsi",
                          "arith.remui");

    Type f32 = b.getF32Type ();
    Value x = arith::ExtFOp::create (b, getLoc (), f32, in[0]);
    Value y = arith::ExtFOp::create (b, getLoc (), f32, in[1]);
    Value rest = arith::RemFOp::create (b, getLoc (), x, y);

    return arith::TruncFOp::create (b, getLoc (), t, rest);
}

/* Return the integer X with the type of V as a constant.  */
static Value
number (OpBuilder &b, Value v, int64_t x)
{
    Type ty = v.getType ();
    APInt bits = APInt (64, x, true).sextOrTrunc (ty.getIntOrFloatBitWidth ());

    return arith::ConstantOp::create (b, v.getLoc (),
                                      b.getIntegerAttr (ty, bits));
}

/* Change the sign.  Integers are subtracted from 0.  */
Value
NegOp::emit (OpBuilder &b, ValueRange in)
{
    if (isa<FloatType> (in[0].getType ()))
        return arith::NegFOp::create (b, getLoc (), in[0]);

    return arith::SubIOp::create (b, getLoc (), number (b, in[0], 0), in[0]);
}

/* Flip all bits.  */
Value
NotOp::emit (OpBuilder &b, ValueRange in)
{
    return arith::XOrIOp::create (b, getLoc (), in[0], number (b, in[0], -1));
}

/* Remove the sign.  Integers without one stay as they are.  */
Value
AbsOp::emit (OpBuilder &b, ValueRange in)
{
    if (isa<FloatType> (in[0].getType ()))
        return math::AbsFOp::create (b, getLoc (), in[0]);

    if (is_signed (getA ().getType ()))
        return math::AbsIOp::create (b, getLoc (), in[0]);

    return in[0];
}

/* Return the upper half of the product, which has twice as many bits.  */
Value
MulhiOp::emit (OpBuilder &b, ValueRange in)
{
    if (is_signed (getA ().getType ()))
        return arith::MulSIExtendedOp::create (b, getLoc (), in[0], in[1])
            .getHigh ();

    return arith::MulUIExtendedOp::create (b, getLoc (), in[0], in[1])
        .getHigh ();
}

/* Convert the number to the type of the result.  */
Value
CastOp::emit (OpBuilder &b, ValueRange in)
{
    return convert_number (b, in[0], getA ().getType (), getType ());
}

/* Take the same bits as the type of the result.  */
Value
BitsOp::emit (OpBuilder &b, ValueRange in)
{
    Type to = get_signless_type (getType ());

    if (in[0].getType () == to)
        return in[0];

    return arith::BitcastOp::create (b, getLoc (), to, in[0]);
}

/* Compare the size of the number with infinity, as MLIR has no translation of
   math.isinf.  */
Value
IsinfOp::emit (OpBuilder &b, ValueRange in)
{
    auto ty = cast<FloatType> (in[0].getType ());
    Value inf = arith::ConstantOp::create (
        b, getLoc (),
        b.getFloatAttr (ty, APFloat::getInf (ty.getFloatSemantics ())));

    return arith::CmpFOp::create (b, getLoc (), arith::CmpFPredicate::OEQ,
                                  math::AbsFOp::create (b, getLoc (), in[0]),
                                  inf);
}

}
