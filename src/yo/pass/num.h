/* num.h - Formulas with numbers of MLIR.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#ifndef YO_PASS_NUM_H
#define YO_PASS_NUM_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/IR/TypeUtilities.h"
#include <concepts>

namespace yo
{

/* A number of a formula: a value, or a literal that takes the type of what
   it is combined with.  The values are floats, integers with a sign, or
   positions, and may be vectors.  The operators create operations at the
   place of the builder.  Positions never overflow, and are not negative in
   divisions.  */
struct num
{
    mlir::OpBuilder *b = nullptr;
    mlir::Value v;
    double real = 0;
    int64_t whole = 0;

    num (mlir::OpBuilder &b, mlir::Value v) : b (&b), v (v)
    {
    }

    num (mlir::OpBuilder &b, mlir::Location loc, mlir::OpFoldResult n)
        : b (&b), v (mlir::getValueOrCreateConstantIndexOp (b, loc, n))
    {
    }

    num (double x) : real (x)
    {
    }

    num (std::integral auto x) : real (double (x)), whole (int64_t (x))
    {
    }

    operator mlir::Value () const
    {
        return v;
    }
};

typedef struct num num_t;

/* Return whether the elements of the value X are floats.  */
inline bool
is_float (num_t x)
{
    return mlir::isa<mlir::FloatType> (mlir::getElementTypeOrSelf (x.v));
}

/* Return X as a value of the type of LIKE.  */
inline num_t
match (num_t x, num_t like)
{
    if (x.v)
        return x;

    mlir::Type t = mlir::getElementTypeOrSelf (like.v);
    mlir::TypedAttr one;

    if (is_float (like))
        one = like.b->getFloatAttr (t, x.real);
    else
        one = like.b->getIntegerAttr (
            t,
            llvm::APInt (64, x.whole, true)
                .sextOrTrunc (t.isIndex () ? 64 : t.getIntOrFloatBitWidth ()));

    if (auto shaped = mlir::dyn_cast<mlir::ShapedType> (like.v.getType ()))
        one = mlir::DenseElementsAttr::get (shaped, mlir::Attribute (one));

    return { *like.b,
             mlir::arith::ConstantOp::create (*like.b, like.v.getLoc (), one) };
}

/* Return the conversion OP_T of X to elements of type ELEMENT, unless it has
   them.  */
template <typename op_t>
num_t
convert (num_t x, mlir::Type element)
{
    auto shaped = mlir::dyn_cast<mlir::ShapedType> (x.v.getType ());

    if (mlir::getElementTypeOrSelf (x.v) == element)
        return x;

    if (shaped)
        element = shaped.clone (element);

    return { *x.b, op_t::create (*x.b, x.v.getLoc (), element, x.v) };
}

/* Return the result of the operation OP_T for X, Y, and MORE.  */
template <typename op_t, typename... rest>
num_t
join (num_t x, num_t y, rest... more)
{
    x = match (x, y);
    y = match (y, x);

    return { *x.b, op_t::create (*x.b, x.v.getLoc (), x.v, y.v, more...) };
}

/* Return the result of FLOAT_OP or INT_OP for X and Y, as their type wants.  */
template <typename float_op, typename int_op>
num_t
calculate (num_t x, num_t y)
{
    using flags = mlir::arith::IntegerOverflowFlags;

    x = match (x, y);

    if (is_float (x))
        return join<float_op> (x, y, mlir::arith::FastMathFlags::contract);

    return join<int_op> (x, y,
                         x.v.getType ().isIndex () ? flags::nsw : flags::none);
}

/* Return whether P holds for the floats X and Y, or Q for the integers.  */
inline num_t
compare (mlir::arith::CmpFPredicate p, mlir::arith::CmpIPredicate q, num_t x,
         num_t y)
{
    x = match (x, y);
    y = match (y, x);
    mlir::Location loc = x.v.getLoc ();

    if (is_float (x))
        return { *x.b, mlir::arith::CmpFOp::create (*x.b, loc, p, x.v, y.v) };

    return { *x.b, mlir::arith::CmpIOp::create (*x.b, loc, q, x.v, y.v) };
}

/* Return X where COND is true, and else Y.  */
inline num_t
select (mlir::Value cond, num_t x, num_t y)
{
    x = match (x, y);
    y = match (y, x);

    return { *x.b, mlir::arith::SelectOp::create (*x.b, x.v.getLoc (), cond,
                                                  x.v, y.v) };
}

/* Return X / Y.  Integers have no sign here.  */
inline num_t
operator/ (num_t x, num_t y)
{
    return is_float (x.v ? x : y) ? join<mlir::arith::DivFOp> (x, y)
                                  : join<mlir::arith::DivUIOp> (x, y);
}

#define YO_CALCULATE(name, float_op, int_op)                                   \
    inline num_t name (num_t x, num_t y)                                       \
    {                                                                          \
        return calculate<mlir::arith::float_op, mlir::arith::int_op> (x, y);   \
    }
YO_CALCULATE (operator+, AddFOp, AddIOp)
YO_CALCULATE (operator-, SubFOp, SubIOp)
YO_CALCULATE (operator*, MulFOp, MulIOp)
#undef YO_CALCULATE

/* The shift to the right keeps the sign, and shift_zeros does not.  */
#define YO_JOIN(name, op)                                                      \
    inline num_t name (num_t x, num_t y)                                       \
    {                                                                          \
        return join<mlir::arith::op> (x, y);                                   \
    }
YO_JOIN (operator%, RemUIOp)
YO_JOIN (operator&, AndIOp)
YO_JOIN (operator|, OrIOp)
YO_JOIN (operator^, XOrIOp)
YO_JOIN (operator<<, ShLIOp)
YO_JOIN (operator>>, ShRSIOp)
YO_JOIN (shift_zeros, ShRUIOp)
YO_JOIN (min, MinSIOp)
YO_JOIN (max, MaxSIOp)
#undef YO_JOIN

#define YO_COMPARE(name, float_kind, int_kind)                                 \
    inline num_t name (num_t x, num_t y)                                       \
    {                                                                          \
        return compare (mlir::arith::CmpFPredicate::float_kind,                \
                        mlir::arith::CmpIPredicate::int_kind, x, y);           \
    }
YO_COMPARE (operator<, OLT, slt)
YO_COMPARE (operator>, OGT, sgt)
YO_COMPARE (operator>=, OGE, sge)
YO_COMPARE (operator==, OEQ, eq)
YO_COMPARE (operator!=, UNE, ne)
#undef YO_COMPARE

}

#endif /* YO_PASS_NUM_H */
