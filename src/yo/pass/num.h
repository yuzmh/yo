/* num.h - Formulas with numbers of MLIR.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#ifndef YO_TRANSFORMS_NUM_H
#define YO_TRANSFORMS_NUM_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/TypeUtilities.h"
#include <concepts>

namespace yo
{

/* A number of a formula: a value, or a literal that takes the type of what
   it is combined with.  The values are floats, integers with a sign, or
   positions, and may be vectors.  The operators create operations at the
   place of the builder.  Positions never overflow, and are not negative in
   divisions.  */
class Num
{
  public:
    Num (mlir::OpBuilder &b, mlir::Value v) : b (&b), v (v)
    {
    }

    Num (mlir::OpBuilder &b, mlir::Location loc, mlir::OpFoldResult n)
        : b (&b), v (mlir::getValueOrCreateConstantIndexOp (b, loc, n))
    {
    }

    Num (double x) : literal (x)
    {
    }

    Num (std::integral auto x) : literal (double (x)), integer (int64_t (x))
    {
    }

    operator mlir::Value () const
    {
        return v;
    }

    bool
    is_float () const
    {
        return mlir::isa<mlir::FloatType> (mlir::getElementTypeOrSelf (v));
    }

    bool
    is_wide () const
    {
        return mlir::getElementTypeOrSelf (v).getIntOrFloatBitWidth () == 64;
    }

    /* Return this number as a value of the type of LIKE.  */
    Num
    as (Num like) const
    {
        if (v)
            return *this;

        mlir::Type element = mlir::getElementTypeOrSelf (like.v);

        mlir::TypedAttr one
            = like.is_float ()
                  ? mlir::TypedAttr (like.b->getFloatAttr (element, literal))
                  : mlir::TypedAttr (like.b->getIntegerAttr (element, integer));

        if (auto shaped = mlir::dyn_cast<mlir::ShapedType> (like.v.getType ()))
            one = mlir::DenseElementsAttr::get (shaped, mlir::Attribute (one));

        return { *like.b, mlir::arith::ConstantOp::create (
                              *like.b, like.v.getLoc (), one) };
    }

    /* Return the result of OpT, which has this type.  */
    template <typename op_t>
    Num
    apply () const
    {
        return { *b, op_t::create (*b, v.getLoc (), v) };
    }

    /* Return the result of the conversion OpT to elements of type ELEMENT.  */
    template <typename op_t>
    Num
    convert (mlir::Type element) const
    {
        auto shaped = mlir::dyn_cast<mlir::ShapedType> (v.getType ());

        return { *b, op_t::create (*b, v.getLoc (),
                                   shaped ? mlir::Type (shaped.clone (element))
                                          : element,
                                   v) };
    }

    /* Return the integer with the same bits, and the float.  */
    Num
    bits () const
    {
        return convert<mlir::arith::BitcastOp> (
            b->getIntegerType (is_wide () ? 64 : 32));
    }

    Num
    real () const
    {
        return convert<mlir::arith::BitcastOp> (
            is_wide () ? mlir::Type (b->getF64Type ()) : b->getF32Type ());
    }

    /* Return the result of OpT for X, Y, and more.  */
    template <typename op_t, typename... rest>
    static Num
    join (Num x, Num y, rest... more)
    {
        x = x.as (y);

        return { *x.b,
                 op_t::create (*x.b, x.v.getLoc (), x.v, y.as (x).v, more...) };
    }

    friend Num
    operator+ (Num x, Num y)
    {
        return combine<mlir::arith::AddFOp, mlir::arith::AddIOp> (x, y);
    }

    friend Num
    operator- (Num x, Num y)
    {
        return combine<mlir::arith::SubFOp, mlir::arith::SubIOp> (x, y);
    }

    friend Num
    operator* (Num x, Num y)
    {
        return combine<mlir::arith::MulFOp, mlir::arith::MulIOp> (x, y);
    }

    friend Num
    operator/ (Num x, Num y)
    {
        x = x.as (y);

        return x.is_float () ? join<mlir::arith::DivFOp> (x, y)
                             : join<mlir::arith::DivUIOp> (x, y);
    }

    friend Num
    operator% (Num x, Num y)
    {
        return join<mlir::arith::RemUIOp> (x, y);
    }

    friend Num
    operator& (Num x, Num y)
    {
        return join<mlir::arith::AndIOp> (x, y);
    }

    friend Num
    operator| (Num x, Num y)
    {
        return join<mlir::arith::OrIOp> (x, y);
    }

    friend Num
    operator^ (Num x, Num y)
    {
        return join<mlir::arith::XOrIOp> (x, y);
    }

    friend Num
    operator<< (Num x, Num y)
    {
        return join<mlir::arith::ShLIOp> (x, y);
    }

    friend Num
    operator>> (Num x, Num y)
    {
        return join<mlir::arith::ShRSIOp> (x, y);
    }

    /* Shift X to the right, with zeros on the left.  */
    friend Num
    shift_zeros (Num x, Num y)
    {
        return join<mlir::arith::ShRUIOp> (x, y);
    }

    friend Num
    min (Num x, Num y)
    {
        return join<mlir::arith::MinSIOp> (x, y);
    }

    friend Num
    max (Num x, Num y)
    {
        return join<mlir::arith::MaxSIOp> (x, y);
    }

    friend Num
    select (mlir::Value cond, Num x, Num y)
    {
        x = x.as (y);

        return { *x.b, mlir::arith::SelectOp::create (*x.b, x.v.getLoc (), cond,
                                                      x.v, y.as (x).v) };
    }

#define YO_COMPARE(Operator, Float, Int)                                       \
    friend Num operator Operator (Num X, Num Y)                                \
    {                                                                          \
        return compare (mlir::arith::CmpFPredicate::Float,                     \
                        mlir::arith::CmpIPredicate::Int, X, Y);                \
    }
    YO_COMPARE (<, OLT, slt)
    YO_COMPARE (>, OGT, sgt)
    YO_COMPARE (>=, OGE, sge)
    YO_COMPARE (==, OEQ, eq)
    YO_COMPARE (!=, UNE, ne)
#undef YO_COMPARE

  private:
    mlir::OpBuilder *b = nullptr;
    mlir::Value v;
    double literal = 0;
    int64_t integer = 0;

    template <typename float_op, typename int_op>
    static Num
    combine (Num x, Num y)
    {
        x = x.as (y);

        if (x.is_float ())
            return join<float_op> (x, y, mlir::arith::FastMathFlags::contract);

        return join<int_op> (x, y,
                             x.v.getType ().isIndex ()
                                 ? mlir::arith::IntegerOverflowFlags::nsw
                                 : mlir::arith::IntegerOverflowFlags::none);
    }

    static Num
    compare (mlir::arith::CmpFPredicate p, mlir::arith::CmpIPredicate q, Num x,
             Num y)
    {
        x = x.as (y);
        y = y.as (x);

        if (x.is_float ())
            return { *x.b, mlir::arith::CmpFOp::create (*x.b, x.v.getLoc (), p,
                                                        x.v, y.v) };

        return { *x.b, mlir::arith::CmpIOp::create (*x.b, x.v.getLoc (), q, x.v,
                                                    y.v) };
    }
};

}

#endif /* YO_TRANSFORMS_NUM_H */
