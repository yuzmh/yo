//===- Num.h - Formulas with numbers of MLIR --------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_TRANSFORMS_NUM_H
#define YO_TRANSFORMS_NUM_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/TypeUtilities.h"
#include <concepts>

namespace yo {

/// A number of a formula: a value, or a literal that takes the type of what it
/// is combined with. The values are floats, integers with a sign, or positions,
/// and may be vectors. The operators create operations at the place of the
/// builder. Positions never overflow, and are not negative in divisions.
class Num {
public:
  Num(mlir::OpBuilder &B, mlir::Value V) : B(&B), V(V) {}
  Num(mlir::OpBuilder &B, mlir::Location Loc, mlir::OpFoldResult N)
      : B(&B), V(mlir::getValueOrCreateConstantIndexOp(B, Loc, N)) {}
  Num(double X) : Real(X) {}
  Num(std::integral auto X) : Real(double(X)), Integer(int64_t(X)) {}

  operator mlir::Value() const { return V; }

  bool isFloat() const {
    return mlir::isa<mlir::FloatType>(mlir::getElementTypeOrSelf(V));
  }
  bool isWide() const {
    return mlir::getElementTypeOrSelf(V).getIntOrFloatBitWidth() == 64;
  }

  /// Return this number as a value of the type of \p Like.
  Num as(Num Like) const {
    if (V)
      return *this;
    mlir::Type Element = mlir::getElementTypeOrSelf(Like.V);
    mlir::TypedAttr One =
        Like.isFloat()
            ? mlir::TypedAttr(Like.B->getFloatAttr(Element, Real))
            : mlir::TypedAttr(Like.B->getIntegerAttr(Element, Integer));
    if (auto Shaped = mlir::dyn_cast<mlir::ShapedType>(Like.V.getType()))
      One = mlir::DenseElementsAttr::get(Shaped, mlir::Attribute(One));
    return {*Like.B,
            mlir::arith::ConstantOp::create(*Like.B, Like.V.getLoc(), One)};
  }

  /// Return the result of OpT, which has this type.
  template <typename OpT> Num apply() const {
    return {*B, OpT::create(*B, V.getLoc(), V)};
  }

  /// Return the result of the conversion OpT to elements of type \p Element.
  template <typename OpT> Num convert(mlir::Type Element) const {
    auto Shaped = mlir::dyn_cast<mlir::ShapedType>(V.getType());
    return {*B, OpT::create(
                    *B, V.getLoc(),
                    Shaped ? mlir::Type(Shaped.clone(Element)) : Element, V)};
  }

  /// Return the integer with the same bits, and the float.
  Num bits() const {
    return convert<mlir::arith::BitcastOp>(
        B->getIntegerType(isWide() ? 64 : 32));
  }
  Num real() const {
    return convert<mlir::arith::BitcastOp>(
        isWide() ? mlir::Type(B->getF64Type()) : B->getF32Type());
  }

  /// Return the result of OpT for \p X, \p Y, and more.
  template <typename OpT, typename... Rest>
  static Num join(Num X, Num Y, Rest... More) {
    X = X.as(Y);
    return {*X.B, OpT::create(*X.B, X.V.getLoc(), X.V, Y.as(X).V, More...)};
  }

  friend Num operator+(Num X, Num Y) {
    return combine<mlir::arith::AddFOp, mlir::arith::AddIOp>(X, Y);
  }
  friend Num operator-(Num X, Num Y) {
    return combine<mlir::arith::SubFOp, mlir::arith::SubIOp>(X, Y);
  }
  friend Num operator*(Num X, Num Y) {
    return combine<mlir::arith::MulFOp, mlir::arith::MulIOp>(X, Y);
  }
  friend Num operator/(Num X, Num Y) {
    X = X.as(Y);
    return X.isFloat() ? join<mlir::arith::DivFOp>(X, Y)
                       : join<mlir::arith::DivUIOp>(X, Y);
  }
  friend Num operator%(Num X, Num Y) {
    return join<mlir::arith::RemUIOp>(X, Y);
  }
  friend Num operator&(Num X, Num Y) { return join<mlir::arith::AndIOp>(X, Y); }
  friend Num operator|(Num X, Num Y) { return join<mlir::arith::OrIOp>(X, Y); }
  friend Num operator^(Num X, Num Y) { return join<mlir::arith::XOrIOp>(X, Y); }
  friend Num operator<<(Num X, Num Y) {
    return join<mlir::arith::ShLIOp>(X, Y);
  }
  friend Num operator>>(Num X, Num Y) {
    return join<mlir::arith::ShRSIOp>(X, Y);
  }

  /// Shift \p X to the right, with zeros on the left.
  friend Num shiftZeros(Num X, Num Y) {
    return join<mlir::arith::ShRUIOp>(X, Y);
  }

  friend Num min(Num X, Num Y) { return join<mlir::arith::MinSIOp>(X, Y); }
  friend Num max(Num X, Num Y) { return join<mlir::arith::MaxSIOp>(X, Y); }
  friend Num select(mlir::Value If, Num X, Num Y) {
    X = X.as(Y);
    return {*X.B, mlir::arith::SelectOp::create(*X.B, X.V.getLoc(), If, X.V,
                                                Y.as(X).V)};
  }

#define YO_COMPARE(Operator, Float, Int)                                       \
  friend Num operator Operator(Num X, Num Y) {                                 \
    return compare(mlir::arith::CmpFPredicate::Float,                          \
                   mlir::arith::CmpIPredicate::Int, X, Y);                     \
  }
  YO_COMPARE(<, OLT, slt)
  YO_COMPARE(>, OGT, sgt)
  YO_COMPARE(>=, OGE, sge)
  YO_COMPARE(==, OEQ, eq)
  YO_COMPARE(!=, UNE, ne)
#undef YO_COMPARE

private:
  mlir::OpBuilder *B = nullptr;
  mlir::Value V;
  double Real = 0;
  int64_t Integer = 0;

  template <typename Float, typename Int> static Num combine(Num X, Num Y) {
    X = X.as(Y);
    if (X.isFloat())
      return join<Float>(X, Y, mlir::arith::FastMathFlags::contract);
    return join<Int>(X, Y,
                     X.V.getType().isIndex()
                         ? mlir::arith::IntegerOverflowFlags::nsw
                         : mlir::arith::IntegerOverflowFlags::none);
  }
  static Num compare(mlir::arith::CmpFPredicate Float,
                     mlir::arith::CmpIPredicate Int, Num X, Num Y) {
    X = X.as(Y);
    Y = Y.as(X);
    if (X.isFloat())
      return {*X.B,
              mlir::arith::CmpFOp::create(*X.B, X.V.getLoc(), Float, X.V, Y.V)};
    return {*X.B,
            mlir::arith::CmpIOp::create(*X.B, X.V.getLoc(), Int, X.V, Y.V)};
  }
};

} // namespace yo

#endif // YO_TRANSFORMS_NUM_H
