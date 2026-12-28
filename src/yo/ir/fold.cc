/* fold.cc - Folds and rewrites.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   These rules hold for all types and before any decision about loops.  Rules
   about bits of plain integers are left to arith and to LLVM, which have
   them already.  */

#include "ir/ir.h"
#include "mlir/Dialect/CommonFolders.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;

namespace yo
{

/* Constants.  */

/* Return the only element of the constant A, or null.  */
static Attribute
single (Attribute a)
{
    if (auto all = dyn_cast_or_null<SplatElementsAttr> (a))
        return all.getSplatValue<Attribute> ();

    return a;
}

/* Return whether the constant A is the integer or float X everywhere.  */
static bool
is_number (Attribute a, int64_t x)
{
    a = single (a);

    if (auto integer = dyn_cast_or_null<IntegerAttr> (a))
    {
        const APInt &bits = integer.getValue ();

        return bits
               == APInt (64, uint64_t (x), true)
                      .sextOrTrunc (bits.getBitWidth ());
    }

    if (auto real = dyn_cast_or_null<FloatAttr> (a))
        return real.getValue ().isExactlyValue (double (x));

    return false;
}

/* Return the constant X with the type TY, which has integers.  */
static Attribute
get_number_as (Type ty, int64_t x)
{
    Type element = getElementTypeOrSelf (ty);

    unsigned bits
        = isa<IndexType> (element) ? 64 : element.getIntOrFloatBitWidth ();

    auto one = IntegerAttr::get (
        element, APInt (64, uint64_t (x), true).sextOrTrunc (bits));

    if (auto shaped = dyn_cast<ShapedType> (ty))
        return DenseElementsAttr::get (shaped, Attribute (one));

    return one;
}

/* Return FN of two integer constants, or null if they are something else.  */
template <typename fn>
static Attribute
fold_integers (ArrayRef<Attribute> in, fn compute)
{
    return constFoldBinaryOp<IntegerAttr> (in, compute);
}

static bool
is_integer (Type t)
{
    return !isa<FloatType> (getElementTypeOrSelf (t));
}

/* Return V if the operation that it replaces has the same type.  */
static OpFoldResult
fold_if_same_type (Value v, Type want)
{
    return v.getType () == want ? OpFoldResult (v) : OpFoldResult ();
}

/* Return V if BY is the number NEUTRAL, which does not change it.  */
static OpFoldResult
fold_neutral (Value v, Attribute by, int64_t neutral, Type want)
{
    return is_number (by, neutral) ? fold_if_same_type (v, want)
                                   : OpFoldResult ();
}

/* Return what V was before OpT, which undoes itself, or null.  */
template <typename op_t>
static Value
fold_twice (Value v)
{
    auto inner = v.getDefiningOp<op_t> ();

    return inner ? inner.getA () : Value ();
}

OpFoldResult
ConstOp::fold (FoldAdaptor)
{
    return getValue ();
}

/* Arithmetic.  Operands that are constants are on the right of commutative
   operations.  Adding 0.0 is not in the list, as it changes -0.0.  */

OpFoldResult
AddOp::fold (FoldAdaptor in)
{
    if (is_integer (getType ()) && is_number (in.getB (), 0))
        return fold_if_same_type (getA (), getType ());

    return fold_integers (in.getOperands (), [] (const APInt &a, const APInt &b)
                          { return a + b; });
}

OpFoldResult
SubOp::fold (FoldAdaptor in)
{
    if (is_integer (getType ()) && getA () == getB ())
        return get_number_as (getType (), 0);

    if (is_integer (getType ()) && is_number (in.getB (), 0))
        return fold_if_same_type (getA (), getType ());

    return fold_integers (in.getOperands (), [] (const APInt &a, const APInt &b)
                          { return a - b; });
}

OpFoldResult
MulOp::fold (FoldAdaptor in)
{
    if (is_number (in.getB (), 1))
        return fold_if_same_type (getA (), getType ());

    if (is_integer (getType ()) && is_number (in.getB (), 0))
        return get_number_as (getType (), 0);

    return fold_integers (in.getOperands (), [] (const APInt &a, const APInt &b)
                          { return a * b; });
}

#define YO_FOLD(Op, Fold)                                                      \
    OpFoldResult Op::fold ([[maybe_unused]] FoldAdaptor In)                    \
    {                                                                          \
        return Fold;                                                           \
    }

YO_FOLD (MinOp, getA () == getB () ? getA () : Value ())
YO_FOLD (MaxOp, getA () == getB () ? getA () : Value ())
YO_FOLD (DivOp, fold_neutral (getA (), In.getB (), 1, getType ()))
YO_FOLD (ShlOp, fold_neutral (getA (), In.getB (), 0, getType ()))
YO_FOLD (ShrOp, fold_neutral (getA (), In.getB (), 0, getType ()))
YO_FOLD (NegOp, fold_twice<NegOp> (getA ()))
YO_FOLD (NotOp, fold_twice<NotOp> (getA ()))

#undef YO_FOLD

OpFoldResult
AndOp::fold (FoldAdaptor in)
{
    if (getA () == getB () || is_number (in.getB (), -1))
        return fold_if_same_type (getA (), getType ());

    if (is_number (in.getB (), 0))
        return get_number_as (getType (), 0);

    return fold_integers (in.getOperands (), [] (const APInt &a, const APInt &b)
                          { return a & b; });
}

OpFoldResult
OrOp::fold (FoldAdaptor in)
{
    if (getA () == getB () || is_number (in.getB (), 0))
        return fold_if_same_type (getA (), getType ());

    if (is_number (in.getB (), -1))
        return get_number_as (getType (), -1);

    return fold_integers (in.getOperands (), [] (const APInt &a, const APInt &b)
                          { return a | b; });
}

OpFoldResult
XorOp::fold (FoldAdaptor in)
{
    if (getA () == getB ())
        return get_number_as (getType (), 0);

    if (is_number (in.getB (), 0))
        return fold_if_same_type (getA (), getType ());

    return fold_integers (in.getOperands (), [] (const APInt &a, const APInt &b)
                          { return a ^ b; });
}

OpFoldResult
SelectOp::fold (FoldAdaptor in)
{
    if (getA () == getB () || is_number (in.getCond (), 1))
        return getA ();

    if (is_number (in.getCond (), 0))
        return getB ();

    return {};
}

/* Return whether TO has each number of the integer type FROM.  */
static bool
widens (Type from, Type to)
{
    auto a = dyn_cast<IntegerType> (getElementTypeOrSelf (from));
    auto b = dyn_cast<IntegerType> (getElementTypeOrSelf (to));

    if (!a || !b)
        return false;

    if (a.isUnsigned () && b.isSigned ())
        return b.getWidth () > a.getWidth ();

    return a.isUnsigned () == b.isUnsigned () && b.getWidth () >= a.getWidth ();
}

OpFoldResult
CastOp::fold (FoldAdaptor in)
{
    if (getA ().getType () == getType ())
        return getA ();

    /* Without a loss in the middle, the first type does not matter.  */
    auto inner = getA ().getDefiningOp<CastOp> ();

    if (inner && widens (inner.getA ().getType (), getA ().getType ()))
    {
        setOperand (inner.getA ());

        return getResult ();
    }

    /* A constant takes the new type.  */
    auto number = dyn_cast_or_null<IntegerAttr> (in.getA ());

    if (!number || isa<FloatType> (getType ()))
        return {};

    unsigned bits = isa<IndexType> (getType ())
                        ? 64
                        : getType ().getIntOrFloatBitWidth ();

    bool no_sign = number.getType ().isUnsignedInteger ();
    APInt val = no_sign ? number.getValue ().zextOrTrunc (bits)
                        : number.getValue ().sextOrTrunc (bits);

    return IntegerAttr::get (getType (), val);
}

OpFoldResult
BitsOp::fold (FoldAdaptor)
{
    if (getA ().getType () == getType ())
        return getA ();

    if (auto inner = getA ().getDefiningOp<BitsOp> ())
    {
        setOperand (inner.getA ());

        return getResult ();
    }

    return {};
}

namespace
{

/* Return V with the axes FROM replaced by the values TO.  V has no
   reductions, so that there are no axes that belong to a part of it.  */
Value
replace_axes (RewriterBase &b, Value v, ValueRange from, ValueRange to,
              llvm::DenseMap<Value, Value> &done)
{
    if (Value old = done.lookup (v))
        return old;

    for (auto [axis, by] : llvm::zip (from, to))
    {
        if (axis == v)
            return by;
    }

    Operation *op = v.getDefiningOp ();

    if (!op || op->getNumOperands () == 0 || isa<ShapedType> (v.getType ()))
        return v;

    IRMapping map;

    for (Value operand : op->getOperands ())
        map.map (operand, replace_axes (b, operand, from, to, done));

    return done[v] = b.clone (*op, map)->getResult (0);
}

/* An element of a cheap tensor is computed where it is needed.  */
LogicalResult
inline_bind (LoadOp load, PatternRewriter &b)
{
    auto bind = load.getSource ().getDefiningOp<BindOp> ();

    if (!bind || !is_cheap (bind.getValue ()))
        return failure ();

    llvm::DenseMap<Value, Value> done;

    b.replaceOp (load, replace_axes (b, bind.getValue (), bind.getAxes (),
                                     load.getIndices (), done));

    return success ();
}

/* An element of a tensor with equal elements is a number.  */
LogicalResult
fold_splat (LoadOp load, PatternRewriter &b)
{
    SplatElementsAttr all;

    if (!matchPattern (load.getSource (), m_Constant (&all)))
        return failure ();

    b.replaceOpWithNewOp<ConstOp> (
        load, cast<TypedAttr> (all.getSplatValue<Attribute> ()));

    return success ();
}

/* What was just stored does not have to be loaded.  */
LogicalResult
forward_store (LoadOp load, PatternRewriter &b)
{
    auto store = load.getSource ().getDefiningOp<StoreOp> ();

    if (!store || store.getIndices () != load.getIndices ())
        return failure ();

    b.replaceOp (load, store.getValue ());

    return success ();
}

/* An operation on whole tensors becomes the tensor of its elements.  */
struct lower_whole : OpInterfaceRewritePattern<Elementwise>
{
    uint64_t &next_id;

    lower_whole (MLIRContext *c, uint64_t &next_id)
        : OpInterfaceRewritePattern (c), next_id (next_id)
    {
    }

    LogicalResult
    matchAndRewrite (Elementwise op, PatternRewriter &b) const final
    {
        auto ty = dyn_cast<RankedTensorType> (op->getResultTypes ()[0]);

        if (!ty)
            return failure ();

        Location loc = op->getLoc ();
        SmallVector<Value> axes, operands;

        for (int64_t n : get_lengths (ty))
            axes.push_back (AxisOp::create (b, loc, next_id++, uint64_t (n)));

        for (Value v : op->getOperands ())
        {
            if (isa<ShapedType> (v.getType ()))
                v = LoadOp::create (b, loc, v, axes);

            operands.push_back (v);
        }

        OperationState state (loc, op->getName (), operands,
                              ty.getElementType (), op->getAttrs ());

        Value element = b.create (state)->getResult (0);

        b.replaceOpWithNewOp<BindOp> (op, ty, element, axes);

        return success ();
    }
};

}

void
LoadOp::getCanonicalizationPatterns (RewritePatternSet &set,
                                     MLIRContext *context)
{
    set.add (inline_bind).add (fold_splat).add (forward_store);
}

void
populate_whole_tensor_patterns (RewritePatternSet &set, uint64_t &next_id)
{
    set.add<lower_whole> (set.getContext (), next_id);
}

}
