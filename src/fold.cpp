/* Simplification of the dialect of YoPi.
   SPDX-License-Identifier: MIT

   These rules hold for all types and before any decision about loops.  Rules
   about bits of plain integers are left to arith and to LLVM, which have them
   already.  */

#include "ir.h"

#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;

namespace yo {

/* Constants.  */

/* Return the only element of the constant A, or null.  */
static Attribute single(Attribute a)
{
    if (auto all = dyn_cast_or_null<SplatElementsAttr>(a))
        return all.getSplatValue<Attribute>();

    return a;
}

/* Return whether the constant A is the integer or float X everywhere.  */
static bool isnumber(Attribute a, int64_t x)
{
    a = single(a);

    if (auto integer = dyn_cast_or_null<IntegerAttr>(a)) {
        APInt bits = integer.getValue();
        return bits == APInt(64, uint64_t(x), true).sextOrTrunc(bits.getBitWidth());
    }

    if (auto real = dyn_cast_or_null<FloatAttr>(a))
        return real.getValue().isExactlyValue(double(x));

    return false;
}

/* Return the constant X with the type TYPE, which has integers.  */
static Attribute numberas(Type type, int64_t x)
{
    Type element = getElementTypeOrSelf(type);
    unsigned bits =
        isa<IndexType>(element) ? 64 : element.getIntOrFloatBitWidth();
    auto one = IntegerAttr::get(
        element, APInt(64, uint64_t(x), true).sextOrTrunc(bits));

    if (auto shaped = dyn_cast<ShapedType>(type))
        return DenseElementsAttr::get(shaped, Attribute(one));

    return one;
}

/* Return FN of two integer constants, or null if A or B is something else.  */
static Attribute foldints(Attribute a, Attribute b,
                          function_ref<APInt(const APInt &, const APInt &)> fn)
{
    auto x = dyn_cast_or_null<IntegerAttr>(a);
    auto y = dyn_cast_or_null<IntegerAttr>(b);

    if (!x || !y)
        return {};

    return IntegerAttr::get(x.getType(), fn(x.getValue(), y.getValue()));
}

static bool isint(Type t)
{
    return !isa<FloatType>(getElementTypeOrSelf(t));
}

/* Return V if the operation that it replaces has the same type.  */
static OpFoldResult same(Value v, Type want)
{
    return v.getType() == want ? OpFoldResult(v) : OpFoldResult();
}

OpFoldResult ConstOp::fold(FoldAdaptor)
{
    return getValue();
}

/* Arithmetic.  Operands that are constants are on the right of commutative
   operations.  Adding 0.0 is not in the list, as it changes -0.0.  */

OpFoldResult AddOp::fold(FoldAdaptor in)
{
    if (isint(getType()) && isnumber(in.getB(), 0))
        return same(getA(), getType());

    return foldints(in.getA(), in.getB(),
                    [](const APInt &a, const APInt &b) { return a + b; });
}

OpFoldResult SubOp::fold(FoldAdaptor in)
{
    if (isint(getType()) && getA() == getB())
        return numberas(getType(), 0);
    if (isint(getType()) && isnumber(in.getB(), 0))
        return same(getA(), getType());

    return foldints(in.getA(), in.getB(),
                    [](const APInt &a, const APInt &b) { return a - b; });
}

OpFoldResult MulOp::fold(FoldAdaptor in)
{
    if (isnumber(in.getB(), 1))
        return same(getA(), getType());
    if (isint(getType()) && isnumber(in.getB(), 0))
        return numberas(getType(), 0);

    return foldints(in.getA(), in.getB(),
                    [](const APInt &a, const APInt &b) { return a * b; });
}

OpFoldResult DivOp::fold(FoldAdaptor in)
{
    return isnumber(in.getB(), 1) ? same(getA(), getType()) : OpFoldResult();
}

OpFoldResult MinOp::fold(FoldAdaptor)
{
    return getA() == getB() ? getA() : Value();
}

OpFoldResult MaxOp::fold(FoldAdaptor)
{
    return getA() == getB() ? getA() : Value();
}

OpFoldResult AndOp::fold(FoldAdaptor in)
{
    if (getA() == getB() || isnumber(in.getB(), -1))
        return same(getA(), getType());
    if (isnumber(in.getB(), 0))
        return numberas(getType(), 0);

    return foldints(in.getA(), in.getB(),
                    [](const APInt &a, const APInt &b) { return a & b; });
}

OpFoldResult OrOp::fold(FoldAdaptor in)
{
    if (getA() == getB() || isnumber(in.getB(), 0))
        return same(getA(), getType());
    if (isnumber(in.getB(), -1))
        return numberas(getType(), -1);

    return foldints(in.getA(), in.getB(),
                    [](const APInt &a, const APInt &b) { return a | b; });
}

OpFoldResult XorOp::fold(FoldAdaptor in)
{
    if (getA() == getB())
        return numberas(getType(), 0);
    if (isnumber(in.getB(), 0))
        return same(getA(), getType());

    return foldints(in.getA(), in.getB(),
                    [](const APInt &a, const APInt &b) { return a ^ b; });
}

OpFoldResult ShlOp::fold(FoldAdaptor in)
{
    return isnumber(in.getB(), 0) ? same(getA(), getType()) : OpFoldResult();
}

OpFoldResult ShrOp::fold(FoldAdaptor in)
{
    return isnumber(in.getB(), 0) ? same(getA(), getType()) : OpFoldResult();
}

OpFoldResult NegOp::fold(FoldAdaptor)
{
    auto inner = getA().getDefiningOp<NegOp>();

    return inner ? inner.getA() : Value();
}

OpFoldResult NotOp::fold(FoldAdaptor)
{
    auto inner = getA().getDefiningOp<NotOp>();

    return inner ? inner.getA() : Value();
}

OpFoldResult SelectOp::fold(FoldAdaptor in)
{
    if (getA() == getB() || isnumber(in.getCond(), 1))
        return getA();
    if (isnumber(in.getCond(), 0))
        return getB();

    return {};
}

/* Return whether TO has each number of the integer type FROM.  */
static bool widens(Type from, Type to)
{
    auto a = dyn_cast<IntegerType>(getElementTypeOrSelf(from));
    auto b = dyn_cast<IntegerType>(getElementTypeOrSelf(to));

    if (!a || !b)
        return false;
    if (a.isUnsigned() && b.isSigned())
        return b.getWidth() > a.getWidth();

    return a.isUnsigned() == b.isUnsigned() && b.getWidth() >= a.getWidth();
}

OpFoldResult CastOp::fold(FoldAdaptor in)
{
    if (getA().getType() == getType())
        return getA();

    /* Without a loss in the middle, the first type does not matter.  */
    auto inner = getA().getDefiningOp<CastOp>();
    if (inner && widens(inner.getA().getType(), getA().getType())) {
        setOperand(inner.getA());
        return getResult();
    }

    /* A constant takes the new type.  */
    auto number = dyn_cast_or_null<IntegerAttr>(in.getA());
    if (!number || isa<FloatType>(getType()))
        return {};

    unsigned bits =
        isa<IndexType>(getType()) ? 64 : getType().getIntOrFloatBitWidth();
    bool nosign = number.getType().isUnsignedInteger();
    APInt value = nosign ? number.getValue().zextOrTrunc(bits)
                         : number.getValue().sextOrTrunc(bits);

    return IntegerAttr::get(getType(), value);
}

OpFoldResult BitsOp::fold(FoldAdaptor)
{
    if (getA().getType() == getType())
        return getA();

    if (auto inner = getA().getDefiningOp<BitsOp>()) {
        setOperand(inner.getA());
        return getResult();
    }

    return {};
}

namespace {

/* Return V with the axes FROM replaced by the values TO.  V has no
   reductions, so that there are no axes that belong to a part of it.  */
Value replaceaxes(RewriterBase &b, Value v, ValueRange from, ValueRange to,
                  llvm::DenseMap<Value, Value> &done)
{
    if (Value old = done.lookup(v))
        return old;

    for (auto [axis, by] : llvm::zip(from, to)) {
        if (axis == v)
            return by;
    }

    Operation *op = v.getDefiningOp();
    if (!op || op->getNumOperands() == 0 || isa<ShapedType>(v.getType()))
        return v;

    IRMapping map;
    for (Value operand : op->getOperands())
        map.map(operand, replaceaxes(b, operand, from, to, done));

    return done[v] = b.clone(*op, map)->getResult(0);
}

/* An element of a cheap tensor is computed where it is needed.  */
struct Inline : OpRewritePattern<LoadOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(LoadOp load, PatternRewriter &b) const final
    {
        auto bind = load.getSource().getDefiningOp<BindOp>();
        if (!bind || !ischeap(bind.getValue()))
            return failure();

        llvm::DenseMap<Value, Value> done;
        b.replaceOp(load, replaceaxes(b, bind.getValue(), bind.getAxes(),
                                      load.getIndices(), done));

        return success();
    }
};

/* An element of a tensor with equal elements is a number.  */
struct Splat : OpRewritePattern<LoadOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(LoadOp load, PatternRewriter &b) const final
    {
        SplatElementsAttr all;
        if (!matchPattern(load.getSource(), m_Constant(&all)))
            return failure();

        b.replaceOpWithNewOp<ConstOp>(
            load, cast<TypedAttr>(all.getSplatValue<Attribute>()));

        return success();
    }
};

/* What was just stored does not have to be loaded.  */
struct Forward : OpRewritePattern<LoadOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(LoadOp load, PatternRewriter &b) const final
    {
        auto store = load.getSource().getDefiningOp<StoreOp>();
        if (!store || store.getIndices() != load.getIndices())
            return failure();

        b.replaceOp(load, store.getValue());

        return success();
    }
};

/* An operation on whole tensors becomes the tensor of its elements.  */
struct Whole : OpInterfaceRewritePattern<Elementwise> {
    uint64_t &nextid;

    Whole(MLIRContext *c, uint64_t &nextid)
        : OpInterfaceRewritePattern(c), nextid(nextid)
    {
    }

    LogicalResult matchAndRewrite(Elementwise op,
                                  PatternRewriter &b) const final
    {
        auto type = dyn_cast<RankedTensorType>(op->getResultTypes()[0]);
        if (!type)
            return failure();

        Location loc = op->getLoc();
        SmallVector<Value> axes, operands;

        for (int64_t n : type.getShape())
            axes.push_back(AxisOp::create(b, loc, nextid++, uint64_t(n)));

        for (Value v : op->getOperands()) {
            if (isa<ShapedType>(v.getType()))
                v = LoadOp::create(b, loc, v, axes);
            operands.push_back(v);
        }

        OperationState state(loc, op->getName(), operands,
                             type.getElementType(), op->getAttrs());
        Value element = b.create(state)->getResult(0);
        b.replaceOpWithNewOp<BindOp>(op, type, element, axes);

        return success();
    }
};

} // namespace

void LoadOp::getCanonicalizationPatterns(RewritePatternSet &set,
                                         MLIRContext *context)
{
    set.add<Inline, Splat, Forward>(context);
}

void addwhole(RewritePatternSet &set, uint64_t &nextid)
{
    set.add<Whole>(set.getContext(), nextid);
}

} // namespace yo
