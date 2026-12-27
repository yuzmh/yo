//===- Canonicalize.cpp - Folds and rewrites ------------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// These rules hold for all types and before any decision about loops. Rules
// about bits of plain integers are left to arith and to LLVM, which have them
// already.
//
//===----------------------------------------------------------------------===//

#include "yopi/IR/YopiDialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;

namespace yopi {

// Constants.

/// Return the only element of the constant \p A, or null.
static Attribute single(Attribute A)
{
    if (auto All = dyn_cast_or_null<SplatElementsAttr>(A))
        return All.getSplatValue<Attribute>();

    return A;
}

/// Return whether the constant A is the integer or float \p X everywhere.
static bool isNumber(Attribute A, int64_t X)
{
    A = single(A);

    if (auto Integer = dyn_cast_or_null<IntegerAttr>(A)) {
        APInt Bits = Integer.getValue();
        return Bits == APInt(64, uint64_t(X), true).sextOrTrunc(Bits.getBitWidth());
    }

    if (auto Real = dyn_cast_or_null<FloatAttr>(A))
        return Real.getValue().isExactlyValue(double(X));

    return false;
}

/// Return the constant \p X with the type \p Ty, which has integers.
static Attribute getNumberAs(Type Ty, int64_t X)
{
    Type Element = getElementTypeOrSelf(Ty);
    unsigned Bits =
        isa<IndexType>(Element) ? 64 : Element.getIntOrFloatBitWidth();
    auto One = IntegerAttr::get(
        Element, APInt(64, uint64_t(X), true).sextOrTrunc(Bits));

    if (auto Shaped = dyn_cast<ShapedType>(Ty))
        return DenseElementsAttr::get(Shaped, Attribute(One));

    return One;
}

/// Return \p Fn of two integer constants, or null if A or \p B is something
/// else.
static Attribute foldIntegers(Attribute A, Attribute B,
                          function_ref<APInt(const APInt &, const APInt &)> Fn)
{
    auto X = dyn_cast_or_null<IntegerAttr>(A);
    auto Y = dyn_cast_or_null<IntegerAttr>(B);

    if (!X || !Y)
        return {};

    return IntegerAttr::get(X.getType(), Fn(X.getValue(), Y.getValue()));
}

static bool isInteger(Type T)
{
    return !isa<FloatType>(getElementTypeOrSelf(T));
}

/// Return \p V if the operation that it replaces has the same type.
static OpFoldResult foldIfSameType(Value V, Type Want)
{
    return V.getType() == Want ? OpFoldResult(V) : OpFoldResult();
}

OpFoldResult ConstOp::fold(FoldAdaptor)
{
    return getValue();
}

// Arithmetic. Operands that are constants are on the right of commutative
// operations. Adding 0.0 is not in the list, as it changes -0.0.

OpFoldResult AddOp::fold(FoldAdaptor In)
{
    if (isInteger(getType()) && isNumber(In.getB(), 0))
        return foldIfSameType(getA(), getType());

    return foldIntegers(In.getA(), In.getB(),
                    [](const APInt &A, const APInt &B) { return A + B; });
}

OpFoldResult SubOp::fold(FoldAdaptor In)
{
    if (isInteger(getType()) && getA() == getB())
        return getNumberAs(getType(), 0);
    if (isInteger(getType()) && isNumber(In.getB(), 0))
        return foldIfSameType(getA(), getType());

    return foldIntegers(In.getA(), In.getB(),
                    [](const APInt &A, const APInt &B) { return A - B; });
}

OpFoldResult MulOp::fold(FoldAdaptor In)
{
    if (isNumber(In.getB(), 1))
        return foldIfSameType(getA(), getType());
    if (isInteger(getType()) && isNumber(In.getB(), 0))
        return getNumberAs(getType(), 0);

    return foldIntegers(In.getA(), In.getB(),
                    [](const APInt &A, const APInt &B) { return A * B; });
}

OpFoldResult DivOp::fold(FoldAdaptor In)
{
    return isNumber(In.getB(), 1) ? foldIfSameType(getA(), getType()) : OpFoldResult();
}

OpFoldResult MinOp::fold(FoldAdaptor)
{
    return getA() == getB() ? getA() : Value();
}

OpFoldResult MaxOp::fold(FoldAdaptor)
{
    return getA() == getB() ? getA() : Value();
}

OpFoldResult AndOp::fold(FoldAdaptor In)
{
    if (getA() == getB() || isNumber(In.getB(), -1))
        return foldIfSameType(getA(), getType());
    if (isNumber(In.getB(), 0))
        return getNumberAs(getType(), 0);

    return foldIntegers(In.getA(), In.getB(),
                    [](const APInt &A, const APInt &B) { return A & B; });
}

OpFoldResult OrOp::fold(FoldAdaptor In)
{
    if (getA() == getB() || isNumber(In.getB(), 0))
        return foldIfSameType(getA(), getType());
    if (isNumber(In.getB(), -1))
        return getNumberAs(getType(), -1);

    return foldIntegers(In.getA(), In.getB(),
                    [](const APInt &A, const APInt &B) { return A | B; });
}

OpFoldResult XorOp::fold(FoldAdaptor In)
{
    if (getA() == getB())
        return getNumberAs(getType(), 0);
    if (isNumber(In.getB(), 0))
        return foldIfSameType(getA(), getType());

    return foldIntegers(In.getA(), In.getB(),
                    [](const APInt &A, const APInt &B) { return A ^ B; });
}

OpFoldResult ShlOp::fold(FoldAdaptor In)
{
    return isNumber(In.getB(), 0) ? foldIfSameType(getA(), getType()) : OpFoldResult();
}

OpFoldResult ShrOp::fold(FoldAdaptor In)
{
    return isNumber(In.getB(), 0) ? foldIfSameType(getA(), getType()) : OpFoldResult();
}

OpFoldResult NegOp::fold(FoldAdaptor)
{
    auto Inner = getA().getDefiningOp<NegOp>();

    return Inner ? Inner.getA() : Value();
}

OpFoldResult NotOp::fold(FoldAdaptor)
{
    auto Inner = getA().getDefiningOp<NotOp>();

    return Inner ? Inner.getA() : Value();
}

OpFoldResult SelectOp::fold(FoldAdaptor In)
{
    if (getA() == getB() || isNumber(In.getCond(), 1))
        return getA();
    if (isNumber(In.getCond(), 0))
        return getB();

    return {};
}

/// Return whether \p To has each number of the integer type \p From.
static bool widens(Type From, Type To)
{
    auto A = dyn_cast<IntegerType>(getElementTypeOrSelf(From));
    auto B = dyn_cast<IntegerType>(getElementTypeOrSelf(To));

    if (!A || !B)
        return false;
    if (A.isUnsigned() && B.isSigned())
        return B.getWidth() > A.getWidth();

    return A.isUnsigned() == B.isUnsigned() && B.getWidth() >= A.getWidth();
}

OpFoldResult CastOp::fold(FoldAdaptor In)
{
    if (getA().getType() == getType())
        return getA();

    // Without a loss in the middle, the first type does not matter.
    auto Inner = getA().getDefiningOp<CastOp>();
    if (Inner && widens(Inner.getA().getType(), getA().getType())) {
        setOperand(Inner.getA());
        return getResult();
    }

    // A constant takes the new type.
    auto Number = dyn_cast_or_null<IntegerAttr>(In.getA());
    if (!Number || isa<FloatType>(getType()))
        return {};

    unsigned Bits =
        isa<IndexType>(getType()) ? 64 : getType().getIntOrFloatBitWidth();
    bool NoSign = Number.getType().isUnsignedInteger();
    APInt Val = NoSign ? Number.getValue().zextOrTrunc(Bits)
                         : Number.getValue().sextOrTrunc(Bits);

    return IntegerAttr::get(getType(), Val);
}

OpFoldResult BitsOp::fold(FoldAdaptor)
{
    if (getA().getType() == getType())
        return getA();

    if (auto Inner = getA().getDefiningOp<BitsOp>()) {
        setOperand(Inner.getA());
        return getResult();
    }

    return {};
}

namespace {

/// Return \p V with the axes \p From replaced by the values \p To. \p V has no
/// reductions, so that there are no axes that belong to a part of it.
Value replaceaxes(RewriterBase &B, Value V, ValueRange From, ValueRange To,
                  llvm::DenseMap<Value, Value> &Done)
{
    if (Value Old = Done.lookup(V))
        return Old;

    for (auto [Axis, By] : llvm::zip(From, To)) {
        if (Axis == V)
            return By;
    }

    Operation *Op = V.getDefiningOp();
    if (!Op || Op->getNumOperands() == 0 || isa<ShapedType>(V.getType()))
        return V;

    IRMapping Map;
    for (Value Operand : Op->getOperands())
        Map.map(Operand, replaceaxes(B, Operand, From, To, Done));

    return Done[V] = B.clone(*Op, Map)->getResult(0);
}

/// An element of a cheap tensor is computed where it is needed.
struct InlineBind : OpRewritePattern<LoadOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(LoadOp Load, PatternRewriter &B) const final
    {
        auto Bind = Load.getSource().getDefiningOp<BindOp>();
        if (!Bind || !isCheap(Bind.getValue()))
            return failure();

        llvm::DenseMap<Value, Value> Done;
        B.replaceOp(Load, replaceaxes(B, Bind.getValue(), Bind.getAxes(),
                                      Load.getIndices(), Done));

        return success();
    }
};

/// An element of a tensor with equal elements is a number.
struct FoldSplat : OpRewritePattern<LoadOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(LoadOp Load, PatternRewriter &B) const final
    {
        SplatElementsAttr All;
        if (!matchPattern(Load.getSource(), m_Constant(&All)))
            return failure();

        B.replaceOpWithNewOp<ConstOp>(
            Load, cast<TypedAttr>(All.getSplatValue<Attribute>()));

        return success();
    }
};

/// What was just stored does not have to be loaded.
struct ForwardStore : OpRewritePattern<LoadOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(LoadOp Load, PatternRewriter &B) const final
    {
        auto Store = Load.getSource().getDefiningOp<StoreOp>();
        if (!Store || Store.getIndices() != Load.getIndices())
            return failure();

        B.replaceOp(Load, Store.getValue());

        return success();
    }
};

/// An operation on whole tensors becomes the tensor of its elements.
struct LowerWhole : OpInterfaceRewritePattern<Elementwise> {
    uint64_t &NextId;

    LowerWhole(MLIRContext *C, uint64_t &NextId)
        : OpInterfaceRewritePattern(C), NextId(NextId)
    {
    }

    LogicalResult matchAndRewrite(Elementwise Op,
                                  PatternRewriter &B) const final
    {
        auto Ty = dyn_cast<RankedTensorType>(Op->getResultTypes()[0]);
        if (!Ty)
            return failure();

        Location Loc = Op->getLoc();
        SmallVector<Value> Axes, Operands;

        for (int64_t N : Ty.getShape())
            Axes.push_back(AxisOp::create(B, Loc, NextId++, uint64_t(N)));

        for (Value V : Op->getOperands()) {
            if (isa<ShapedType>(V.getType()))
                V = LoadOp::create(B, Loc, V, Axes);
            Operands.push_back(V);
        }

        OperationState State(Loc, Op->getName(), Operands,
                             Ty.getElementType(), Op->getAttrs());
        Value Element = B.create(State)->getResult(0);
        B.replaceOpWithNewOp<BindOp>(Op, Ty, Element, Axes);

        return success();
    }
};

} // namespace

void LoadOp::getCanonicalizationPatterns(RewritePatternSet &Set,
                                         MLIRContext *Context)
{
    Set.add<InlineBind, FoldSplat, ForwardStore>(Context);
}

void populateWholeTensorPatterns(RewritePatternSet &Set, uint64_t &NextId)
{
    Set.add<LowerWhole>(Set.getContext(), NextId);
}

} // namespace yopi
