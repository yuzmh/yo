/* fold.cc - Folds and rewrites.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   These are the rules that help to find out about axes and positions.  Those
   about numbers are left to arith and to LLVM, which have them already.  */

#include "ir/ir.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace yo
{

/* A constant is its number.  */
OpFoldResult
ConstOp::fold (FoldAdaptor)
{
    return getValue ();
}

/* A copy is only needed while the kernel grows.  */
OpFoldResult
CopyOp::fold (FoldAdaptor)
{
    return getSource ();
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

/* Remove a cast to the same type, and one before it that loses nothing.  */
OpFoldResult
CastOp::fold (FoldAdaptor)
{
    if (getA ().getType () == getType ())
        return getA ();

    auto inner = getA ().getDefiningOp<CastOp> ();

    if (!inner || !widens (inner.getA ().getType (), getA ().getType ()))
        return {};

    setOperand (inner.getA ());

    return getResult ();
}

/* Return V with the axes that DONE has replaced by the values there.  V has no
   reductions, so that there are no axes that belong to a part of it.  */
static Value
replace_axes (RewriterBase &b, Value v, IRMapping &done)
{
    if (Value old = done.lookupOrNull (v))
        return old;

    Operation *op = v.getDefiningOp ();

    if (!op || !op->getNumOperands () || isa<ShapedType> (v.getType ()))
        return v;

    for (Value operand : op->getOperands ())
        done.map (operand, replace_axes (b, operand, done));

    return b.clone (*op, done)->getResult (0);
}

/* An element of a cheap tensor is computed where it is needed.  */
static LogicalResult
inline_bind (LoadOp load, PatternRewriter &b)
{
    auto bind = load.getSource ().getDefiningOp<BindOp> ();

    if (!bind || !is_cheap (bind.getValue ()))
        return failure ();

    IRMapping done;

    done.map (bind.getAxes (), load.getIndices ());
    b.replaceOp (load, replace_axes (b, bind.getValue (), done));

    return success ();
}

/* An element of a tensor with equal elements is a number.  */
static LogicalResult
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
static LogicalResult
forward_store (LoadOp load, PatternRewriter &b)
{
    auto store = load.getSource ().getDefiningOp<StoreOp> ();

    if (!store || store.getIndices () != load.getIndices ())
        return failure ();

    b.replaceOp (load, store.getValue ());

    return success ();
}

LogicalResult
split_tensors (ModuleOp mod)
{
    IRRewriter b (mod.getContext ());
    uint64_t next = 0;

    mod.walk ([&] (AxisOp axis) { next = std::max (next, axis.getId () + 1); });

    mod.walk (
        [&] (Elementwise op)
        {
            auto ty = dyn_cast<RankedTensorType> (op->getResultTypes ()[0]);

            if (!ty)
                return;

            Location loc = op->getLoc ();
            SmallVector<Value> axes, in;

            b.setInsertionPoint (op);

            for (int64_t n : get_lengths (ty))
                axes.push_back (AxisOp::create (b, loc, next++, uint64_t (n)));

            for (Value v : op->getOperands ())
            {
                if (isa<ShapedType> (v.getType ()))
                    v = LoadOp::create (b, loc, v, axes);

                in.push_back (v);
            }

            OperationState state (loc, op->getName (), in,
                                  ty.getElementType ());

            Value element = b.create (state)->getResult (0);

            b.replaceOpWithNewOp<BindOp> (op, ty, element, axes);
        });

    RewritePatternSet set (mod.getContext ());

    set.add (inline_bind).add (fold_splat).add (forward_store);

    return applyPatternsGreedily (mod, std::move (set));
}

}
