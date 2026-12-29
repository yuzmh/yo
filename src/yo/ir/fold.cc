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

/* Return V with the axes that DONE has replaced by the values there.  If V has
   reductions, nothing else may use it, as their axes stay the same.  */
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

/* Return whether LOAD is all that a tensor has, and its source is not used
   again.  Then it only moves elements, each at most once.  */
static bool
is_move (LoadOp load)
{
    if (!load->hasOneUse () || !load.getSource ().hasOneUse ())
        return false;

    auto to = dyn_cast<BindOp> (*load->user_begin ());

    return to && is_distinct (load.getIndices ())
           && get_axes (load).size () == to.getAxes ().size ();
}

/* An element of a cheap tensor is computed where it is needed, and one that
   only moves is computed in its last place.  */
static LogicalResult
inline_bind (LoadOp load, PatternRewriter &b)
{
    auto bind = load.getSource ().getDefiningOp<BindOp> ();

    if (!bind || (!is_cheap (bind.getValue ()) && !is_move (load)))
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

/* Return whether an update depends on the number V.  It happens once for each
   index of its axes, even if these change nothing else.  */
static bool
has_update (Value v)
{
    SmallVector<Value> open = { v };
    llvm::SmallPtrSet<Operation *, 16> seen;

    while (!open.empty ())
        for (Operation *op : open.pop_back_val ().getUsers ())
        {
            if (isa<UpdateOp> (op))
                return true;

            if (seen.insert (op).second && op->getNumResults ()
                && !isa<ShapedType> (op->getResult (0).getType ()))
                open.push_back (op->getResult (0));
        }

    return false;
}

/* A position below N has no rest but itself, and N is not in it.  A new shape
   divides like this.  */
template <typename op_t>
static LogicalResult
fold_position (op_t op, PatternRewriter &b)
{
    if (!op.getType ().isIndex ())
        return failure ();

    auto range = get_index_range (op->getOperand (0));
    auto by = getConstantIntValue (op->getOperand (1));

    if (!range || !by || range->lo < 0 || yo_isdyn (range->hi)
        || range->hi >= *by)
        return failure ();

    if constexpr (std::is_same_v<op_t, RemOp>)
        b.replaceOp (op, op->getOperand (0));
    else if (has_update (op))
        return failure ();
    else
        b.replaceOpWithNewOp<ConstOp> (op, b.getIndexAttr (0));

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

    set.add (inline_bind)
        .add (fold_splat)
        .add (forward_store)
        .add (fold_position<DivOp>)
        .add (fold_position<RemOp>);

    return applyPatternsGreedily (mod, std::move (set));
}

}
