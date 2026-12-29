/* axes.cc - Axes and positions of values.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "ir/ir.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;

namespace yo
{

RankedTensorType
get_tensor_type (ArrayRef<int64_t> shape, Type element)
{
    if (!has_dyn (shape))
        return RankedTensorType::get (shape, element);

    auto dims = llvm::map_to_vector (
        shape,
        [] (int64_t n) { return yo_isdyn (n) ? ShapedType::kDynamic : n; });

    return RankedTensorType::get (
        dims, element, DenseI64ArrayAttr::get (element.getContext (), shape));
}

ArrayRef<int64_t>
get_lengths (Type t)
{
    auto ty = cast<RankedTensorType> (t);
    auto lengths = dyn_cast_or_null<DenseI64ArrayAttr> (ty.getEncoding ());

    return lengths ? lengths.asArrayRef () : ty.getShape ();
}

typedef llvm::SmallSetVector<Operation *, 4> axis_set_t;

/* Return the axes of V.  MEMO has the answers for shared parts.  */
static axis_set_t
find_axes (Value v, llvm::DenseMap<Value, axis_set_t> &memo)
{
    Operation *op = v.getDefiningOp ();
    axis_set_t all;

    if (!op || isa<ShapedType> (v.getType ()))
        return all;

    if (isa<AxisOp> (op))
        all.insert (op);

    if (auto it = memo.find (v); it != memo.end ())
        return it->second;

    for (Value operand : op->getOperands ())
    {
        axis_set_t part = find_axes (operand, memo);

        all.insert (part.begin (), part.end ());
    }

    if (auto reduce = dyn_cast<ReduceOp> (op))
    {
        for (Value axis : reduce.getAxes ())
            all.remove (axis.getDefiningOp ());
    }

    return memo[v] = all;
}

SmallVector<AxisOp>
get_axes (Value v)
{
    llvm::DenseMap<Value, axis_set_t> memo;
    SmallVector<AxisOp> axes;

    for (Operation *op : find_axes (v, memo))
        axes.push_back (cast<AxisOp> (op));

    llvm::sort (axes,
                [] (AxisOp a, AxisOp b) { return a.getId () < b.getId (); });

    return axes;
}

std::optional<index_range_t>
get_index_range (Value v)
{
    if (auto number = getConstantIntValue (v))
        return index_range_t{ *number, *number };

    Operation *op = v.getDefiningOp ();

    if (!op)
        return std::nullopt;

    if (auto axis = dyn_cast<AxisOp> (op))
        return index_range_t{ 0, int64_t (axis.getSize ()) - 1 };

    if (!isa<AddOp, SubOp, MulOp, DivOp, RemOp> (op))
        return std::nullopt;

    auto a = get_index_range (op->getOperand (0));
    auto b = get_index_range (op->getOperand (1));

    if (!a || !b)
        return std::nullopt;

    if (isa<DivOp, RemOp> (op))
    {
        /* Only positions that are divided by a constant.  */
        if (a->lo < 0 || b->lo < 1 || b->lo != b->hi || yo_isdyn (a->hi))
            return std::nullopt;

        if (isa<DivOp> (op))
            return index_range_t{ a->lo / b->lo, a->hi / b->lo };

        return a->hi < b->lo ? *a : index_range_t{ 0, b->lo - 1 };
    }

    /* Only a dynamic length plus a constant has a form.  */
    bool x = yo_isdyn (a->hi), y = yo_isdyn (b->hi);

    if ((x && y) || (x && isa<MulOp> (op)) || (y && !isa<AddOp> (op)))
        return std::nullopt;

    if (isa<AddOp> (op))
        return index_range_t{ a->lo + b->lo, a->hi + b->hi };

    if (isa<SubOp> (op))
        return index_range_t{ a->lo - b->hi, a->hi - b->lo };

    auto ends = { a->lo * b->lo, a->lo * b->hi, a->hi * b->lo, a->hi * b->hi };

    return index_range_t{ std::min (ends), std::max (ends) };
}

bool
is_natural (Value v)
{
    if (auto range = get_index_range (v))
        return range->lo >= 0;

    Operation *op = v.getDefiningOp ();

    /* The number of the iteration.  */
    if (!op)
        return isa<ForOp> (v.getParentBlock ()->getParentOp ());

    if (isa<SizeOp> (op))
        return true;

    auto at = [&] (unsigned i)
    {
        return is_natural (op->getOperand (i));
    };

    if (isa<MaxOp> (op))
        return at (0) || at (1);

    if (isa<SelectOp> (op))
        return at (1) && at (2);

    return isa<AddOp, MulOp, MinOp, DivOp, RemOp> (op) && at (0) && at (1);
}

std::optional<axis_offset_t>
get_axis_offset (Value v)
{
    if (auto number = getConstantIntValue (v))
        return axis_offset_t{ nullptr, *number };

    if (auto axis = v.getDefiningOp<AxisOp> ())
        return axis_offset_t{ axis, 0 };

    Operation *op = v.getDefiningOp ();

    if (!op || !isa<AddOp, SubOp> (op))
        return std::nullopt;

    auto a = get_axis_offset (op->getOperand (0));
    auto b = get_axis_offset (op->getOperand (1));

    if (!a || !b)
        return std::nullopt;

    /* There is no form for two axes, or for one that is subtracted.  */
    if (b->axis && (a->axis || isa<SubOp> (op)))
        return std::nullopt;

    if (isa<SubOp> (op))
        return axis_offset_t{ a->axis, a->shift - b->shift };

    return axis_offset_t{ a->axis ? a->axis : b->axis, a->shift + b->shift };
}

bool
is_distinct (ValueRange indices)
{
    llvm::SmallPtrSet<Operation *, 8> seen;

    return llvm::all_of (
        indices,
        [&] (Value v)
        {
            auto spot = get_axis_offset (v);

            return spot && (!spot->axis || seen.insert (spot->axis).second);
        });
}

/* Add the cycles of V to COUNT.  Return false once they are too many.  */
static bool
add_cost (Value v, int &count)
{
    /* About what a store and a load from the second cache take.  */
    constexpr int most = 8;

    Operation *op = v.getDefiningOp ();

    if (!op || isa<AxisOp, ConstOp> (op))
        return true;

    if (auto each = dyn_cast<Elementwise> (op))
        count += each.cost ();
    else if (isa<LoadOp> (op))
        count += 1;
    else
        return false;

    if (count > most)
        return false;

    return llvm::all_of (op->getOperands (),
                         [&] (Value operand)
                         {
                             return isa<ShapedType> (operand.getType ())
                                    || add_cost (operand, count);
                         });
}

bool
is_cheap (Value v)
{
    int count = 0;

    return add_cost (v, count);
}

}
