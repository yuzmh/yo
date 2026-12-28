/* axes.cc - Axes and positions of values.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "ir/ir.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/IR/Matchers.h"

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

using axis_set = llvm::SmallSetVector<Operation *, 4>;

/* Return the axes of V.  MEMO has the answers for shared parts.  */
static axis_set
find_axes (Value v, llvm::DenseMap<Value, axis_set> &memo)
{
    Operation *op = v.getDefiningOp ();
    axis_set all;

    if (!op || isa<ShapedType> (v.getType ()))
        return all;

    if (isa<AxisOp> (op))
    {
        all.insert (op);

        return all;
    }

    if (auto it = memo.find (v); it != memo.end ())
        return it->second;

    for (Value operand : op->getOperands ())
    {
        axis_set part = find_axes (operand, memo);

        all.insert (part.begin (), part.end ());
    }

    if (auto reduce = dyn_cast<ReduceOp> (op))
    {
        for (Value axis : reduce.getAxes ())
            all.remove (axis.getDefiningOp ());
    }

    return memo[v] = all;
}

axis_list
get_axes (Value v)
{
    llvm::DenseMap<Value, axis_set> memo;
    axis_list axes;

    for (Operation *op : find_axes (v, memo))
        axes.push_back (cast<AxisOp> (op));

    llvm::sort (axes,
                [] (AxisOp a, AxisOp b) { return a.getId () < b.getId (); });

    return axes;
}

/* Return the number V, if it is a constant.  */
static std::optional<int64_t>
get_number_of (Value v)
{
    IntegerAttr number;

    if (!matchPattern (v, m_Constant (&number)))
        return std::nullopt;

    return number.getValue ().getSExtValue ();
}

std::optional<index_range>
get_index_range (Value v)
{
    if (auto number = get_number_of (v))
        return index_range{ *number, *number };

    Operation *op = v.getDefiningOp ();

    if (!op)
        return std::nullopt;

    if (auto axis = dyn_cast<AxisOp> (op))
        return index_range{ 0, int64_t (axis.getSize ()) - 1 };

    if (!isa<AddOp, SubOp, MulOp> (op))
        return std::nullopt;

    auto a = get_index_range (op->getOperand (0));
    auto b = get_index_range (op->getOperand (1));

    if (!a || !b)
        return std::nullopt;

    /* Only a dynamic length plus a constant has a form.  */
    bool x = yo_isdyn (a->hi), y = yo_isdyn (b->hi);

    if ((x && y) || (x && isa<MulOp> (op)) || (y && !isa<AddOp> (op)))
        return std::nullopt;

    if (isa<AddOp> (op))
        return index_range{ a->lo + b->lo, a->hi + b->hi };

    if (isa<SubOp> (op))
        return index_range{ a->lo - b->hi, a->hi - b->lo };

    auto ends = { a->lo * b->lo, a->lo * b->hi, a->hi * b->lo, a->hi * b->hi };

    return index_range{ std::min (ends), std::max (ends) };
}

std::optional<axis_offset>
get_axis_offset (Value v)
{
    if (auto number = get_number_of (v))
        return axis_offset{ nullptr, *number };

    if (auto axis = v.getDefiningOp<AxisOp> ())
        return axis_offset{ axis, 0 };

    Operation *op = v.getDefiningOp ();

    if (!op || !isa<AddOp, SubOp> (op))
        return std::nullopt;

    auto a = get_axis_offset (op->getOperand (0));
    auto b = get_axis_offset (op->getOperand (1));

    if (!a || !b)
        return std::nullopt;

    if (isa<SubOp> (op))
    {
        if (b->axis)
            return std::nullopt;

        return axis_offset{ a->axis, a->shift - b->shift };
    }

    if (a->axis && b->axis)
        return std::nullopt;

    return axis_offset{ a->axis ? a->axis : b->axis, a->shift + b->shift };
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
counted (Value v, int &count)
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
                                    || counted (operand, count);
                         });
}

bool
is_cheap (Value v)
{
    int count = 0;

    return counted (v, count);
}

}
