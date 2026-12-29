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

typedef llvm::SmallMapVector<Operation *, int64_t, 4> factors_t;

/* Add V * FACTOR to the sum of the axes with FACTORS and of SHIFT.  Return
   false if it has another form.  */
static bool
add_factors (Value v, int64_t factor, factors_t &factors, int64_t &shift)
{
    if (auto number = getConstantIntValue (v))
    {
        shift += *number * factor;

        return true;
    }

    Operation *op = v.getDefiningOp ();

    if (!op)
        return false;

    if (isa<AxisOp> (op))
    {
        factors[op] += factor;

        return true;
    }

    auto add = [&] (unsigned i, int64_t times)
    {
        return add_factors (op->getOperand (i), factor * times, factors, shift);
    };

    if (isa<AddOp> (op))
        return add (0, 1) && add (1, 1);

    if (isa<SubOp> (op))
        return add (0, 1) && add (1, -1);

    if (!isa<MulOp> (op))
        return false;

    for (unsigned i : { 0, 1 })
        if (auto times = getConstantIntValue (op->getOperand (i)))
            return add (1 - i, *times);

    return false;
}

std::optional<spot_t>
get_spot (Value v)
{
    factors_t factors;
    spot_t spot = { {}, 0 };

    if (!add_factors (v, 1, factors, spot.shift))
        return std::nullopt;

    auto all = llvm::to_vector (factors);

    /* An axis of one element never moves.  */
    auto get_size = [] (Operation *op)
    {
        return int64_t (cast<AxisOp> (op).getSize ());
    };

    llvm::stable_sort (all,
                       [&] (auto &a, auto &b)
                       {
                           bool x = get_size (a.first) == 1;
                           bool y = get_size (b.first) == 1;

                           return x != y ? x : !x && a.second > b.second;
                       });

    int64_t step = 1;

    for (auto [axis, factor] : llvm::reverse (all))
    {
        int64_t size = get_size (axis);

        if (size == 1)
            break;

        /* The length of a dimension has no form with a dynamic factor.  */
        if (factor != step || (yo_isdyn (size) && all.size () > 1))
            return std::nullopt;

        step = yo_isdyn (size) ? step : step * size;
    }

    for (auto [axis, factor] : all)
        spot.axes.push_back (cast<AxisOp> (axis));

    return spot;
}

bool
is_distinct (ValueRange indices)
{
    llvm::SmallPtrSet<Operation *, 8> seen;

    return llvm::all_of (indices,
                         [&] (Value v)
                         {
                             auto spot = get_spot (v);

                             return spot
                                    && llvm::all_of (
                                        spot->axes, [&] (AxisOp axis)
                                        { return seen.insert (axis).second; });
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
