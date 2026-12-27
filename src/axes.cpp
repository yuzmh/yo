/* Questions about axes and positions.
   SPDX-License-Identifier: MIT  */

#include "llvm/ADT/SetVector.h"
#include "mlir/IR/Matchers.h"

#include "ir.h"

using namespace mlir;

namespace yo {

using Found = llvm::SmallSetVector<Operation *, 4>;

/* Return the axes of V.  MEMO has the answers for shared parts.  */
static Found findaxes(Value v, llvm::DenseMap<Value, Found> &memo)
{
    Operation *op = v.getDefiningOp();
    Found all;

    if (!op || isa<ShapedType>(v.getType()))
        return all;

    if (isa<AxisOp>(op)) {
        all.insert(op);
        return all;
    }

    if (auto it = memo.find(v); it != memo.end())
        return it->second;

    for (Value operand : op->getOperands()) {
        Found part = findaxes(operand, memo);
        all.insert(part.begin(), part.end());
    }

    if (auto reduce = dyn_cast<ReduceOp>(op)) {
        for (Value axis : reduce.getAxes())
            all.remove(axis.getDefiningOp());
    }

    return memo[v] = all;
}

Axes axesof(Value v)
{
    llvm::DenseMap<Value, Found> memo;
    Axes axes;

    for (Operation *op : findaxes(v, memo))
        axes.push_back(cast<AxisOp>(op));

    llvm::sort(axes, [](AxisOp a, AxisOp b) { return a.getId() < b.getId(); });

    return axes;
}

/* Return the number V, if it is a constant.  */
static std::optional<int64_t> numberof(Value v)
{
    IntegerAttr number;
    if (!matchPattern(v, m_Constant(&number)))
        return std::nullopt;

    return number.getValue().getSExtValue();
}

std::optional<Span> spanof(Value v)
{
    if (auto number = numberof(v))
        return Span{*number, *number};

    Operation *op = v.getDefiningOp();
    if (!op)
        return std::nullopt;

    if (auto axis = dyn_cast<AxisOp>(op))
        return Span{0, int64_t(axis.getSize()) - 1};

    if (!isa<AddOp, SubOp, MulOp>(op))
        return std::nullopt;

    auto a = spanof(op->getOperand(0));
    auto b = spanof(op->getOperand(1));
    if (!a || !b)
        return std::nullopt;

    if (isa<AddOp>(op))
        return Span{a->lo + b->lo, a->hi + b->hi};
    if (isa<SubOp>(op))
        return Span{a->lo - b->hi, a->hi - b->lo};

    auto ends = {a->lo * b->lo, a->lo * b->hi, a->hi * b->lo, a->hi * b->hi};

    return Span{std::min(ends), std::max(ends)};
}

std::optional<Spot> spotof(Value v)
{
    if (auto number = numberof(v))
        return Spot{nullptr, *number};
    if (auto axis = v.getDefiningOp<AxisOp>())
        return Spot{axis, 0};

    Operation *op = v.getDefiningOp();
    if (!op || !isa<AddOp, SubOp>(op))
        return std::nullopt;

    auto a = spotof(op->getOperand(0));
    auto b = spotof(op->getOperand(1));
    if (!a || !b)
        return std::nullopt;

    if (isa<SubOp>(op)) {
        if (b->axis)
            return std::nullopt;
        return Spot{a->axis, a->shift - b->shift};
    }

    if (a->axis && b->axis)
        return std::nullopt;

    return Spot{a->axis ? a->axis : b->axis, a->shift + b->shift};
}

bool isdistinct(ValueRange indices)
{
    llvm::SmallPtrSet<Operation *, 8> seen;

    return llvm::all_of(indices, [&](Value v) {
        auto spot = spotof(v);
        return spot && (!spot->axis || seen.insert(spot->axis).second);
    });
}

/* Add the cycles of V to COUNT.  Return false once they are too many.  */
static bool counted(Value v, int &count)
{
    /* About what a store and a load from the second cache take.  */
    constexpr int most = 8;

    Operation *op = v.getDefiningOp();
    if (!op || isa<AxisOp, ConstOp>(op))
        return true;

    if (auto each = dyn_cast<Elementwise>(op))
        count += each.cost();
    else if (isa<LoadOp>(op))
        count += 1;
    else
        return false;

    if (count > most)
        return false;

    return llvm::all_of(op->getOperands(), [&](Value operand) {
        return isa<ShapedType>(operand.getType()) || counted(operand, count);
    });
}

bool ischeap(Value v)
{
    int count = 0;

    return counted(v, count);
}

} // namespace yo
