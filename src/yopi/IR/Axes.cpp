//===- Axes.cpp - Axes and positions of values ----------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SetVector.h"
#include "mlir/IR/Matchers.h"
#include "yopi/IR/YopiDialect.h"

using namespace mlir;

namespace yopi {

using AxisSet = llvm::SmallSetVector<Operation *, 4>;

/// Return the axes of \p V. \p Memo has the answers for shared parts.
static AxisSet findAxes(Value V, llvm::DenseMap<Value, AxisSet> &Memo)
{
    Operation *Op = V.getDefiningOp();
    AxisSet All;

    if (!Op || isa<ShapedType>(V.getType()))
        return All;

    if (isa<AxisOp>(Op)) {
        All.insert(Op);
        return All;
    }

    if (auto It = Memo.find(V); It != Memo.end())
        return It->second;

    for (Value Operand : Op->getOperands()) {
        AxisSet Part = findAxes(Operand, Memo);
        All.insert(Part.begin(), Part.end());
    }

    if (auto Reduce = dyn_cast<ReduceOp>(Op)) {
        for (Value Axis : Reduce.getAxes())
            All.remove(Axis.getDefiningOp());
    }

    return Memo[V] = All;
}

AxisList getAxes(Value V)
{
    llvm::DenseMap<Value, AxisSet> Memo;
    AxisList Axes;

    for (Operation *Op : findAxes(V, Memo))
        Axes.push_back(cast<AxisOp>(Op));

    llvm::sort(Axes, [](AxisOp A, AxisOp B) { return A.getId() < B.getId(); });

    return Axes;
}

/// Return the number \p V, if it is a constant.
static std::optional<int64_t> getNumberOf(Value V)
{
    IntegerAttr Number;
    if (!matchPattern(V, m_Constant(&Number)))
        return std::nullopt;

    return Number.getValue().getSExtValue();
}

std::optional<IndexRange> getIndexRange(Value V)
{
    if (auto Number = getNumberOf(V))
        return IndexRange{*Number, *Number};

    Operation *Op = V.getDefiningOp();
    if (!Op)
        return std::nullopt;

    if (auto Axis = dyn_cast<AxisOp>(Op))
        return IndexRange{0, int64_t(Axis.getSize()) - 1};

    if (!isa<AddOp, SubOp, MulOp>(Op))
        return std::nullopt;

    auto A = getIndexRange(Op->getOperand(0));
    auto B = getIndexRange(Op->getOperand(1));
    if (!A || !B)
        return std::nullopt;

    if (isa<AddOp>(Op))
        return IndexRange{A->Lo + B->Lo, A->Hi + B->Hi};
    if (isa<SubOp>(Op))
        return IndexRange{A->Lo - B->Hi, A->Hi - B->Lo};

    auto Ends = {A->Lo * B->Lo, A->Lo * B->Hi, A->Hi * B->Lo, A->Hi * B->Hi};

    return IndexRange{std::min(Ends), std::max(Ends)};
}

std::optional<AxisOffset> getAxisOffset(Value V)
{
    if (auto Number = getNumberOf(V))
        return AxisOffset{nullptr, *Number};
    if (auto Axis = V.getDefiningOp<AxisOp>())
        return AxisOffset{Axis, 0};

    Operation *Op = V.getDefiningOp();
    if (!Op || !isa<AddOp, SubOp>(Op))
        return std::nullopt;

    auto A = getAxisOffset(Op->getOperand(0));
    auto B = getAxisOffset(Op->getOperand(1));
    if (!A || !B)
        return std::nullopt;

    if (isa<SubOp>(Op)) {
        if (B->Axis)
            return std::nullopt;
        return AxisOffset{A->Axis, A->Shift - B->Shift};
    }

    if (A->Axis && B->Axis)
        return std::nullopt;

    return AxisOffset{A->Axis ? A->Axis : B->Axis, A->Shift + B->Shift};
}

bool isDistinct(ValueRange Indices)
{
    llvm::SmallPtrSet<Operation *, 8> Seen;

    return llvm::all_of(Indices, [&](Value V) {
        auto Spot = getAxisOffset(V);
        return Spot && (!Spot->Axis || Seen.insert(Spot->Axis).second);
    });
}

/// Add the cycles of \p V to \p Count. Return false once they are too many.
static bool counted(Value V, int &Count)
{
    // About what a store and a load from the second cache take.
    constexpr int Most = 8;

    Operation *Op = V.getDefiningOp();
    if (!Op || isa<AxisOp, ConstOp>(Op))
        return true;

    if (auto Each = dyn_cast<Elementwise>(Op))
        Count += Each.cost();
    else if (isa<LoadOp>(Op))
        Count += 1;
    else
        return false;

    if (Count > Most)
        return false;

    return llvm::all_of(Op->getOperands(), [&](Value Operand) {
        return isa<ShapedType>(Operand.getType()) || counted(Operand, Count);
    });
}

bool isCheap(Value V)
{
    int Count = 0;

    return counted(V, Count);
}

} // namespace yopi
