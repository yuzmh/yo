//===- Prefetch.cpp - Load the next rows early ----------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Processors find the next line of a row by themselves, but not the next row of
// a wide matrix. So loops over such rows ask for them early.
//
//===----------------------------------------------------------------------===//

#include "yopi/Pipeline.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace mlir;

namespace yopi {

namespace {

/// Rows that are closer than this are found by the processor.
constexpr int64_t FarBytes = 1024;

/// A place that a loop reads.
struct RowRead {
    Value Memory;
    SmallVector<Value> At;
};

std::optional<RowRead> readof(Operation *Op)
{
    if (auto Load = dyn_cast<memref::LoadOp>(Op))
        return RowRead{Load.getMemRef(), llvm::to_vector(Load.getIndices())};
    if (auto Load = dyn_cast<vector::TransferReadOp>(Op))
        return RowRead{Load.getBase(), llvm::to_vector(Load.getIndices())};

    return std::nullopt;
}

struct PrefetchRows : PassWrapper<PrefetchRows, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrefetchRows)

    StringRef getArgument() const final { return "yopi-fetch"; }
    StringRef getDescription() const final { return "Load rows early"; }

    void getDependentDialects(DialectRegistry &R) const final
    {
        R.insert<arith::ArithDialect, memref::MemRefDialect>();
    }

    void runOnOperation() final
    {
        getOperation().walk([&](scf::ForOp Loop) { visit(Loop); });
    }

    void visit(scf::ForOp Loop);
    void fetch(scf::ForOp Loop, Operation *Op, const RowRead &Read);
};

/// Return whether \p Read steps over long rows of an argument in \p Loop.
bool isFar(scf::ForOp Loop, const RowRead &Read)
{
    auto Ty = dyn_cast<MemRefType>(Read.Memory.getType());
    if (!Ty || !Ty.hasStaticShape() || Ty.getRank() < 2 ||
        !isa<BlockArgument>(Read.Memory) || !Ty.getLayout().isIdentity())
        return false;

    int64_t Row = Ty.getShape().back() * Ty.getElementTypeBitWidth() / 8;
    if (Row < FarBytes)
        return false;

    Value Line = Read.At[Read.At.size() - 2];
    if (Line == Loop.getInductionVar())
        return true;

    SetVector<Operation *> Slice;
    BackwardSliceOptions Options;
    Options.inclusive = true;
    Options.filter = [&](Operation *Op) { return Loop->isProperAncestor(Op); };
    (void)getBackwardSlice(Line, &Slice, Options);

    return llvm::any_of(Slice, [&](Operation *Op) {
        return llvm::is_contained(Op->getOperands(), Loop.getInductionVar());
    });
}

/// Ask for what \p Op will \p Read some iterations of \p Loop later.
void PrefetchRows::fetch(scf::ForOp Loop, Operation *Op, const RowRead &Read)
{
    auto Inner = dyn_cast<scf::ForOp>(Op->getParentOp());
    OpBuilder B(Loop.getBody(), Loop.getBody()->begin());
    Location Loc = Op->getLoc();
    IRMapping Map;

    int64_t Step = *getConstantIntValue(Loop.getStep());
    int64_t Ahead = Inner == Loop ? Step : 6 * Step;
    Value Next = arith::AddIOp::create(
        B, Loc, Loop.getInductionVar(),
        arith::ConstantIndexOp::create(B, Loc, Ahead));
    Map.map(Loop.getInductionVar(), Next);
    if (Inner != Loop)
        Map.map(Inner.getInductionVar(), Inner.getLowerBound());

    SetVector<Operation *> Slice;
    BackwardSliceOptions Options;
    Options.inclusive = true;
    Options.filter = [&](Operation *X) { return Loop->isProperAncestor(X); };
    for (Value V : Read.At)
        (void)getBackwardSlice(V, &Slice, Options);

    if (!llvm::all_of(Slice, [](Operation *X) {
            return isPure(X) && !X->getNumRegions();
        }))
        return;
    for (Operation *X : Slice)
        B.clone(*X, Map);

    SmallVector<Value> At;
    for (Value V : Read.At)
        At.push_back(Map.lookupOrDefault(V));
    memref::PrefetchOp::create(B, Loc, Read.Memory, At, false, 3, true);
}

void PrefetchRows::visit(scf::ForOp Loop)
{
    if (!getConstantIntValue(Loop.getStep()))
        return;

    SmallVector<std::pair<Operation *, RowRead>> All;
    Loop.walk([&](Operation *Op) {
        auto Read = readof(Op);
        Operation *Up = Op->getParentOp();

        if (Read && isFar(Loop, *Read) &&
            (Up == Loop || (isa<scf::ForOp>(Up) && Up->getParentOp() == Loop)))
            All.emplace_back(Op, *Read);
    });

    for (auto &[Op, Read] : All)
        fetch(Loop, Op, Read);
}

} // namespace

std::unique_ptr<Pass> createPrefetchPass()
{
    return std::make_unique<PrefetchRows>();
}

} // namespace yopi
