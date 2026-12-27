/* Loads of what the next iterations read.
   SPDX-License-Identifier: MIT

   Processors find the next line of a row by themselves, but not the next row of
   a wide matrix.  So loops over such rows ask for them early.  */

#include "gen.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace mlir;

namespace yo {

namespace {

/* Rows that are closer than this are found by the processor.  */
constexpr int64_t farbytes = 1024;

/* A place that a loop reads.  */
struct Read {
    Value memory;
    SmallVector<Value> at;
};

std::optional<Read> readof(Operation *op)
{
    if (auto load = dyn_cast<memref::LoadOp>(op))
        return Read{load.getMemRef(), llvm::to_vector(load.getIndices())};
    if (auto load = dyn_cast<vector::TransferReadOp>(op))
        return Read{load.getBase(), llvm::to_vector(load.getIndices())};

    return std::nullopt;
}

struct Fetch : PassWrapper<Fetch, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Fetch)

    StringRef getArgument() const final { return "yo-fetch"; }
    StringRef getDescription() const final { return "Load rows early"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<arith::ArithDialect, memref::MemRefDialect>();
    }

    void runOnOperation() final
    {
        getOperation().walk([&](scf::ForOp loop) { visit(loop); });
    }

    void visit(scf::ForOp loop);
    void fetch(scf::ForOp loop, Operation *op, const Read &read);
};

/* Return whether READ steps over long rows of an argument in LOOP.  */
bool isfar(scf::ForOp loop, const Read &read)
{
    auto type = dyn_cast<MemRefType>(read.memory.getType());
    if (!type || !type.hasStaticShape() || type.getRank() < 2 ||
        !isa<BlockArgument>(read.memory) || !type.getLayout().isIdentity())
        return false;

    int64_t row = type.getShape().back() * type.getElementTypeBitWidth() / 8;
    if (row < farbytes)
        return false;

    Value line = read.at[read.at.size() - 2];
    if (line == loop.getInductionVar())
        return true;

    SetVector<Operation *> slice;
    BackwardSliceOptions options;
    options.inclusive = true;
    options.filter = [&](Operation *op) { return loop->isProperAncestor(op); };
    (void)getBackwardSlice(line, &slice, options);

    return llvm::any_of(slice, [&](Operation *op) {
        return llvm::is_contained(op->getOperands(), loop.getInductionVar());
    });
}

/* Ask for what OP will READ some iterations of LOOP later.  */
void Fetch::fetch(scf::ForOp loop, Operation *op, const Read &read)
{
    auto inner = dyn_cast<scf::ForOp>(op->getParentOp());
    OpBuilder b(loop.getBody(), loop.getBody()->begin());
    Location loc = op->getLoc();
    IRMapping map;

    int64_t step = *getConstantIntValue(loop.getStep());
    int64_t ahead = inner == loop ? step : 6 * step;
    Value next = arith::AddIOp::create(
        b, loc, loop.getInductionVar(),
        arith::ConstantIndexOp::create(b, loc, ahead));
    map.map(loop.getInductionVar(), next);
    if (inner != loop)
        map.map(inner.getInductionVar(), inner.getLowerBound());

    SetVector<Operation *> slice;
    BackwardSliceOptions options;
    options.inclusive = true;
    options.filter = [&](Operation *x) { return loop->isProperAncestor(x); };
    for (Value v : read.at)
        (void)getBackwardSlice(v, &slice, options);

    if (!llvm::all_of(slice, [](Operation *x) {
            return isPure(x) && !x->getNumRegions();
        }))
        return;
    for (Operation *x : slice)
        b.clone(*x, map);

    SmallVector<Value> at;
    for (Value v : read.at)
        at.push_back(map.lookupOrDefault(v));
    memref::PrefetchOp::create(b, loc, read.memory, at, false, 3, true);
}

void Fetch::visit(scf::ForOp loop)
{
    if (!getConstantIntValue(loop.getStep()))
        return;

    SmallVector<std::pair<Operation *, Read>> all;
    loop.walk([&](Operation *op) {
        auto read = readof(op);
        Operation *up = op->getParentOp();

        if (read && isfar(loop, *read) &&
            (up == loop || (isa<scf::ForOp>(up) && up->getParentOp() == loop)))
            all.emplace_back(op, *read);
    });

    for (auto &[op, read] : all)
        fetch(loop, op, read);
}

} // namespace

std::unique_ptr<Pass> newfetch()
{
    return std::make_unique<Fetch>();
}

} // namespace yo
