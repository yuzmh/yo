/* Memory of a kernel.
   SPDX-License-Identifier: MIT

   MLIR decides which tensors can share memory, and copies as little as
   possible.  Kernels and their steps are separate: a kernel only gives whole
   tensors to its steps, and a step only has memory of its own for small
   temporary copies, on the stack.  */

#include "gen.h"

#include "ir.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;

namespace yo {

namespace {

/* Add the arguments whose memory V may use to OUT.  Steps and loops may write
   their results into the memory that they start from.  */
void addroots(Value v, llvm::SetVector<Value> &out)
{
    if (!out.insert(v))
        return;

    if (auto arg = dyn_cast<BlockArgument>(v)) {
        if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()))
            addroots(loop.getTiedLoopInit(arg)->get(), out);
        return;
    }

    if (auto step = v.getDefiningOp<StepOp>())
        addroots(step.getOutputs()[0], out);

    if (auto loop = v.getDefiningOp<scf::ForOp>()) {
        unsigned number = cast<OpResult>(v).getResultNumber();
        addroots(loop.getInitArgs()[number], out);
        addroots(loop.getYieldedValues()[number], out);
    }
}

/* The kernel stores its results into the arguments one after another.  Copy
   those that may be in the memory of an argument that was already changed.  */
void addcopies(Block &entry)
{
    Operation *end = entry.getTerminator();
    OpBuilder b(end);

    for (OpOperand &result : end->getOpOperands()) {
        llvm::SetVector<Value> roots;
        addroots(result.get(), roots);

        bool shared = llvm::any_of(roots, [&](Value v) {
            auto arg = dyn_cast<BlockArgument>(v);
            return arg && arg.getOwner() == &entry &&
                   arg.getArgNumber() != result.getOperandNumber() &&
                   end->getOperand(arg.getArgNumber()) != arg;
        });
        if (!shared ||
            result.get() == entry.getArgument(result.getOperandNumber()))
            continue;

        result.set(bufferization::AllocTensorOp::create(
            b, end->getLoc(), cast<RankedTensorType>(result.get().getType()),
            ValueRange(), result.get()));
    }
}

/* Make the arguments of the kernel FUNC memory, into which it stores its
   results.  */
void takememory(func::FuncOp func)
{
    Block &entry = func.getBody().front();
    OpBuilder b = OpBuilder::atBlockBegin(&entry);
    Operation *end = entry.getTerminator();
    Location loc = func.getLoc();
    SmallVector<Type> types;

    addcopies(entry);

    for (auto [i, arg] : llvm::enumerate(entry.getArguments())) {
        auto type = cast<RankedTensorType>(arg.getType());
        auto memory = MemRefType::get(type.getShape(), type.getElementType());
        Value last = end->getOperand(unsigned(i));
        bool changed = last != arg;

        b.setInsertionPointToStart(&entry);
        arg.setType(memory);
        auto before = bufferization::ToTensorOp::create(b, loc, type, arg,
                                                        /*restrict=*/true,
                                                        /*writable=*/changed);
        arg.replaceAllUsesExcept(before, before);
        types.push_back(memory);

        if (!changed)
            continue;

        b.setInsertionPoint(end);
        auto store = bufferization::MaterializeInDestinationOp::create(
            b, loc, end->getOperand(unsigned(i)), arg);
        store.setRestrict(true);
        store.setWritable(true);
    }

    end->setOperands({});
    func.setFunctionType(b.getFunctionType(types, {}));
}

/* Replace all tensors of FUNC by memory.  */
LogicalResult bufferize(func::FuncOp func)
{
    IRRewriter rewriter(func.getContext());
    if (failed(bufferization::eliminateEmptyTensors(rewriter, func)))
        return failure();

    /* This may leave several tensors for one argument.  The analysis only sees
       which of them depend on each other if they are the same value.  */
    for (BlockArgument arg : func.getArguments()) {
        bufferization::ToTensorOp first;
        func.walk([&](bufferization::ToTensorOp now) {
            if (now.getBuffer() != arg)
                return;
            if (first)
                rewriter.replaceOp(now, first);
            else
                first = now;
        });
    }

    bufferization::OneShotBufferizationOptions options;
    bufferization::BufferizationState state;
    options.allowReturnAllocsFromLoops = true;
    options.bufferAlignment = 64;

    return bufferization::runOneShotBufferize(func, options, state);
}

struct Place : PassWrapper<Place, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Place)

    StringRef getArgument() const final { return "yo-place"; }
    StringRef getDescription() const final { return "Give tensors memory"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<bufferization::BufferizationDialect, memref::MemRefDialect>();
    }

    void runOnOperation() final
    {
        for (auto func : getOperation().getOps<func::FuncOp>()) {
            if (func->hasAttr(mark::step))
                continue;
            takememory(func);
            if (failed(bufferize(func)))
                return signalPassFailure();
        }
    }
};

/* The same for steps.  */
struct Settle : PassWrapper<Settle, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Settle)

    StringRef getArgument() const final { return "yo-settle"; }
    StringRef getDescription() const final { return "Give steps memory"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<bufferization::BufferizationDialect, memref::MemRefDialect>();
    }

    void runOnOperation() final
    {
        func::FuncOp func = getOperation();
        if (!func->hasAttr(mark::step))
            return;

        BlockArgument out = takestep(func);
        if (failed(bufferize(func)))
            return signalPassFailure();

        /* A step in place reads what it will replace.  */
        for (BlockArgument arg : func.getArguments()) {
            if (func.removeArgAttr(arg.getArgNumber(), mark::same))
                arg.replaceAllUsesWith(out);
        }

        if (failed(tostack(func)))
            signalPassFailure();
    }

    BlockArgument takestep(func::FuncOp func);
    LogicalResult tostack(func::FuncOp func);
};

/* Make the tensors that FUNC takes memory.  Return the output.  */
BlockArgument Settle::takestep(func::FuncOp func)
{
    Block &entry = func.getBody().front();
    Operation *end = entry.getTerminator();
    OpBuilder b(func.getContext());
    BlockArgument out;

    /* The output is the last tensor.  */
    for (BlockArgument arg : entry.getArguments()) {
        if (isa<RankedTensorType>(arg.getType()))
            out = arg;
    }

    b.setInsertionPointToStart(&entry);
    for (BlockArgument arg : entry.getArguments()) {
        auto type = dyn_cast<RankedTensorType>(arg.getType());
        if (!type)
            continue;

        arg.setType(MemRefType::get(type.getShape(), type.getElementType()));
        auto before = bufferization::ToTensorOp::create(
            b, func.getLoc(), type, arg, /*restrict=*/true,
            /*writable=*/arg == out);
        arg.replaceAllUsesExcept(before, before);
    }

    b.setInsertionPoint(end);
    auto store = bufferization::MaterializeInDestinationOp::create(
        b, func.getLoc(), end->getOperand(0), out);
    store.setRestrict(true);
    store.setWritable(true);

    end->setOperands({});
    func.setFunctionType(b.getFunctionType(entry.getArgumentTypes(), {}));

    return out;
}

/* Move temporary memory of FUNC to the stack.  */
LogicalResult Settle::tostack(func::FuncOp func)
{
    constexpr int64_t most = 256 << 10;
    SmallVector<memref::AllocOp> all;
    func.walk([&](memref::AllocOp op) { all.push_back(op); });

    for (memref::AllocOp op : all) {
        MemRefType type = op.getType();
        if (!type.hasStaticShape() ||
            type.getNumElements() * type.getElementTypeBitWidth() > 8 * most)
            return op.emitError("a step needs too much memory of its own");

        OpBuilder b = OpBuilder::atBlockBegin(&func.getBody().front());
        auto stack = memref::AllocaOp::create(b, op.getLoc(), type,
                                              b.getI64IntegerAttr(64));
        op.replaceAllUsesWith(stack.getResult());
        op.erase();
    }

    return success();
}

} // namespace

std::unique_ptr<Pass> newplace()
{
    return std::make_unique<Place>();
}

std::unique_ptr<Pass> newsettle()
{
    return std::make_unique<Settle>();
}

} // namespace yo
