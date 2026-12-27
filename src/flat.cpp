/* Loops for all that is not a vector.
   SPDX-License-Identifier: MIT  */

#include "gen.h"

#include "ir.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace yo {

namespace {

/* Return the operation for KIND on numbers in memory.  */
arith::AtomicRMWKind memorykind(ScatterOp op)
{
    Type t = cast<MemRefType>(op.getDest().getType()).getElementType();

    if (isa<IntegerType>(t))
        t = IntegerType::get(op.getContext(), t.getIntOrFloatBitWidth(),
                             op.getType().isUnsignedInteger()
                                 ? IntegerType::Unsigned
                                 : IntegerType::Signed);

    return kindof(*op.getKind(), t);
}

/* Return whether the memory V belongs to the caller of the step.  */
bool isoutside(Value v)
{
    while (auto part = v.getDefiningOp<ViewLikeOpInterface>())
        v = part.getViewSource();

    return isa<BlockArgument>(v);
}

/* Return whether the place of the memory V is the same for each unit of
   work.  */
bool isfixed(Value v)
{
    while (auto part = v.getDefiningOp<ViewLikeOpInterface>()) {
        auto offsets = dyn_cast<OffsetSizeAndStrideOpInterface>(*part);
        if (offsets && !offsets.getOffsets().empty())
            return false;
        v = part.getViewSource();
    }

    return true;
}

/* Return whether FUNC runs more than once, for a part of the work each.  */
bool isshared(func::FuncOp func)
{
    return func->getAttrOfType<IntegerAttr>(mark::units).getInt() > 1;
}

struct Flat : PassWrapper<Flat, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Flat)

    Target target;

    explicit Flat(const Target &target) : target(target) {}

    StringRef getArgument() const final { return "yo-flat"; }
    StringRef getDescription() const final { return "Lower to loops"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<memref::MemRefDialect, scf::SCFDialect>();
    }

    void runOnOperation() final
    {
        func::FuncOp func = getOperation();
        IRRewriter b(&getContext());

        SmallVector<memref::CopyOp> copies;
        func.walk([&](memref::CopyOp op) { copies.push_back(op); });
        for (memref::CopyOp op : copies) {
            if (op.getSource() == op.getTarget()) {
                op.erase();
                continue;
            }

            /* Each unit of work would do this copy again.  */
            if (op->getParentOp() == func && isshared(func) &&
                isoutside(op.getTarget()) && isfixed(op.getTarget())) {
                op.emitError("a step copies its whole result");
                return signalPassFailure();
            }

            b.setInsertionPoint(op);
            linalg::makeMemRefCopyOp(b, op.getLoc(), op.getSource(),
                                     op.getTarget());
            b.eraseOp(op);
        }

        SmallVector<linalg::LinalgOp> all;
        func.walk([&](linalg::LinalgOp op) { all.push_back(op); });
        for (linalg::LinalgOp op : all) {
            b.setInsertionPoint(op);
            if (failed(linalg::linalgOpToLoops(b, op)))
                return signalPassFailure();
            b.eraseOp(op);
        }

        SmallVector<ScatterOp> updates;
        func.walk([&](ScatterOp op) { updates.push_back(op); });
        for (ScatterOp op : updates)
            lower(b, op);

        RewritePatternSet set(&getContext());
        memref::populateFoldMemRefAliasOpPatterns(set);
        if (failed(applyPatternsGreedily(func, std::move(set))))
            signalPassFailure();
    }

    void lower(IRRewriter &b, ScatterOp op);
    void update(OpBuilder &b, ScatterOp op, ValueRange at, Value v);
};

/* Return whether a GPU has an instruction that combines a number of OP with
   its memory.  */
bool isdirect(ScatterOp op)
{
    Type memory = cast<MemRefType>(op.getDest().getType()).getElementType();
    unsigned bits = memory.getIntOrFloatBitWidth();

    return bits >= 8 && bits == op.getType().getIntOrFloatBitWidth() &&
           *op.getKind() != Kind::Mul;
}

/* Combine V with the place AT of the memory of OP.  */
void Flat::update(OpBuilder &b, ScatterOp op, ValueRange at, Value v)
{
    Location loc = op.getLoc();
    Value memory = op.getDest();
    Type type = op.getType();
    bool packed = v.getType().getIntOrFloatBitWidth() < 8;

    /* The value may have fewer bits than its memory.  */
    auto combine = [&](OpBuilder &b, Value old) {
        if (!op.getKind())
            return v;
        Value now = arith::getReductionOp(kindof(*op.getKind(), type), b, loc,
                                          frommemory(b, old, type),
                                          frommemory(b, v, type));
        return tomemory(b, now, type);
    };

    if (!op.getKind() && !(target.isgpu && packed)) {
        memref::StoreOp::create(b, loc, v, memory, at);
    } else if (!target.isgpu) {
        Value old = memref::LoadOp::create(b, loc, memory, at);
        memref::StoreOp::create(b, loc, combine(b, old), memory, at);
    } else if (op.getKind() && isdirect(op)) {
        memref::AtomicRMWOp::create(b, loc, memorykind(op), v, memory, at);
    } else {
        /* Other work items may change the same byte.  */
        auto all = memref::GenericAtomicRMWOp::create(b, loc, memory, at);
        OpBuilder inner = OpBuilder::atBlockEnd(all.getBody());
        Value now = combine(inner, all.getCurrentValue());
        memref::AtomicYieldOp::create(inner, loc, now);
    }
}

/* Turn OP into loops, or into the one iteration that a work item runs.  */
void Flat::lower(IRRewriter &b, ScatterOp op)
{
    Location loc = op.getLoc();
    b.setInsertionPoint(op);

    auto number = [&](int64_t n) -> Value {
        return arith::ConstantIndexOp::create(b, loc, n);
    };
    SmallVector<Value> indices;

    if (target.isgpu) {
        auto func = op->getParentOfType<func::FuncOp>();
        Value left = func.getArgument(func.getNumArguments() - 2);

        for (int64_t n : llvm::reverse(op.getSizes())) {
            Value size = number(n);
            indices.insert(indices.begin(),
                           arith::RemUIOp::create(b, loc, left, size));
            left = arith::DivUIOp::create(b, loc, left, size);
        }
    } else {
        Value zero = number(0), one = number(1);

        for (int64_t n : op.getSizes()) {
            auto loop = scf::ForOp::create(b, loc, zero, number(n), one);
            indices.push_back(loop.getInductionVar());
            b.setInsertionPointToStart(loop.getBody());
        }
    }

    IRMapping map;
    Block &body = op.getBody().front();
    map.map(body.getArguments(), indices);
    for (Operation &x : body.without_terminator())
        b.clone(x, map);

    SmallVector<Value> out;
    for (Value v : body.getTerminator()->getOperands())
        out.push_back(map.lookupOrDefault(v));

    Value v = out.pop_back_val();
    update(b, op, out, v);
    b.eraseOp(op);
}

} // namespace

std::unique_ptr<Pass> newflat(const Target &target)
{
    return std::make_unique<Flat>(target);
}

} // namespace yo
