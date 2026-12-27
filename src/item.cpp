/* Loops of a step that fit the work items of a GPU.
   SPDX-License-Identifier: MIT

   All parallel loops are distributed.  A work item runs one unit, whose number
   is the last argument but one of the step.  */

#include "gen.h"

#include "ir.h"

#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace yo {

namespace {

using linalg::LinalgOp;

unsigned bitsof(Value v)
{
    return getElementTypeOrSelf(v.getType()).getIntOrFloatBitWidth();
}

/* Return the dimension that is contiguous in an operand with MAP, or -1.  */
int lastof(AffineMap map)
{
    if (!map.getNumResults())
        return -1;
    auto dim = dyn_cast<AffineDimExpr>(map.getResults().back());

    return dim ? int(dim.getPosition()) : -1;
}

void setunits(func::FuncOp func, int64_t units)
{
    func->setAttr(mark::units,
                  Builder(func.getContext()).getI64IntegerAttr(units));
}

/* Return whether units may write so many ELEMENTS each without sharing a
   byte.  */
bool isbyte(LinalgOp root, int64_t elements)
{
    Value out = root.getDpsInits()[0];

    return !out.getDefiningOp<tensor::ExtractSliceOp>() &&
           elements * bitsof(out) % 8 == 0;
}

/* Cut the loops of ROOT into tiles of SIZES, together with all that it reads
   from.  ORDER lists the dimensions from the outermost loop.  */
LogicalResult cut(IRRewriter &b, LinalgOp root, ArrayRef<int64_t> sizes,
                  ArrayRef<int64_t> order)
{
    scf::SCFTileAndFuseOptions options;
    options.tilingOptions
        .setTileSizes(getAsIndexOpFoldResult(b.getContext(), sizes))
        .setInterchange(order);

    b.setInsertionPoint(root);
    auto done = scf::tileConsumerAndFuseProducersUsingSCF(
        b, cast<TilingInterface>(root.getOperation()), options);
    if (failed(done))
        return failure();
    for (OpResult v : root->getResults())
        b.replaceAllUsesWith(v, done->replacements.lookup(v));

    return success();
}

/* Cut the parallel loops of ROOT, so that each unit of work is one tile.  */
LogicalResult cutloops(IRRewriter &b, func::FuncOp func, LinalgOp root,
                       Value lo)
{
    SmallVector<int64_t> all = root.getStaticLoopRanges();
    SmallVector<unsigned> parallel, reduced;
    root.getParallelDims(parallel);
    root.getReductionDims(reduced);
    SmallVector<int64_t> sizes(all.size(), 0), order;
    unsigned bits = bitsof(root.getDpsInits()[0]);
    int column = lastof(root.getMatchingIndexingMap(root.getDpsInitOperand(0)));
    int64_t units = 1;

    for (unsigned dim : parallel) {
        sizes[dim] = all[dim] > 1;
        order.push_back(dim);
    }
    for (unsigned dim : reduced)
        order.push_back(dim);

    size_t depth = size_t(llvm::count_if(sizes, [](int64_t n) { return n; }));
    if (!depth)
        return setunits(func, 1), success();

    /* An item writes whole bytes, or else one item writes all.  */
    bool single = false;
    if (bits < 8) {
        int64_t together = 8 / bits;
        single = column < 0 || !isbyte(root, together) ||
                 all[size_t(column)] % together ||
                 all[size_t(column)] == together;
        if (!single)
            sizes[size_t(column)] = together;
    }

    if (failed(cut(b, root, sizes, order)))
        return failure();
    if (single)
        return setunits(func, 1), success();

    SmallVector<scf::ForOp> nest;
    func.walk<WalkOrder::PreOrder>([&](scf::ForOp loop) {
        if (nest.size() < depth)
            nest.push_back(loop);
    });

    Location loc = func.getLoc();
    for (scf::ForOp loop : llvm::reverse(nest)) {
        int64_t end = *getConstantIntValue(loop.getUpperBound());
        int64_t step = *getConstantIntValue(loop.getStep());
        int64_t count = llvm::divideCeil(end, step);

        b.setInsertionPoint(nest.front());
        Value index = lo;
        if (units > 1)
            index = arith::DivUIOp::create(
                b, loc, index, arith::ConstantIndexOp::create(b, loc, units));
        if (loop != nest.front())
            index = arith::RemUIOp::create(
                b, loc, index, arith::ConstantIndexOp::create(b, loc, count));
        Value start = arith::MulIOp::create(
            b, loc, index, arith::ConstantIndexOp::create(b, loc, step),
            arith::IntegerOverflowFlags::nsw);

        units *= count;
        loop.setLowerBound(start);
        loop.setUpperBound(arith::AddIOp::create(
            b, loc, start, arith::ConstantIndexOp::create(b, loc, step),
            arith::IntegerOverflowFlags::nsw));
    }
    setunits(func, units);

    return success();
}

struct Item : PassWrapper<Item, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Item)

    StringRef getArgument() const final { return "yo-item"; }
    StringRef getDescription() const final { return "Make work items"; }

    void getDependentDialects(DialectRegistry &r) const final
    {
        r.insert<affine::AffineDialect, scf::SCFDialect>();
    }

    void runOnOperation() final
    {
        func::FuncOp func = getOperation();
        if (!func->hasAttr(mark::step))
            return;
        if (failed(run(func)))
            return signalPassFailure();

        /* An item only needs its own part of a temporary tensor.  */
        RewritePatternSet set(&getContext());
        tensor::populateFoldTensorEmptyPatterns(set);
        if (failed(applyPatternsGreedily(func, std::move(set))))
            signalPassFailure();
    }

    LogicalResult run(func::FuncOp func);
};

LogicalResult Item::run(func::FuncOp func)
{
    IRRewriter b(&getContext());
    unsigned count = func.getNumArguments();
    Type index = b.getIndexType();
    Location loc = func.getLoc();

    if (failed(func.insertArguments({count, count}, {index, index}, {{}, {}},
                                    {loc, loc})))
        return failure();

    LinalgOp root;
    func.walk([&](LinalgOp op) { root = op; });
    if (root)
        return cutloops(b, func, root, func.getArgument(count));

    /* Each update is a unit.  */
    int64_t units = 1;
    func.walk([&](ScatterOp op) {
        for (int64_t n : op.getSizes())
            units *= n;
    });

    return setunits(func, units), success();
}

} // namespace

std::unique_ptr<Pass> newitem()
{
    return std::make_unique<Item>();
}

} // namespace yo
