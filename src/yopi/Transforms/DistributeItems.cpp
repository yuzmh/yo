//===- DistributeItems.cpp - Work items of a GPU --------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// All parallel loops are distributed. A work item runs one unit, whose number
// is the last argument but one of the step.
//
//===----------------------------------------------------------------------===//

#include "yopi/Pipeline.h"
#include "yopi/IR/YopiDialect.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace yopi {

namespace {

using linalg::LinalgOp;

unsigned getBitWidth(Value V)
{
    return getElementTypeOrSelf(V.getType()).getIntOrFloatBitWidth();
}

/// Return the dimension that is contiguous in an operand with \p Map, or -1.
int getLastDim(AffineMap Map)
{
    if (!Map.getNumResults())
        return -1;
    auto Dim = dyn_cast<AffineDimExpr>(Map.getResults().back());

    return Dim ? int(Dim.getPosition()) : -1;
}

void setUnits(func::FuncOp Func, int64_t Units)
{
    Func->setAttr(mark::Units,
                  Builder(Func.getContext()).getI64IntegerAttr(Units));
}

/// Return whether units may write so many \p Elements each without sharing a
/// byte.
bool isWholeBytes(LinalgOp Root, int64_t Elements)
{
    Value Out = Root.getDpsInits()[0];

    return !Out.getDefiningOp<tensor::ExtractSliceOp>() &&
           Elements * getBitWidth(Out) % 8 == 0;
}

/// Cut the loops of \p Root into tiles of \p Sizes, together with all that it
/// reads from. \p Order lists the dimensions from the outermost loop.
LogicalResult cut(IRRewriter &B, LinalgOp Root, ArrayRef<int64_t> Sizes,
                  ArrayRef<int64_t> Order)
{
    scf::SCFTileAndFuseOptions Options;
    Options.tilingOptions
        .setTileSizes(getAsIndexOpFoldResult(B.getContext(), Sizes))
        .setInterchange(Order);

    B.setInsertionPoint(Root);
    auto Done = scf::tileConsumerAndFuseProducersUsingSCF(
        B, cast<TilingInterface>(Root.getOperation()), Options);
    if (failed(Done))
        return failure();
    for (OpResult V : Root->getResults())
        B.replaceAllUsesWith(V, Done->replacements.lookup(V));

    return success();
}

/// Cut the parallel loops of \p Root, so that each unit of work is one tile.
LogicalResult cutLoops(IRRewriter &B, func::FuncOp Func, LinalgOp Root,
                       Value Lo)
{
    SmallVector<int64_t> All = Root.getStaticLoopRanges();
    SmallVector<unsigned> Parallel, Reduced;
    Root.getParallelDims(Parallel);
    Root.getReductionDims(Reduced);
    SmallVector<int64_t> Sizes(All.size(), 0), Order;
    unsigned Bits = getBitWidth(Root.getDpsInits()[0]);
    int Column = getLastDim(Root.getMatchingIndexingMap(Root.getDpsInitOperand(0)));
    int64_t Units = 1;

    for (unsigned Dim : Parallel) {
        Sizes[Dim] = All[Dim] > 1;
        Order.push_back(Dim);
    }
    for (unsigned Dim : Reduced)
        Order.push_back(Dim);

    size_t Depth = size_t(llvm::count_if(Sizes, [](int64_t N) { return N; }));
    if (!Depth)
        return setUnits(Func, 1), success();

    // An item writes whole bytes, or else one item writes all.
    bool Single = false;
    if (Bits < 8) {
        int64_t Together = 8 / Bits;
        Single = Column < 0 || !isWholeBytes(Root, Together) ||
                 All[size_t(Column)] % Together ||
                 All[size_t(Column)] == Together;
        if (!Single)
            Sizes[size_t(Column)] = Together;
    }

    if (failed(cut(B, Root, Sizes, Order)))
        return failure();
    if (Single)
        return setUnits(Func, 1), success();

    SmallVector<scf::ForOp> Nest;
    Func.walk<WalkOrder::PreOrder>([&](scf::ForOp Loop) {
        if (Nest.size() < Depth)
            Nest.push_back(Loop);
    });

    Location Loc = Func.getLoc();
    for (scf::ForOp Loop : llvm::reverse(Nest)) {
        int64_t End = *getConstantIntValue(Loop.getUpperBound());
        int64_t Step = *getConstantIntValue(Loop.getStep());
        int64_t Count = llvm::divideCeil(End, Step);

        B.setInsertionPoint(Nest.front());
        Value Idx = Lo;
        if (Units > 1)
            Idx = arith::DivUIOp::create(
                B, Loc, Idx, arith::ConstantIndexOp::create(B, Loc, Units));
        if (Loop != Nest.front())
            Idx = arith::RemUIOp::create(
                B, Loc, Idx, arith::ConstantIndexOp::create(B, Loc, Count));
        Value Start = arith::MulIOp::create(
            B, Loc, Idx, arith::ConstantIndexOp::create(B, Loc, Step),
            arith::IntegerOverflowFlags::nsw);

        Units *= Count;
        Loop.setLowerBound(Start);
        Loop.setUpperBound(arith::AddIOp::create(
            B, Loc, Start, arith::ConstantIndexOp::create(B, Loc, Step),
            arith::IntegerOverflowFlags::nsw));
    }
    setUnits(Func, Units);

    return success();
}

struct DistributeItems : PassWrapper<DistributeItems, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DistributeItems)

    StringRef getArgument() const final { return "yopi-item"; }
    StringRef getDescription() const final { return "Make work items"; }

    void getDependentDialects(DialectRegistry &R) const final
    {
        R.insert<affine::AffineDialect, scf::SCFDialect>();
    }

    void runOnOperation() final
    {
        func::FuncOp Func = getOperation();
        if (!Func->hasAttr(mark::Step))
            return;
        if (failed(run(Func)))
            return signalPassFailure();

        // An item only needs its own part of a temporary tensor.
        RewritePatternSet Set(&getContext());
        tensor::populateFoldTensorEmptyPatterns(Set);
        if (failed(applyPatternsGreedily(Func, std::move(Set))))
            signalPassFailure();
    }

    LogicalResult run(func::FuncOp Func);
};

LogicalResult DistributeItems::run(func::FuncOp Func)
{
    IRRewriter B(&getContext());
    unsigned Count = Func.getNumArguments();
    Type Idx = B.getIndexType();
    Location Loc = Func.getLoc();

    if (failed(Func.insertArguments({Count, Count}, {Idx, Idx}, {{}, {}},
                                    {Loc, Loc})))
        return failure();

    LinalgOp Root;
    Func.walk([&](LinalgOp Op) { Root = Op; });
    if (Root)
        return cutLoops(B, Func, Root, Func.getArgument(Count));

    // Each update is a unit.
    int64_t Units = 1;
    Func.walk([&](ScatterOp Op) {
        for (int64_t N : Op.getSizes())
            Units *= N;
    });

    return setUnits(Func, Units), success();
}

} // namespace

std::unique_ptr<Pass> createDistributeItemsPass()
{
    return std::make_unique<DistributeItems>();
}

} // namespace yopi
