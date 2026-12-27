/* Joining computations, and splitting long reductions.
   SPDX-License-Identifier: MIT

   A tensor that is only read once does not need memory: its computation moves
   into the loops of its reader.  MLIR does the rewrite, and this file decides
   when it pays.  */

#include "gen.h"

#include "ir.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace yo {

namespace {

/* Return how often the body of OP runs.  */
int64_t runsof(linalg::LinalgOp op)
{
    int64_t runs = 1;
    for (int64_t n : op.getStaticLoopRanges())
        runs *= n;

    return runs;
}

/* Return about how many cycles an element of OP takes to compute.  */
int64_t costof(linalg::LinalgOp op)
{
    int64_t cost = 0;

    for (Operation &x : op.getBlock()->without_terminator()) {
        if (isa<math::MathDialect>(x.getDialect()) && !isa<math::AbsFOp>(x))
            cost += 20;
        else if (isa<arith::DivFOp, arith::RemFOp, arith::DivSIOp,
                     arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(x))
            cost += 10;
        else if (isa<tensor::ExtractOp>(x))
            cost += 4;
        else
            cost += 1;
    }

    return cost;
}

/* Return whether the producer of OPERAND should move into its reader.  */
bool shouldfuse(OpOperand *operand)
{
    auto maker = operand->get().getDefiningOp<linalg::LinalgOp>();
    auto reader = cast<linalg::LinalgOp>(operand->getOwner());

    /* A load and a store take about as long as this much computation.  */
    constexpr int64_t memory = 4;

    /* More operands than this do not fit into the registers.  */
    constexpr int64_t most = 12;

    if (!maker || maker.getNumDpsInputs() + reader.getNumDpsInputs() > most)
        return false;

    int64_t uses = std::distance(maker->use_begin(), maker->use_end());
    int64_t again = std::max(runsof(reader) / runsof(maker), int64_t(1));

    return uses * again == 1 || costof(maker) <= memory;
}

/* Splits reductions that would leave threads without work.  */
struct SplitLong : RewritePattern {
    const Target &target;

    SplitLong(MLIRContext *c, const Target &target)
        : RewritePattern(MatchAnyOpTypeTag(), 1, c), target(target)
    {
    }

    /* Return the length of the pieces of a loop with N iterations, or 0 if it
       should stay as it is.  RUNS is how often the whole body runs.  */
    int64_t piece(int64_t n, int64_t runs) const
    {
        if (target.isgpu)
            return n >= 512 ? 256 : 0;

        /* Smaller sums finish before other threads wake up.  */
        if (runs < (1 << 17) || n < 32)
            return 0;

        return n >= 64 * 4096 ? n / 64 / 256 * 256 : (n + 31) / 32;
    }

    LogicalResult matchAndRewrite(Operation *op,
                                  PatternRewriter &b) const final
    {
        auto sum = dyn_cast<linalg::GenericOp>(op);
        if (!sum || sum.getNumDpsInits() != 1 ||
            sum.getNumReductionLoops() == 0 || !sum.hasPureTensorSemantics())
            return failure();

        SmallVector<int64_t> loops = sum.getStaticLoopRanges();
        SmallVector<unsigned> parallel;
        SmallVector<unsigned> reduced;
        sum.getParallelDims(parallel);
        sum.getReductionDims(reduced);

        int64_t threads = 1;
        for (unsigned i : parallel)
            threads *= loops[i];

        /* Enough independent results keep all threads busy.  */
        if (threads >= (target.isgpu ? 4096 : 16))
            return failure();

        unsigned dim = *llvm::max_element(reduced, [&](unsigned a, unsigned c) {
            return loops[a] < loops[c];
        });
        int64_t length = piece(loops[dim], runsof(sum));
        if (!length)
            return failure();

        return split(b, sum, dim, loops[dim], length);
    }

    LogicalResult split(PatternRewriter &b, linalg::GenericOp sum, unsigned dim,
                        int64_t n, int64_t length) const
    {
        int64_t whole = n / length * length;

        /* What is left over continues the result of the pieces.  */
        if (whole != n) {
            auto parts =
                linalg::splitOp(b, cast<TilingInterface>(sum.getOperation()),
                                dim, b.getIndexAttr(whole));
            sum = dyn_cast_or_null<linalg::GenericOp>(
                parts.first.getOperation());
            if (!sum)
                return failure();
            b.setInsertionPoint(sum);
        }

        auto control = [&](linalg::LinalgOp op) {
            /* The new loop comes first, so that a piece is contiguous.  */
            linalg::SplitReductionOptions options;
            options.ratio = whole / length;
            options.index = 0;
            options.innerParallel = false;

            return options;
        };

        return linalg::splitReduction(b, sum, control);
    }
};

struct Fuse : PassWrapper<Fuse, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Fuse)

    Target target;

    explicit Fuse(const Target &target) : target(target) {}

    StringRef getArgument() const final { return "yo-fuse"; }
    StringRef getDescription() const final { return "Join computations"; }

    void runOnOperation() final
    {
        MLIRContext *c = &getContext();

        RewritePatternSet join(c);
        linalg::populateElementwiseOpsFusionPatterns(join, shouldfuse);
        linalg::populateConstantFoldLinalgOperations(join, shouldfuse);
        linalg::populateInlineConstantOperandsPatterns(join);
        linalg::GenericOp::getCanonicalizationPatterns(join, c);
        tensor::ExtractSliceOp::getCanonicalizationPatterns(join, c);
        tensor::ExtractOp::getCanonicalizationPatterns(join, c);

        if (failed(applyPatternsGreedily(getOperation(), std::move(join))))
            return signalPassFailure();

        RewritePatternSet split(c);
        split.add<SplitLong>(c, target);

        if (failed(applyPatternsGreedily(getOperation(), std::move(split))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> newfuse(const Target &target)
{
    return std::make_unique<Fuse>(target);
}

} // namespace yo
