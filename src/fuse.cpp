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

/* Return whether MLIR can make vectors of the body of OP.  */
bool isplain(linalg::GenericOp op)
{
    return llvm::none_of(*op.getBlock(), [](Operation &x) {
        return isa<tensor::ExtractOp, linalg::IndexOp>(x) ||
               (isa<math::MathDialect>(x.getDialect()) &&
                !isa<math::AbsFOp, math::SqrtOp>(x));
    });
}

/* A product reads its operands many times.  So those that are packed get whole
   bytes first, and those that are not contiguous for vectors are turned.  */
struct Prepare : OpRewritePattern<linalg::GenericOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(linalg::GenericOp op,
                                  PatternRewriter &b) const final
    {
        if (!op.getNumReductionLoops() || op.getNumDpsInits() != 1 ||
            !op.hasPureTensorSemantics() || !isplain(op))
            return failure();

        AffineMap out = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
        if (!out.getNumResults())
            return failure();
        unsigned wide = out.getDimPosition(out.getNumResults() - 1);
        if (op.getStaticLoopRanges()[wide] < 8)
            return failure();

        for (OpOperand *x : op.getDpsInputOperands()) {
            if (succeeded(prepare(op, x, wide, b)))
                return success();
        }

        return failure();
    }

    LogicalResult prepare(linalg::GenericOp op, OpOperand *x, unsigned wide,
                          PatternRewriter &b) const;
};

/* Return the only kind of conversion that uses V, or null.  It has to make whole
   bytes at least.  */
Operation *extension(Value v)
{
    if (v.use_empty())
        return nullptr;
    Operation *first = *v.user_begin();

    return isa<arith::ExtSIOp, arith::ExtUIOp>(first) &&
                   llvm::all_of(v.getUsers(), [&](Operation *user) {
                       return user->getName() == first->getName() &&
                              user->getResult(0)
                                      .getType()
                                      .getIntOrFloatBitWidth() >= 8;
                   })
               ? first
               : nullptr;
}

LogicalResult Prepare::prepare(linalg::GenericOp op, OpOperand *x,
                               unsigned wide, PatternRewriter &b) const
{
    /* Each element has to be read so many times.  */
    constexpr int64_t least = 8;

    AffineMap map = op.getMatchingIndexingMap(x);
    auto type = cast<RankedTensorType>(x->get().getType());
    if (!map.isProjectedPermutation() || !map.getNumResults() ||
        runsof(op) / type.getNumElements() < least)
        return failure();

    bool turned = map.isFunctionOfDim(wide) &&
                  map.getDimPosition(map.getNumResults() - 1) != wide;
    BlockArgument arg = op.getMatchingBlockArgument(x);
    Operation *extend = extension(arg);
    bool packed = type.getElementTypeBitWidth() < 8 && extend;
    if (!turned && !packed)
        return failure();
    if (type.getElementTypeBitWidth() < 8 && !packed)
        return failure();

    /* The dimensions of the new tensor, as numbers of the old ones.  */
    SmallVector<unsigned> order;
    for (unsigned i = 0; i < map.getNumResults(); i++) {
        if (!turned || map.getDimPosition(i) != wide)
            order.push_back(i);
    }
    if (turned)
        order.push_back(*map.getResultPosition(b.getAffineDimExpr(wide)));

    Type element = packed ? b.getI8Type() : type.getElementType();
    SmallVector<int64_t> shape;
    SmallVector<AffineExpr> from(order.size()), exprs;
    for (auto [i, dim] : llvm::enumerate(order)) {
        shape.push_back(type.getDimSize(dim));
        from[dim] = b.getAffineDimExpr(unsigned(i));
        exprs.push_back(map.getResult(dim));
    }

    Location loc = op.getLoc();
    unsigned rank = unsigned(order.size());
    Value empty = tensor::EmptyOp::create(b, loc, shape, element);
    AffineMap maps[] = {AffineMap::get(rank, 0, from, b.getContext()),
                        b.getMultiDimIdentityMap(rank)};
    SmallVector<utils::IteratorType> loops(rank, utils::IteratorType::parallel);
    auto copy = linalg::GenericOp::create(
        b, loc, empty.getType(), x->get(), empty, maps, loops,
        [&](OpBuilder &b, Location loc, ValueRange args) {
            Value v = args[0];
            if (packed && isa<arith::ExtSIOp>(extend))
                v = arith::ExtSIOp::create(b, loc, element, v);
            else if (packed)
                v = arith::ExtUIOp::create(b, loc, element, v);
            linalg::YieldOp::create(b, loc, v);
        });

    unsigned number = x->getOperandNumber();
    SmallVector<AffineMap> all = op.getIndexingMapsArray();
    all[number] = AffineMap::get(map.getNumDims(), 0, exprs, b.getContext());
    b.modifyOpInPlace(op, [&] {
        x->set(copy.getResult(0));
        arg.setType(element);
        op.setIndexingMapsAttr(b.getAffineMapArrayAttr(all));
    });

    /* A number that has its size already needs no conversion.  */
    for (Operation *user : llvm::to_vector(arg.getUsers())) {
        if (packed && user->getResult(0).getType() == element)
            b.replaceOp(user, arg);
    }

    return success();
}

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
        if (!target.isgpu)
            split.add<Prepare>(c);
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
