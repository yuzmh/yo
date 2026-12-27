//===- Fuse.cpp - Join computations ---------------------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A tensor that is only read once does not need memory: its computation moves
// into the loops of its reader. MLIR does the rewrite, and this file decides
// when it pays.
//
//===----------------------------------------------------------------------===//

#include "yopi/Pipeline.h"
#include "yopi/IR/YopiDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace yopi {

namespace {

/// Return how often the body of \p Op runs.
int64_t getNumIterations(linalg::LinalgOp Op)
{
    int64_t Runs = 1;
    for (int64_t N : Op.getStaticLoopRanges())
        Runs *= N;

    return Runs;
}

/// Return about how many cycles an element of \p Op takes to compute.
int64_t getCost(linalg::LinalgOp Op)
{
    int64_t Cost = 0;

    for (Operation &X : Op.getBlock()->without_terminator()) {
        if (isa<math::MathDialect>(X.getDialect()) && !isa<math::AbsFOp>(X))
            Cost += 20;
        else if (isa<arith::DivFOp, arith::RemFOp, arith::DivSIOp,
                     arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(X))
            Cost += 10;
        else if (isa<tensor::ExtractOp>(X))
            Cost += 4;
        else
            Cost += 1;
    }

    return Cost;
}

/// Return whether the producer of \p Operand should move into its reader.
bool shouldFuse(OpOperand *Operand)
{
    auto Maker = Operand->get().getDefiningOp<linalg::LinalgOp>();
    auto Reader = cast<linalg::LinalgOp>(Operand->getOwner());

    // A load and a store take about as long as this much computation.
    constexpr int64_t Memory = 4;

    // More operands than this do not fit into the registers.
    constexpr int64_t Most = 12;

    if (!Maker || Maker.getNumDpsInputs() + Reader.getNumDpsInputs() > Most)
        return false;

    int64_t Uses = std::distance(Maker->use_begin(), Maker->use_end());
    int64_t Again = std::max(getNumIterations(Reader) / getNumIterations(Maker), int64_t(1));

    return Uses * Again == 1 || getCost(Maker) <= Memory;
}

/// Splits reductions that would leave threads without work.
struct SplitLongReduction : RewritePattern {
    const TargetInfo &Target;

    SplitLongReduction(MLIRContext *C, const TargetInfo &Target)
        : RewritePattern(MatchAnyOpTypeTag(), 1, C), Target(Target)
    {
    }

    /// Return the length of the pieces of a loop with \p N iterations, or 0 if it
    /// should stay as it is. \p Runs is how often the whole body runs.
    int64_t piece(int64_t N, int64_t Runs) const
    {
        if (Target.IsGPU)
            return N >= 512 ? 256 : 0;

        // Smaller sums finish before other threads wake up.
        if (Runs < (1 << 17) || N < 32)
            return 0;

        return N >= 64 * 4096 ? N / 64 / 256 * 256 : (N + 31) / 32;
    }

    LogicalResult matchAndRewrite(Operation *Op,
                                  PatternRewriter &B) const final
    {
        auto Sum = dyn_cast<linalg::GenericOp>(Op);
        if (!Sum || Sum.getNumDpsInits() != 1 ||
            Sum.getNumReductionLoops() == 0 || !Sum.hasPureTensorSemantics())
            return failure();

        SmallVector<int64_t> Loops = Sum.getStaticLoopRanges();
        SmallVector<unsigned> Parallel;
        SmallVector<unsigned> Reduced;
        Sum.getParallelDims(Parallel);
        Sum.getReductionDims(Reduced);

        int64_t Threads = 1;
        for (unsigned I : Parallel)
            Threads *= Loops[I];

        // Enough independent results keep all threads busy.
        if (Threads >= (Target.IsGPU ? 4096 : 16))
            return failure();

        unsigned Dim = *llvm::max_element(Reduced, [&](unsigned A, unsigned C) {
            return Loops[A] < Loops[C];
        });
        int64_t Length = piece(Loops[Dim], getNumIterations(Sum));
        if (!Length)
            return failure();

        return split(B, Sum, Dim, Loops[Dim], Length);
    }

    LogicalResult split(PatternRewriter &B, linalg::GenericOp Sum, unsigned Dim,
                        int64_t N, int64_t Length) const
    {
        int64_t Whole = N / Length * Length;

        // What is left over continues the result of the pieces.
        if (Whole != N) {
            auto Parts =
                linalg::splitOp(B, cast<TilingInterface>(Sum.getOperation()),
                                Dim, B.getIndexAttr(Whole));
            Sum = dyn_cast_or_null<linalg::GenericOp>(
                Parts.first.getOperation());
            if (!Sum)
                return failure();
            B.setInsertionPoint(Sum);
        }

        auto Control = [&](linalg::LinalgOp Op) {
            // The new loop comes first, so that a piece is contiguous.
            linalg::SplitReductionOptions Options;
            Options.ratio = Whole / Length;
            Options.index = 0;
            Options.innerParallel = false;

            return Options;
        };

        return linalg::splitReduction(B, Sum, Control);
    }
};

/// Return whether MLIR can make vectors of the body of \p Op.
bool isPlain(linalg::GenericOp Op)
{
    return llvm::none_of(*Op.getBlock(), [](Operation &X) {
        return isa<tensor::ExtractOp, linalg::IndexOp>(X) ||
               (isa<math::MathDialect>(X.getDialect()) &&
                !isa<math::AbsFOp, math::SqrtOp>(X));
    });
}

/// A product reads its operands many times. So those that are packed get whole
/// bytes first, and those that are not contiguous for vectors are turned.
struct PrepareOperand : OpRewritePattern<linalg::GenericOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(linalg::GenericOp Op,
                                  PatternRewriter &B) const final
    {
        if (!Op.getNumReductionLoops() || Op.getNumDpsInits() != 1 ||
            !Op.hasPureTensorSemantics() || !isPlain(Op))
            return failure();

        AffineMap Out = Op.getMatchingIndexingMap(Op.getDpsInitOperand(0));
        if (!Out.getNumResults())
            return failure();
        unsigned Wide = Out.getDimPosition(Out.getNumResults() - 1);
        if (Op.getStaticLoopRanges()[Wide] < 8)
            return failure();

        for (OpOperand *X : Op.getDpsInputOperands()) {
            if (succeeded(prepare(Op, X, Wide, B)))
                return success();
        }

        return failure();
    }

    LogicalResult prepare(linalg::GenericOp Op, OpOperand *X, unsigned Wide,
                          PatternRewriter &B) const;
};

/// Return the only kind of conversion that uses \p V, or null. It has to make
/// whole bytes at least.
Operation *getOnlyExtension(Value V)
{
    if (V.use_empty())
        return nullptr;
    Operation *First = *V.user_begin();

    return isa<arith::ExtSIOp, arith::ExtUIOp>(First) &&
                   llvm::all_of(V.getUsers(), [&](Operation *User) {
                       return User->getName() == First->getName() &&
                              User->getResult(0)
                                      .getType()
                                      .getIntOrFloatBitWidth() >= 8;
                   })
               ? First
               : nullptr;
}

LogicalResult PrepareOperand::prepare(linalg::GenericOp Op, OpOperand *X,
                               unsigned Wide, PatternRewriter &B) const
{
    // Each element has to be read so many times.
    constexpr int64_t Least = 8;

    AffineMap Map = Op.getMatchingIndexingMap(X);
    auto Ty = cast<RankedTensorType>(X->get().getType());
    if (!Map.isProjectedPermutation() || !Map.getNumResults() ||
        getNumIterations(Op) / Ty.getNumElements() < Least)
        return failure();

    bool Turned = Map.isFunctionOfDim(Wide) &&
                  Map.getDimPosition(Map.getNumResults() - 1) != Wide;
    BlockArgument Arg = Op.getMatchingBlockArgument(X);
    Operation *Extend = getOnlyExtension(Arg);
    bool Packed = Ty.getElementTypeBitWidth() < 8 && Extend;
    if (!Turned && !Packed)
        return failure();
    if (Ty.getElementTypeBitWidth() < 8 && !Packed)
        return failure();

    // The dimensions of the new tensor, as numbers of the old ones.
    SmallVector<unsigned> Order;
    for (unsigned I = 0; I < Map.getNumResults(); I++) {
        if (!Turned || Map.getDimPosition(I) != Wide)
            Order.push_back(I);
    }
    if (Turned)
        Order.push_back(*Map.getResultPosition(B.getAffineDimExpr(Wide)));

    Type Element = Packed ? B.getI8Type() : Ty.getElementType();
    SmallVector<int64_t> Shape;
    SmallVector<AffineExpr> From(Order.size()), Exprs;
    for (auto [I, Dim] : llvm::enumerate(Order)) {
        Shape.push_back(Ty.getDimSize(Dim));
        From[Dim] = B.getAffineDimExpr(unsigned(I));
        Exprs.push_back(Map.getResult(Dim));
    }

    Location Loc = Op.getLoc();
    unsigned Rank = unsigned(Order.size());
    Value Empty = tensor::EmptyOp::create(B, Loc, Shape, Element);
    AffineMap Maps[] = {AffineMap::get(Rank, 0, From, B.getContext()),
                        B.getMultiDimIdentityMap(Rank)};
    SmallVector<utils::IteratorType> Loops(Rank, utils::IteratorType::parallel);
    auto Copy = linalg::GenericOp::create(
        B, Loc, Empty.getType(), X->get(), Empty, Maps, Loops,
        [&](OpBuilder &B, Location Loc, ValueRange Args) {
            Value V = Args[0];
            if (Packed && isa<arith::ExtSIOp>(Extend))
                V = arith::ExtSIOp::create(B, Loc, Element, V);
            else if (Packed)
                V = arith::ExtUIOp::create(B, Loc, Element, V);
            linalg::YieldOp::create(B, Loc, V);
        });

    unsigned Number = X->getOperandNumber();
    SmallVector<AffineMap> All = Op.getIndexingMapsArray();
    All[Number] = AffineMap::get(Map.getNumDims(), 0, Exprs, B.getContext());
    B.modifyOpInPlace(Op, [&] {
        X->set(Copy.getResult(0));
        Arg.setType(Element);
        Op.setIndexingMapsAttr(B.getAffineMapArrayAttr(All));
    });

    // A number that has its size already needs no conversion.
    for (Operation *User : llvm::to_vector(Arg.getUsers())) {
        if (Packed && User->getResult(0).getType() == Element)
            B.replaceOp(User, Arg);
    }

    return success();
}

struct FuseLoops : PassWrapper<FuseLoops, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseLoops)

    TargetInfo Target;

    explicit FuseLoops(const TargetInfo &Target) : Target(Target) {}

    StringRef getArgument() const final { return "yopi-fuse"; }
    StringRef getDescription() const final { return "Join computations"; }

    void runOnOperation() final
    {
        MLIRContext *C = &getContext();

        RewritePatternSet Join(C);
        linalg::populateElementwiseOpsFusionPatterns(Join, shouldFuse);
        linalg::populateConstantFoldLinalgOperations(Join, shouldFuse);
        linalg::populateInlineConstantOperandsPatterns(Join);
        linalg::GenericOp::getCanonicalizationPatterns(Join, C);
        tensor::ExtractSliceOp::getCanonicalizationPatterns(Join, C);
        tensor::ExtractOp::getCanonicalizationPatterns(Join, C);

        if (failed(applyPatternsGreedily(getOperation(), std::move(Join))))
            return signalPassFailure();

        RewritePatternSet Split(C);
        if (!Target.IsGPU)
            Split.add<PrepareOperand>(C);
        Split.add<SplitLongReduction>(C, Target);

        if (failed(applyPatternsGreedily(getOperation(), std::move(Split))))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> createFusePass(const TargetInfo &Target)
{
    return std::make_unique<FuseLoops>(Target);
}

} // namespace yopi
