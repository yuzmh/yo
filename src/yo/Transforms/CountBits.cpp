//===- CountBits.cpp - Sums of single bits --------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A sum of bits is a count of those that are 1, which a processor does for 64
// of them at once.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/Shapes.h"
#include "llvm/Support/SwapByteOrder.h"

using namespace mlir;

namespace yo {

namespace {

/// Return what \p Op adds to its result in each iteration, or null if it is not
/// a plain sum of integers.
Value getAddend(linalg::GenericOp Op) {
  Value Old = Op.getRegionOutputArgs()[0];
  auto Sum = Op.getBlock()
                 ->getTerminator()
                 ->getOperand(0)
                 .getDefiningOp<arith::AddIOp>();
  if (!Sum || !Old.hasOneUse())
    return {};
  if (Sum.getLhs() == Old)
    return Sum.getRhs();
  return Sum.getRhs() == Old ? Sum.getLhs() : Value();
}

/// Return whether \p V is a bit, or a number that is 0 or 1, that logic
/// computes from the arguments of its block. Set \p HasOnes if it needs the
/// constant 1.
bool isLogic(Value V, bool &HasOnes) {
  Operation *Op = V.getDefiningOp();
  bool IsBit = V.getType().isInteger(1);
  if (!Op)
    return IsBit;
  if (IntegerAttr Attr; IsBit && matchPattern(V, m_Constant(&Attr))) {
    HasOnes |= !Attr.getValue().isZero();
    return true;
  }
  if (isa<arith::ExtUIOp>(Op))
    return Op->getOperand(0).getType().isInteger(1) &&
           isLogic(Op->getOperand(0), HasOnes);
  return (isa<arith::MulIOp, arith::AndIOp>(Op) ||
          (IsBit && isa<arith::OrIOp, arith::XOrIOp>(Op))) &&
         isLogic(Op->getOperand(0), HasOnes) &&
         isLogic(Op->getOperand(1), HasOnes);
}

/// Compute \p V, for which isLogic is true, for 64 bits at once. \p Words has
/// those that exist.
Value buildLogic(OpBuilder &B, Location Loc, Value V,
                 llvm::DenseMap<Value, Value> &Words) {
  if (Value Old = Words.lookup(V))
    return Old;
  Operation *Op = V.getDefiningOp();
  Value Out;
  if (IntegerAttr Attr; matchPattern(V, m_Constant(&Attr))) {
    Out = arith::ConstantIntOp::create(B, Loc,
                                       Attr.getValue().isZero() ? 0 : -1, 64);
  } else {
    Value X = buildLogic(B, Loc, Op->getOperand(0), Words);
    if (isa<arith::ExtUIOp>(Op))
      return Words[V] = X;
    Value Y = buildLogic(B, Loc, Op->getOperand(1), Words);
    if (isa<arith::OrIOp>(Op))
      Out = arith::OrIOp::create(B, Loc, X, Y);
    else if (isa<arith::XOrIOp>(Op))
      Out = arith::XOrIOp::create(B, Loc, X, Y);
    else
      Out = arith::AndIOp::create(B, Loc, X, Y);
  }
  return Words[V] = Out;
}

/// Products of matrices with single bits take words of 64 along the sum,
/// whatever dimension that is.
struct CountWords : OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp Op,
                                PatternRewriter &B) const final;
};

LogicalResult CountWords::matchAndRewrite(linalg::GenericOp Op,
                                          PatternRewriter &B) const {
  // Each bit has to be read so many times.
  constexpr int64_t Least = 8;

  if (Op.getNumReductionLoops() != 1 || Op.getNumDpsInits() != 1 ||
      !Op.hasPureTensorSemantics() || Op.getNumDpsInputs() == 0 ||
      !llvm::sys::IsLittleEndianHost || !hasKnownLoops(Op))
    return failure();
  SmallVector<unsigned> Reduced;
  Op.getReductionDims(Reduced);
  unsigned Along = Reduced[0];
  int64_t Length = Op.getStaticLoopRanges()[Along];
  if (Length < 64)
    return failure();

  // Bits after the end are 0, and must not become 1.
  Value Term = getAddend(Op);
  bool HasOnes = false;
  if (!Term || !isLogic(Term, HasOnes) || (HasOnes && Length % 64))
    return failure();

  AffineExpr Dim = B.getAffineDimExpr(Along);
  for (OpOperand *X : Op.getDpsInputOperands()) {
    AffineMap Map = Op.getMatchingIndexingMap(X);
    auto Ty = cast<RankedTensorType>(X->get().getType());
    if (!Ty.getElementType().isInteger(1) || !Map.isProjectedPermutation() ||
        !Map.getResultPosition(Dim) || Ty.getShape().back() % 64 ||
        getNumIterations(Op) / Ty.getNumElements() < Least)
      return failure();
  }

  Location Loc = Op.getLoc();
  SmallVector<Value> Inputs;
  SmallVector<AffineMap> Maps;
  for (OpOperand *X : Op.getDpsInputOperands()) {
    AffineMap Map = Op.getMatchingIndexingMap(X);
    unsigned At = *Map.getResultPosition(Dim);
    auto Ty = cast<RankedTensorType>(X->get().getType());
    SmallVector<int64_t> Shape;
    SmallVector<AffineExpr> Exprs;
    for (unsigned I = 0; I < Map.getNumResults(); ++I) {
      if (I == At)
        continue;
      Shape.push_back(Ty.getDimSize(I));
      Exprs.push_back(Map.getResult(I));
    }
    Shape.push_back(int64_t(llvm::divideCeil(Length, 64)));
    Exprs.push_back(Dim);
    Value Empty = tensor::EmptyOp::create(B, Loc, Shape, B.getI64Type());
    Inputs.push_back(
        WordsOp::create(B, Loc, Empty.getType(), X->get(), Empty, At)
            .getResult());
    Maps.push_back(AffineMap::get(Map.getNumDims(), 0, Exprs, B.getContext()));
  }
  Maps.push_back(Op.getMatchingIndexingMap(Op.getDpsInitOperand(0)));

  B.replaceOpWithNewOp<linalg::GenericOp>(
      Op, Op->getResultTypes(), Inputs, Op.getDpsInits(), Maps,
      Op.getIteratorTypesArray(),
      [&](OpBuilder &B, Location Loc, ValueRange Args) {
        llvm::DenseMap<Value, Value> Words;
        for (auto [Bit, Word] : llvm::zip(Op.getRegionInputArgs(), Args))
          Words[Bit] = Word;
        Value Bits = buildLogic(B, Loc, Term, Words);
        Value N = math::CtPopOp::create(B, Loc, Bits);
        unsigned Width = Term.getType().getIntOrFloatBitWidth();
        if (Width < 64)
          N = arith::TruncIOp::create(B, Loc, Term.getType(), N);
        else if (Width > 64)
          N = arith::ExtUIOp::create(B, Loc, Term.getType(), N);
        linalg::YieldOp::create(
            B, Loc, arith::AddIOp::create(B, Loc, Args.back(), N).getResult());
      });
  return success();
}

/// Counts of bits are 64 bits wide in the processor. Add them up like this, and
/// only make the sums smaller.
struct WidenCounts : OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp Op,
                                PatternRewriter &B) const final;
};

LogicalResult WidenCounts::matchAndRewrite(linalg::GenericOp Op,
                                           PatternRewriter &B) const {
  constexpr int64_t Least = 32;
  if (Op.getNumReductionLoops() != 1 || Op.getNumDpsInits() != 1 ||
      !Op.getNumParallelLoops() || !Op.hasPureTensorSemantics() ||
      !hasKnownLoops(Op))
    return failure();
  Value Init = Op.getDpsInits()[0], Term = getAddend(Op);
  auto Less = Term ? Term.getDefiningOp<arith::TruncIOp>() : nullptr;
  if (!Less || !Less.getIn().getDefiningOp<math::CtPopOp>() ||
      !Less.getIn().getType().isInteger(64))
    return failure();
  SmallVector<unsigned> Reduced;
  Op.getReductionDims(Reduced);
  AffineMap Map = Op.getMatchingIndexingMap(Op.getDpsInitOperand(0));
  if (Op.getStaticLoopRanges()[Reduced[0]] < Least ||
      Reduced[0] != Op.getNumLoops() - 1 ||
      Map != B.getMultiDimIdentityMap(Op.getNumLoops())
                 .getMajorSubMap(Op.getNumParallelLoops()))
    return failure();

  Location Loc = Op.getLoc();
  auto Ty = cast<RankedTensorType>(Init.getType());
  Value Zero = arith::ConstantIntOp::create(B, Loc, 0, 64);
  Value Empty = tensor::EmptyOp::create(B, Loc, Ty.getShape(), B.getI64Type());
  Value Start = linalg::FillOp::create(B, Loc, Zero, Empty).getResult(0);
  auto Wide = linalg::GenericOp::create(
      B, Loc, Start.getType(), Op.getDpsInputs(), Start,
      Op.getIndexingMapsArray(), Op.getIteratorTypesArray(),
      [&](OpBuilder &B, Location Loc, ValueRange Args) {
        IRMapping Map;
        Map.map(Op.getBlock()->getArguments(), Args);
        Value Old = Op.getRegionOutputArgs()[0];
        for (Operation &X : Op.getBlock()->without_terminator()) {
          if (&X != Less && !llvm::is_contained(X.getOperands(), Old))
            B.clone(X, Map);
        }
        Value V = Map.lookup(Less.getIn());
        linalg::YieldOp::create(
            B, Loc, arith::AddIOp::create(B, Loc, Args.back(), V).getResult());
      });

  unsigned Rank = unsigned(Ty.getRank());
  SmallVector<AffineMap> Maps(2, B.getMultiDimIdentityMap(Rank));
  SmallVector<utils::IteratorType> Loops(Rank, utils::IteratorType::parallel);
  auto Fill = Init.getDefiningOp<linalg::FillOp>();
  bool IsNew = Fill && matchPattern(Fill.getInputs()[0], m_Zero());
  Value Out = IsNew ? tensor::EmptyOp::create(B, Loc, Ty.getShape(),
                                              Ty.getElementType())
                          .getResult()
                    : Init;
  B.replaceOpWithNewOp<linalg::GenericOp>(
      Op, Ty, Wide.getResult(0), Out, Maps, Loops,
      [&](OpBuilder &B, Location Loc, ValueRange Args) {
        Value V = arith::TruncIOp::create(B, Loc, Ty.getElementType(), Args[0]);
        if (!IsNew)
          V = arith::AddIOp::create(B, Loc, Args[1], V);
        linalg::YieldOp::create(B, Loc, V);
      });
  return success();
}

struct CountBits : PassWrapper<CountBits, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CountBits)

  StringRef getArgument() const final { return "yo-count"; }
  StringRef getDescription() const final { return "Count bits in words"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<YoDialect, math::MathDialect>();
  }

  void runOnOperation() final {
    RewritePatternSet Set(&getContext());
    Set.add<CountWords>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(Set))))
      signalPassFailure();
  }
};

struct WidenSums : PassWrapper<WidenSums, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WidenSums)

  StringRef getArgument() const final { return "yo-widen"; }
  StringRef getDescription() const final { return "Add counts up as they are"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<linalg::LinalgDialect>();
  }

  void runOnOperation() final {
    RewritePatternSet Set(&getContext());
    Set.add<WidenCounts>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(Set))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createCountBitsPass() {
  return std::make_unique<CountBits>();
}

std::unique_ptr<Pass> createWidenSumsPass() {
  return std::make_unique<WidenSums>();
}

} // namespace yo
