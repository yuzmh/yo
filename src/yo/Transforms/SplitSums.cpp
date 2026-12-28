//===- SplitSums.cpp - Pieces of long sums --------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A sum with few results would keep one thread busy, and one item of a GPU. It
// is cut into pieces, which are added at the end. The length may be dynamic.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/Shapes.h"

using namespace mlir;

namespace yo {

namespace {

/// Return the loop of \p Sum that adds the neighbors of a row, if no operand
/// is read along the rows of the result.
std::optional<unsigned> findRowSum(linalg::GenericOp Sum) {
  AffineMap Out = Sum.getMatchingIndexingMap(Sum.getDpsInitOperand(0));
  std::optional<unsigned> Along;
  if (!Out.isProjectedPermutation())
    return {};
  for (OpOperand *X : Sum.getDpsInputOperands()) {
    AffineMap Map = Sum.getMatchingIndexingMap(X);
    if (!Map.isProjectedPermutation() || !Map.getNumResults())
      return {};
    unsigned Last = Map.getDimPosition(Map.getNumResults() - 1);
    if (Sum.getIteratorTypesArray()[Last] == utils::IteratorType::reduction)
      Along = Last;
    else if (Out.getNumResults() &&
             Last == Out.getDimPosition(Out.getNumResults() - 1))
      return {};
  }
  return Along;
}

/// Splits sums into pieces for the threads if they have few results, and into
/// lanes for the items of a GPU. The number of the pieces may be dynamic.
struct SumSplitter {
  /// How a dimension is cut: into Pieces, each with Rows of Lanes elements.
  /// Without pieces or lanes, these are null or 0.
  struct Cut {
    OpFoldResult Pieces, Rows;
    int64_t Lanes = 0;
  };

  func::FuncOp Func;
  bool IsGPU;
  SmallVector<linalg::GenericOp> Open;

  void run();
  void split(linalg::GenericOp Sum);
  OpFoldResult derive(OpBuilder &B, OpFoldResult Length, int64_t Divisor,
                      int64_t Factor, int64_t Keep);
  Value combine(OpBuilder &B, Location Loc, Operation *Combiner, Value Parts,
                unsigned Dim, Value Init);
  Value addPart(OpBuilder &B, linalg::GenericOp Sum, unsigned Dim,
                OpFoldResult Offset, OpFoldResult Size, const Cut &How,
                Value Init);
  Value addParts(OpBuilder &B, linalg::GenericOp Sum, unsigned Dim,
                 OpFoldResult Offset, OpFoldResult Size, const Cut &How,
                 Operation *Combiner, Value Init);
};

/// Return \p Length / \p Divisor * \p Factor + \p Length * \p Keep. If it is
/// dynamic, the launch computes it.
OpFoldResult SumSplitter::derive(OpBuilder &B, OpFoldResult Length,
                                 int64_t Divisor, int64_t Factor,
                                 int64_t Keep) {
  if (auto N = getConstantIntValue(Length))
    return B.getIndexAttr(*N / Divisor * Factor + *N * Keep);
  return addDerivedLength(Func, getLengthOf(cast<Value>(Length)), Divisor,
                          Factor, Keep);
}

/// Return the results of \p Combiner along the dimension \p Dim of \p Parts, on
/// top of \p Init.
Value SumSplitter::combine(OpBuilder &B, Location Loc, Operation *Combiner,
                           Value Parts, unsigned Dim, Value Init) {
  unsigned Rank = unsigned(cast<ShapedType>(Parts.getType()).getRank());
  AffineMap All = B.getMultiDimIdentityMap(Rank);
  SmallVector<utils::IteratorType> Kinds(Rank, utils::IteratorType::parallel);
  Kinds[Dim] = utils::IteratorType::reduction;
  auto Sum = linalg::GenericOp::create(
      B, Loc, Init.getType(), Parts, Init,
      ArrayRef<AffineMap>{All, All.dropResult(Dim)}, Kinds,
      [&](OpBuilder &B, Location Loc, ValueRange Args) {
        Operation *Add = B.clone(*Combiner);
        Add->setOperands({Args[1], Args[0]});
        linalg::YieldOp::create(B, Loc, Add->getResults());
      });
  // There may still be many pieces.
  if (hasKnownLoops(Sum))
    Open.push_back(Sum);
  return Sum.getResult(0);
}

/// Add the sum of \p Sum over the \p Size elements after \p Offset of the
/// dimension \p Dim, on top of \p Init. The result has one element for each
/// piece, which is its first dimension, and each lane, which is its last one.
Value SumSplitter::addPart(OpBuilder &B, linalg::GenericOp Sum, unsigned Dim,
                           OpFoldResult Offset, OpFoldResult Size,
                           const Cut &How, Value Init) {
  Location Loc = Sum.getLoc();
  const unsigned First = How.Pieces ? 1 : 0;
  const unsigned Lane = Sum.getNumLoops() + First;
  const unsigned Loops = Lane + (How.Lanes ? 1 : 0);
  auto Move = [&](AffineMap Map) {
    return AffineMap::get(Loops, 0, Map.shiftDims(First).getResults(),
                          B.getContext());
  };

  SmallVector<OpFoldResult> Shape;
  if (How.Pieces)
    Shape.push_back(How.Pieces);
  Shape.push_back(How.Rows);
  if (How.Lanes)
    Shape.push_back(B.getIndexAttr(How.Lanes));

  SmallVector<Value> Inputs;
  SmallVector<AffineMap> Maps;
  for (OpOperand *X : Sum.getDpsInputOperands()) {
    AffineMap Old = Sum.getMatchingIndexingMap(X);
    auto At = Old.getResultPosition(B.getAffineDimExpr(Dim));
    AffineMap Map = Move(Old);
    if (!At) {
      Inputs.push_back(X->get());
      Maps.push_back(Map);
      continue;
    }

    SmallVector<OpFoldResult> Sizes = findLengths(X->get());
    SmallVector<OpFoldResult> Offsets(Sizes.size(), B.getIndexAttr(0));
    SmallVector<OpFoldResult> Ones(Sizes.size(), B.getIndexAttr(1));
    Offsets[*At] = Offset;
    Sizes[*At] = Size;
    Value Part =
        tensor::ExtractSliceOp::create(B, Loc, X->get(), Offsets, Sizes, Ones);
    if (Shape.size() > 1) {
      SmallVector<ReassociationIndices> Groups;
      int64_t Next = 0;
      for (unsigned I = 0; I < Sizes.size(); ++I) {
        int64_t Count = I == *At ? int64_t(Shape.size()) : 1;
        Groups.push_back(llvm::to_vector(llvm::seq(Next, Next + Count)));
        Next += Count;
      }
      Sizes.erase(Sizes.begin() + *At);
      Sizes.insert(Sizes.begin() + *At, Shape.begin(), Shape.end());
      if (How.Lanes)
        Map = Map.insertResult(B.getAffineDimExpr(Lane), *At + 1);
      if (How.Pieces)
        Map = Map.insertResult(B.getAffineDimExpr(0), *At);

      SmallVector<int64_t> Known;
      SmallVector<Value> Dynamic;
      dispatchIndexOpFoldResults(Sizes, Dynamic, Known);
      Part = tensor::ExpandShapeOp::create(
          B, Loc,
          RankedTensorType::get(Known, getElementTypeOrSelf(Part.getType())),
          Part, Groups, Sizes);
    }
    Inputs.push_back(Part);
    Maps.push_back(Map);
  }

  AffineMap Out = Move(Sum.getMatchingIndexingMap(Sum.getDpsInitOperand(0)));
  SmallVector<utils::IteratorType> Kinds = Sum.getIteratorTypesArray();
  if (How.Lanes) {
    Out = Out.insertResult(B.getAffineDimExpr(Lane), Out.getNumResults());
    Kinds.push_back(utils::IteratorType::parallel);
  }
  if (How.Pieces) {
    Out = Out.insertResult(B.getAffineDimExpr(0), 0);
    Kinds.insert(Kinds.begin(), utils::IteratorType::parallel);
  }
  Maps.push_back(Out);
  auto New = linalg::GenericOp::create(B, Loc, Init.getType(), Inputs, Init,
                                       Maps, Kinds);
  IRMapping Map;
  Sum.getRegion().cloneInto(&New.getRegion(), Map);

  // The body may compute with the number of the element.
  OpBuilder Inner(B.getContext());
  for (auto Index :
       llvm::to_vector(New.getBlock()->getOps<linalg::IndexOp>())) {
    unsigned Old = unsigned(Index.getDim());
    Index.setDim(Old + First);
    if (Old != Dim)
      continue;
    Inner.setInsertionPointAfter(Index);
    AffineExpr Place = B.getAffineDimExpr(0) * std::max<int64_t>(How.Lanes, 1) +
                       B.getAffineSymbolExpr(0);
    SmallVector<OpFoldResult> Values = {Index.getResult()};
    if (How.Lanes) {
      Values.push_back(linalg::IndexOp::create(Inner, Loc, Lane).getResult());
      Place = Place + B.getAffineDimExpr(1);
    }
    if (How.Pieces) {
      Place = Place + B.getAffineDimExpr(unsigned(Values.size())) *
                          (*getConstantIntValue(How.Rows) *
                           std::max<int64_t>(How.Lanes, 1));
      Values.push_back(linalg::IndexOp::create(Inner, Loc, 0).getResult());
    }
    AffineMap Whole = AffineMap::get(unsigned(Values.size()), 1, Place);
    Values.push_back(Offset);
    SmallVector<Value> Operands =
        getValueOrCreateConstantIndexOp(Inner, Loc, Values);
    Value V = affine::AffineApplyOp::create(Inner, Loc, Whole, Operands);
    Index.getResult().replaceAllUsesExcept(V, V.getDefiningOp());
  }
  return New.getResult(0);
}

/// Like addPart(), but combine the lanes and pieces again with \p Combiner.
Value SumSplitter::addParts(OpBuilder &B, linalg::GenericOp Sum, unsigned Dim,
                            OpFoldResult Offset, OpFoldResult Size,
                            const Cut &How, Operation *Combiner, Value Init) {
  Location Loc = Sum.getLoc();
  Value Neutral =
      arith::ConstantOp::create(B, Loc, *arith::getNeutralElement(Combiner));
  auto GetStart = [&](ArrayRef<OpFoldResult> Shape) -> Value {
    Value Empty = tensor::EmptyOp::create(B, Loc, Shape,
                                          getElementTypeOrSelf(Init.getType()));
    return linalg::FillOp::create(B, Loc, Neutral, Empty).getResult(0);
  };

  SmallVector<OpFoldResult> Shape = findLengths(Init);
  if (How.Pieces)
    Shape.insert(Shape.begin(), How.Pieces);
  SmallVector<OpFoldResult> Wide = Shape;
  if (How.Lanes)
    Wide.push_back(B.getIndexAttr(How.Lanes));
  Value Parts = addPart(B, Sum, Dim, Offset, Size, How, GetStart(Wide));
  if (How.Lanes)
    Parts = combine(B, Loc, Combiner, Parts, unsigned(Shape.size()),
                    How.Pieces ? GetStart(Shape) : Init);
  if (How.Pieces)
    Parts = combine(B, Loc, Combiner, Parts, 0, Init);
  return Parts;
}

void SumSplitter::split(linalg::GenericOp Sum) {
  if (Sum.getNumDpsInits() != 1 || !Sum.getNumReductionLoops() ||
      !Sum.hasPureTensorSemantics())
    return;
  SmallVector<unsigned> Parallel, Reduced;
  Sum.getParallelDims(Parallel);
  Sum.getReductionDims(Reduced);
  SmallVector<int64_t> Loops = getLoopSizes(Sum);
  int64_t Results = 1;
  for (unsigned Dim : Parallel)
    Results *= Loops[Dim];

  const bool IsKnown = hasKnownLoops(Sum);
  SmallVector<OpFoldResult> Lengths = findLoopLengths(Sum);
  auto IsDynamic = [&](unsigned Dim) {
    auto V = dyn_cast<Value>(Lengths[Dim]);
    return V && getLengthOf(V);
  };
  // Enough independent results keep all threads busy.
  const bool IsFew = Results < (IsGPU && IsKnown ? 4096 : 16);

  // The items of a wave read at the same time. So if a sum goes along a row,
  // each of them adds every 32nd element, and together they read whole cache
  // lines.
  constexpr int64_t Width = 32, Least = 512;
  std::optional<unsigned> Dim = IsGPU ? findRowSum(Sum) : std::nullopt;
  if (Dim && !IsDynamic(*Dim) && (!IsKnown || Loops[*Dim] < Least))
    Dim = {};
  int64_t Lanes = Dim ? Width : 0, Length = 0;
  if (Dim) {
    // One thread for each sum is enough for a wave of them.
    if (IsKnown ? Loops[*Dim] >= 512 * Width : IsFew)
      Length = 256 * Width;
  } else if (IsFew && IsKnown) {
    Dim = *llvm::max_element(
        Reduced, [&](unsigned X, unsigned Y) { return Loops[X] < Loops[Y]; });
    int64_t N = Loops[*Dim];
    if (IsGPU)
      Length = N >= Least ? 256 : 0;
    else if (getNumIterations(Sum) >= 1 << 17 && N >= 32) // Else it is short.
      Length = N >= 64 * 4096 ? N / 64 / 256 * 256 : (N + 31) / 32;
  } else if (IsFew) {
    auto At = llvm::find_if(Reduced, IsDynamic);
    if (At == Reduced.end())
      return;
    Dim = *At;
    Lanes = IsGPU ? Width : 0;
    Length = IsGPU ? 256 * Width : 16384;
  }

  // Each operand has to have a dimension for the loop, or none that uses it.
  SmallVector<Operation *, 4> Combiners;
  if ((!Length && !Lanes) ||
      llvm::any_of(Sum.getIndexingMapsArray(),
                   [&](AffineMap Map) {
                     return llvm::count_if(Map.getResults(),
                                           [&](AffineExpr X) {
                                             return X.isFunctionOfDim(*Dim);
                                           }) !=
                            (Map.getResultPosition(
                                 getAffineDimExpr(*Dim, Sum.getContext()))
                                 ? 1
                                 : 0);
                   }) ||
      !matchReduction(Sum.getRegionOutputArgs(), 0, Combiners) ||
      Combiners.size() != 1 || !arith::getNeutralElement(Combiners[0]))
    return;

  OpBuilder B(Sum);
  Value All = Sum.getDpsInits()[0];
  OpFoldResult Offset = B.getIndexAttr(0), Rest = Lengths[*Dim];
  if (Length) {
    Cut How{derive(B, Rest, Length, 1, 0),
            B.getIndexAttr(Length / std::max<int64_t>(Lanes, 1)), Lanes};
    OpFoldResult Whole = derive(B, Rest, Length, Length, 0);
    All = addParts(B, Sum, *Dim, Offset, Whole, How, Combiners[0], All);
    Offset = Whole;
    Rest = derive(B, Rest, Length, -Length, 1);
  }
  // What is left over is still long for one item.
  if (Lanes && getConstantIntValue(Rest).value_or(Least) >= Least) {
    Cut How{{}, derive(B, Rest, Width, 1, 0), Lanes};
    All = addParts(B, Sum, *Dim, Offset, derive(B, Rest, Width, Width, 0), How,
                   Combiners[0], All);
    Offset = derive(B, Lengths[*Dim], Width, Width, 0);
    Rest = derive(B, Rest, Width, -Width, 1);
  }
  if (!isConstantIntValue(Rest, 0))
    All = addPart(B, Sum, *Dim, Offset, Rest, {{}, Rest}, All);
  Sum.getResult(0).replaceAllUsesWith(All);
  Sum.erase();
}

void SumSplitter::run() {
  Func.walk([&](linalg::GenericOp Op) { Open.push_back(Op); });
  while (!Open.empty())
    split(Open.pop_back_val());
}

struct SplitSums : PassWrapper<SplitSums, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SplitSums)

  TargetInfo Target;

  explicit SplitSums(const TargetInfo &Target) : Target(Target) {}

  StringRef getArgument() const final { return "yo-sums"; }
  StringRef getDescription() const final { return "Cut long sums into pieces"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<affine::AffineDialect>();
  }

  void runOnOperation() final {
    resolveLengths(getOperation());
    SumSplitter{getOperation(), Target.IsGPU, {}}.run();
  }
};

} // namespace

std::unique_ptr<Pass> createSplitSumsPass(const TargetInfo &Target) {
  return std::make_unique<SplitSums>(Target);
}

} // namespace yo
