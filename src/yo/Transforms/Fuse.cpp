//===- Fuse.cpp - Join computations ---------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A tensor that is only read once does not need memory: its computation moves
// into the loops of its reader. MLIR does the rewrite, and this file decides
// when it pays.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/Shapes.h"
#include "llvm/Support/SwapByteOrder.h"

using namespace mlir;

namespace yo {

namespace {

/// Return how often the body of \p Op runs, or what is likely.
int64_t getNumIterations(linalg::LinalgOp Op) {
  int64_t Runs = 1;
  for (int64_t N : getLoopSizes(Op))
    Runs *= N;

  return Runs;
}

/// Return about how many cycles an element of \p Op takes to compute.
int64_t getCost(linalg::LinalgOp Op) {
  int64_t Cost = 0;

  for (Operation &X : Op.getBlock()->without_terminator()) {
    if (isa<math::MathDialect>(X.getDialect()) && !isa<math::AbsFOp>(X))
      Cost += 20;
    else if (isa<arith::DivFOp, arith::RemFOp, arith::DivSIOp, arith::DivUIOp,
                 arith::RemSIOp, arith::RemUIOp>(X))
      Cost += 10;
    else if (isa<tensor::ExtractOp>(X))
      Cost += 4;
    else
      Cost += 1;
  }

  return Cost;
}

/// Return whether the producer of \p Operand should move into its reader.
bool shouldFuse(OpOperand *Operand) {
  auto Maker = Operand->get().getDefiningOp<linalg::LinalgOp>();
  auto Reader = cast<linalg::LinalgOp>(Operand->getOwner());

  // A load and a store take about as long as this much computation.
  constexpr int64_t Memory = 4;

  // More operands than this do not fit into the registers.
  constexpr int64_t Most = 12;

  if (!Maker || Maker.getNumDpsInputs() + Reader.getNumDpsInputs() > Most)
    return false;

  int64_t Uses = std::distance(Maker->use_begin(), Maker->use_end());
  int64_t Again =
      std::max(getNumIterations(Reader) / getNumIterations(Maker), int64_t(1));

  if (Uses * Again == 1)
    return true;

  // A product that reads each element many times would compute it as often in
  // its innermost loop, where only conversions are free.
  constexpr int64_t Many = 16;
  if (Again >= Many && Reader.getNumReductionLoops() &&
      llvm::any_of(Maker.getBlock()->without_terminator(), [](Operation &X) {
        return !isa<CastOpInterface, arith::ConstantOp>(X);
      }))
    return false;
  return getCost(Maker) <= Memory;
}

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

/// Splits reductions that would leave threads without work.
struct SplitLongReduction : RewritePattern {
  const TargetInfo &Target;

  SplitLongReduction(MLIRContext *C, const TargetInfo &Target)
      : RewritePattern(MatchAnyOpTypeTag(), 1, C), Target(Target) {}

  /// Return the length of the pieces of a loop with \p N iterations, or 0 if it
  /// should stay as it is. \p Runs is how often the whole body runs.
  int64_t piece(int64_t N, int64_t Runs) const {
    if (Target.IsGPU)
      return N >= 512 ? 256 : 0;

    // Smaller sums finish before other threads wake up.
    if (Runs < (1 << 17) || N < 32)
      return 0;

    return N >= 64 * 4096 ? N / 64 / 256 * 256 : (N + 31) / 32;
  }

  LogicalResult matchAndRewrite(Operation *Op, PatternRewriter &B) const final {
    auto Sum = dyn_cast<linalg::GenericOp>(Op);
    if (!Sum || Sum.getNumDpsInits() != 1 || Sum.getNumReductionLoops() == 0 ||
        !Sum.hasPureTensorSemantics())
      return failure();
    if (Target.IsGPU && succeeded(splitLanes(B, Sum)))
      return success();

    SmallVector<int64_t> Loops = Sum.getStaticLoopRanges();
    SmallVector<unsigned> Parallel;
    SmallVector<unsigned> Reduced;
    Sum.getParallelDims(Parallel);
    Sum.getReductionDims(Reduced);

    if (!hasKnownLoops(Sum))
      return failure();
    int64_t Threads = 1;
    for (unsigned I : Parallel)
      Threads *= Loops[I];

    // Enough independent results keep all threads busy.
    if (Threads >= (Target.IsGPU ? 4096 : 16))
      return failure();

    unsigned Dim = *llvm::max_element(
        Reduced, [&](unsigned A, unsigned C) { return Loops[A] < Loops[C]; });
    int64_t Length = piece(Loops[Dim], getNumIterations(Sum));
    if (!Length)
      return failure();

    return split(B, Sum, Dim, Loops[Dim], Length, /*Lanes=*/false);
  }

  LogicalResult splitLanes(PatternRewriter &B, linalg::GenericOp Sum) const;

  /// Split the dimension \p Dim of \p Sum with \p N elements. The pieces have
  /// \p Length neighbors, or with \p Lanes, elements that are \p Length apart.
  LogicalResult split(PatternRewriter &B, linalg::GenericOp Sum, unsigned Dim,
                      int64_t N, int64_t Length, bool Lanes) const {
    int64_t Whole = N / Length * Length;

    // What is left over continues the result of the pieces.
    if (Whole != N) {
      auto Parts = linalg::splitOp(B, cast<TilingInterface>(Sum.getOperation()),
                                   Dim, B.getIndexAttr(Whole));
      Sum = dyn_cast_or_null<linalg::GenericOp>(Parts.first.getOperation());
      if (!Sum)
        return failure();
      B.setInsertionPoint(Sum);
    }

    auto Control = [&](linalg::LinalgOp) {
      // The new loop comes first, so that a piece is contiguous. Lanes are the
      // last dimension, and so contiguous in the result too.
      linalg::SplitReductionOptions Options;
      Options.ratio = Lanes ? Length : Whole / Length;
      Options.index = Lanes ? Sum.getNumParallelLoops() : 0;
      Options.innerParallel = Lanes;

      return Options;
    };

    // What is cut off stays so, even if MLIR cannot split this operation.
    LogicalResult Done = linalg::splitReduction(B, Sum, Control);
    return Whole != N ? success() : Done;
  }
};

/// The items of a wave read at the same time. So if a sum goes along a row,
/// each of them adds every 32nd element, and together they read whole cache
/// lines.
LogicalResult SplitLongReduction::splitLanes(PatternRewriter &B,
                                             linalg::GenericOp Sum) const {
  constexpr int64_t Lanes = 32, Least = 512;
  // One thread for each sum is enough for a wave of them.
  constexpr int64_t Piece = 256 * Lanes;

  std::optional<unsigned> Along = findRowSum(Sum);
  SmallVector<int64_t> Loops = Sum.getStaticLoopRanges();
  if (!Along || Loops[*Along] < Least)
    return failure();
  // Pieces that waves can share come first.
  if (Loops[*Along] >= 2 * Piece)
    return split(B, Sum, *Along, Loops[*Along], Piece, /*Lanes=*/false);
  return split(B, Sum, *Along, Loops[*Along], Lanes, /*Lanes=*/true);
}

/// Splits sums over an unknown length into pieces for the threads if they have
/// few results, and into lanes for the items of a GPU. The number of the pieces
/// is unknown too.
struct UnknownSumSplitter {
  /// How a dimension is cut: into Pieces, each with Rows of Lanes elements.
  /// Without pieces or lanes, these are null or 0.
  struct Cut {
    OpFoldResult Pieces, Rows;
    int64_t Lanes = 0;
  };

  func::FuncOp Func;
  bool IsGPU;

  void run();
  void split(linalg::GenericOp Sum);
  Value addPart(OpBuilder &B, linalg::GenericOp Sum, unsigned Dim,
                OpFoldResult Offset, OpFoldResult Size, const Cut &How,
                Value Init);
  Value addParts(OpBuilder &B, linalg::GenericOp Sum, unsigned Dim,
                 OpFoldResult Offset, OpFoldResult Size, const Cut &How,
                 Operation *Combiner, Value Init);
};

/// Return the results of \p Combiner along the dimension \p Dim of \p Parts, on
/// top of \p Init.
Value combine(OpBuilder &B, Location Loc, Operation *Combiner, Value Parts,
              unsigned Dim, Value Init) {
  unsigned Rank = unsigned(cast<ShapedType>(Parts.getType()).getRank());
  AffineMap All = B.getMultiDimIdentityMap(Rank);
  SmallVector<utils::IteratorType> Kinds(Rank, utils::IteratorType::parallel);
  Kinds[Dim] = utils::IteratorType::reduction;
  return linalg::GenericOp::create(
             B, Loc, Init.getType(), Parts, Init,
             ArrayRef<AffineMap>{All, All.dropResult(Dim)}, Kinds,
             [&](OpBuilder &B, Location Loc, ValueRange Args) {
               Operation *Add = B.clone(*Combiner);
               Add->setOperands({Args[1], Args[0]});
               linalg::YieldOp::create(B, Loc, Add->getResults());
             })
      .getResult(0);
}

/// Add the sum of \p Sum over the \p Size elements after \p Offset of the
/// dimension \p Dim, on top of \p Init. The result has one element for each
/// piece, which is its first dimension, and each lane, which is its last one.
Value UnknownSumSplitter::addPart(OpBuilder &B, linalg::GenericOp Sum,
                                  unsigned Dim, OpFoldResult Offset,
                                  OpFoldResult Size, const Cut &How,
                                  Value Init) {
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
      SmallVector<Value> Unknown;
      dispatchIndexOpFoldResults(Sizes, Unknown, Known);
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
  return New.getResult(0);
}

/// Like addPart(), but combine the lanes and pieces again with \p Combiner.
Value UnknownSumSplitter::addParts(OpBuilder &B, linalg::GenericOp Sum,
                                   unsigned Dim, OpFoldResult Offset,
                                   OpFoldResult Size, const Cut &How,
                                   Operation *Combiner, Value Init) {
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

void UnknownSumSplitter::split(linalg::GenericOp Sum) {
  constexpr int64_t MostResults = 16;
  if (Sum.getNumDpsInits() != 1 || !Sum.getNumReductionLoops() ||
      !Sum.hasPureTensorSemantics() || Sum.hasIndexSemantics() ||
      !llvm::all_of(Sum.getIndexingMapsArray(),
                    [](AffineMap Map) { return Map.isProjectedPermutation(); }))
    return;
  SmallVector<unsigned> Parallel, Reduced;
  Sum.getParallelDims(Parallel);
  Sum.getReductionDims(Reduced);
  SmallVector<int64_t> Ranges = Sum.getStaticLoopRanges();
  int64_t Results = 1;
  for (unsigned Dim : Parallel)
    Results *= getLikelySize(Ranges[Dim]);

  SmallVector<OpFoldResult> Lengths = findLoopLengths(Sum);
  auto GetUnknown = [&](unsigned Loop) {
    auto V = dyn_cast<Value>(Lengths[Loop]);
    return V ? getLengthOf(V) : 0;
  };
  std::optional<unsigned> Dim;
  bool IsFew = Results < MostResults;
  if (IsFew) {
    auto At = llvm::find_if(Reduced, GetUnknown);
    if (At != Reduced.end())
      Dim = *At;
  } else if (IsGPU) {
    // Many rows keep all threads busy, but still need lanes.
    Dim = findRowSum(Sum);
    if (Dim && !GetUnknown(*Dim))
      return;
  }
  SmallVector<Operation *, 4> Combiners;
  if (!Dim || !matchReduction(Sum.getRegionOutputArgs(), 0, Combiners) ||
      Combiners.size() != 1 || !arith::getNeutralElement(Combiners[0]))
    return;

  // A thread of a CPU needs more elements than an item of a GPU, of which 32
  // read neighbors at the same time.
  OpBuilder B(Sum);
  constexpr int64_t Lanes = 32;
  const int64_t Length = IsGPU ? 256 * Lanes : 16384;
  int64_t N = GetUnknown(*Dim);
  Value All = Sum.getDpsInits()[0];
  OpFoldResult Offset = B.getIndexAttr(0), Rest = Lengths[*Dim];
  if (IsFew) {
    Value Pieces = addDerivedLength(Func, N, Length, 1, 0);
    Value Whole = addDerivedLength(Func, N, Length, Length, 0);
    Cut How{Pieces, B.getIndexAttr(IsGPU ? Length / Lanes : Length),
            IsGPU ? Lanes : 0};
    All = addParts(B, Sum, *Dim, Offset, Whole, How, Combiners[0], All);
    Offset = Whole;
    Rest = addDerivedLength(Func, N, Length, -Length, 1);
  }
  if (IsGPU) {
    // What is left over is still long for one item.
    int64_t Left = getLengthOf(cast<Value>(Rest));
    Value Rows = addDerivedLength(Func, Left, Lanes, 1, 0);
    Value Size = addDerivedLength(Func, Left, Lanes, Lanes, 0);
    All = addParts(B, Sum, *Dim, Offset, Size, {{}, Rows, Lanes}, Combiners[0],
                   All);
    Offset = addDerivedLength(Func, N, Lanes, Lanes, 0);
    Rest = addDerivedLength(Func, N, Lanes, -Lanes, 1);
  }
  All = addPart(B, Sum, *Dim, Offset, Rest, {{}, Rest}, All);
  Sum.getResult(0).replaceAllUsesWith(All);
  Sum.erase();
}

void UnknownSumSplitter::run() {
  if (!Func->hasAttr(mark::Sizes))
    return;
  SmallVector<linalg::GenericOp> All;
  Func.walk([&](linalg::GenericOp Op) { All.push_back(Op); });
  for (linalg::GenericOp Op : All)
    split(Op);
}

/// Return whether MLIR can make vectors of the body of \p Op.
bool isPlain(linalg::GenericOp Op) {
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
                                PatternRewriter &B) const final {
    if (!Op.getNumReductionLoops() || Op.getNumDpsInits() != 1 ||
        !Op.hasPureTensorSemantics() || !isPlain(Op))
      return failure();

    AffineMap Out = Op.getMatchingIndexingMap(Op.getDpsInitOperand(0));
    if (!Out.getNumResults() || !Out.isProjectedPermutation())
      return failure();
    unsigned Wide = Out.getDimPosition(Out.getNumResults() - 1);
    if (getLoopSizes(Op)[Wide] < 8)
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

/// A sum of bits is a count of those that are 1. So products of matrices with
/// single bits take words of 64 along the sum, whatever dimension that is.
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

/// Sums over several axes of a product, which all operands have next to each
/// other, are one longer sum.
struct JoinSums : OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp Op,
                                PatternRewriter &B) const final {
    if (Op.getNumReductionLoops() < 2 || Op.getNumDpsInputs() < 2 ||
        Op.getNumDpsInits() != 1 || !Op.getNumParallelLoops() ||
        !Op.hasPureTensorSemantics() || !isPlain(Op))
      return failure();
    SmallVector<unsigned> Reduced;
    Op.getReductionDims(Reduced);
    for (size_t I = 0; I + 1 < Reduced.size(); ++I) {
      ReassociationIndices Pair = {int64_t(Reduced[I]),
                                   int64_t(Reduced[I + 1])};
      if (Pair[1] != Pair[0] + 1 ||
          !linalg::areDimSequencesPreserved(Op.getIndexingMapsArray(), Pair))
        continue;
      auto Done = linalg::collapseOpIterationDims(Op, Pair, B);
      if (failed(Done))
        return failure();
      B.replaceOp(Op, Done->results);
      return success();
    }
    return failure();
  }
};

/// Large products read one operand again for each block of rows. This one is
/// copied once, to panels as wide as the registers: its first dimensions count
/// them, and the last one is that of the vectors. All threads share the copy.
struct MakePanels : OpRewritePattern<linalg::GenericOp> {
  const TargetInfo &Target;

  MakePanels(MLIRContext *C, const TargetInfo &Target)
      : OpRewritePattern(C, /*benefit=*/3), Target(Target) {}

  LogicalResult matchAndRewrite(linalg::GenericOp Op,
                                PatternRewriter &B) const final;
};

LogicalResult MakePanels::matchAndRewrite(linalg::GenericOp Op,
                                          PatternRewriter &B) const {
  if (Op.getNumReductionLoops() != 1 || Op.getNumParallelLoops() < 2 ||
      Op.getNumDpsInits() != 1 || Op.getNumDpsInputs() != 2 ||
      !Op.hasPureTensorSemantics() || !isPlain(Op) || !hasKnownLoops(Op))
    return failure();
  AffineMap Out = Op.getMatchingIndexingMap(Op.getDpsInitOperand(0));
  if (!Out.isProjectedPermutation() ||
      Out.getNumResults() != Op.getNumParallelLoops())
    return failure();

  // The results have the rows first, and the vectors last.
  SmallVector<unsigned> Reduced;
  Op.getReductionDims(Reduced);
  unsigned Rank = Out.getNumResults(), Deep = Reduced[0];
  unsigned Tall = Out.getDimPosition(0), Wide = Out.getDimPosition(Rank - 1);
  SmallVector<int64_t> Sizes = Op.getStaticLoopRanges();
  int64_t Width =
      2 * Target.VectorBits /
      getElementTypeOrSelf(Op.getDpsInits()[0]).getIntOrFloatBitWidth();
  if (!Width || Sizes[Wide] % Width || Sizes[Wide] < 2 * Width)
    return failure();

  // One operand has the rows, and the other one all the rest.
  OpOperand *Shared = nullptr;
  for (OpOperand *X : Op.getDpsInputOperands()) {
    AffineMap Map = Op.getMatchingIndexingMap(X);
    bool HasRows = Map.isFunctionOfDim(Tall);
    if (!Map.isProjectedPermutation() || !Map.isFunctionOfDim(Deep) ||
        Map.getNumResults() != (HasRows ? 2 : Rank))
      return failure();
    if (HasRows)
      continue;
    if (Shared)
      return failure();
    Shared = X;
  }
  if (!Shared)
    return failure();
  auto Ty = cast<RankedTensorType>(Shared->get().getType());
  int64_t Bits = Ty.getElementTypeBitWidth();
  if (Bits < 8)
    return failure();

  // Rows and sums have to be long enough to pay for the copy. This takes less
  // if the operand does not fit into the second cache.
  int64_t Bytes = Ty.getNumElements() * Bits / 8, L2 = int64_t(Target.L2Bytes);
  int64_t Least = Bytes > L2 ? 96 : 192;
  if (Bytes < L2 / 2 || Sizes[Tall] < Least || Sizes[Deep] < Least)
    return failure();

  // The new loops: rows, what counts panels, vectors, and the sum. The last
  // of the panels and the vectors were one dimension.
  Location Loc = Op.getLoc();
  MLIRContext *C = B.getContext();
  unsigned NumLoops = Rank + 2;
  AffineExpr Panel = B.getAffineDimExpr(Rank - 1);
  AffineExpr Lane = B.getAffineDimExpr(Rank),
             Sum = B.getAffineDimExpr(Rank + 1);
  SmallVector<AffineExpr> Dims(Rank + 1);
  for (unsigned I = 0; I + 1 < Rank; ++I)
    Dims[Out.getDimPosition(I)] = B.getAffineDimExpr(I);
  Dims[Wide] = Panel * Width + Lane;
  Dims[Deep] = Sum;

  // The copy has the same loops without the rows, and the sum before the
  // vectors.
  SmallVector<int64_t> Shape;
  SmallVector<AffineExpr> To;
  for (unsigned I = 1; I + 1 < Rank; ++I) {
    Shape.push_back(Sizes[Out.getDimPosition(I)]);
    To.push_back(B.getAffineDimExpr(I));
  }
  Shape.append({Sizes[Wide] / Width, Sizes[Deep], Width});
  To.append({Panel, Sum, Lane});
  auto GetPlace = [&](AffineExpr Loop) {
    return B.getAffineDimExpr(unsigned(llvm::find(To, Loop) - To.begin()));
  };

  AffineMap Old = Op.getMatchingIndexingMap(Shared);
  SmallVector<int64_t> Cut;
  SmallVector<ReassociationIndices> Groups;
  SmallVector<AffineExpr> From;
  for (unsigned I = 0; I < Rank; ++I) {
    unsigned Dim = Old.getDimPosition(I);
    Groups.push_back({int64_t(Cut.size())});
    if (Dim == Wide) {
      Groups.back().push_back(int64_t(Cut.size()) + 1);
      Cut.append({Sizes[Wide] / Width, Width});
      From.append({GetPlace(Panel), GetPlace(Lane)});
      continue;
    }
    Cut.push_back(Sizes[Dim]);
    From.push_back(GetPlace(Dims[Dim]));
  }
  Type Element = Ty.getElementType();
  Value Parts = tensor::ExpandShapeOp::create(
      B, Loc, RankedTensorType::get(Cut, Element), Shared->get(), Groups);
  Value Empty = tensor::EmptyOp::create(B, Loc, Shape, Element);
  Value Panels = linalg::GenericOp::create(
                     B, Loc, Empty.getType(), Parts, Empty,
                     ArrayRef<AffineMap>{AffineMap::get(Rank + 1, 0, From, C),
                                         B.getMultiDimIdentityMap(Rank + 1)},
                     SmallVector<utils::IteratorType>(
                         Rank + 1, utils::IteratorType::parallel),
                     [](OpBuilder &B, Location Loc, ValueRange Args) {
                       linalg::YieldOp::create(B, Loc, Args[0]);
                     })
                     .getResult(0);

  SmallVector<Value> Inputs(Op.getDpsInputs());
  SmallVector<AffineMap> Maps;
  for (AffineMap Map : Op.getIndexingMapsArray())
    Maps.push_back(Map.replaceDimsAndSymbols(Dims, {}, NumLoops, 0));
  Inputs[Shared->getOperandNumber()] = Panels;
  Maps[Shared->getOperandNumber()] = AffineMap::get(NumLoops, 0, To, C);
  SmallVector<utils::IteratorType> Loops(NumLoops,
                                         utils::IteratorType::parallel);
  Loops.back() = utils::IteratorType::reduction;
  auto New = linalg::GenericOp::create(B, Loc, Op->getResultTypes(), Inputs,
                                       Op.getDpsInits(), Maps, Loops);
  B.inlineRegionBefore(Op.getRegion(), New.getRegion(),
                       New.getRegion().begin());
  B.replaceOp(Op, New);
  return success();
}

/// Return the only kind of conversion that uses \p V, or null. It has to make
/// whole bytes at least.
Operation *getOnlyExtension(Value V) {
  if (V.use_empty())
    return nullptr;
  Operation *First = *V.user_begin();

  return isa<arith::ExtSIOp, arith::ExtUIOp>(First) &&
                 llvm::all_of(V.getUsers(),
                              [&](Operation *User) {
                                return User->getName() == First->getName() &&
                                       User->getResult(0)
                                               .getType()
                                               .getIntOrFloatBitWidth() >= 8;
                              })
             ? First
             : nullptr;
}

LogicalResult PrepareOperand::prepare(linalg::GenericOp Op, OpOperand *X,
                                      unsigned Wide, PatternRewriter &B) const {
  // Each element has to be read so many times.
  constexpr int64_t Least = 8;

  AffineMap Map = Op.getMatchingIndexingMap(X);
  auto Ty = cast<RankedTensorType>(X->get().getType());
  if (!Map.isProjectedPermutation() || !Map.getNumResults() ||
      getNumIterations(Op) / getLikelyElements(Ty) < Least)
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
  SmallVector<OpFoldResult> Old = findLengths(X->get()), Shape;
  if (Old.empty())
    return failure();
  SmallVector<AffineExpr> From(Order.size()), Exprs;
  for (auto [I, Dim] : llvm::enumerate(Order)) {
    Shape.push_back(Old[Dim]);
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

  StringRef getArgument() const final { return "yo-fuse"; }
  StringRef getDescription() const final { return "Join computations"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<YoDialect, math::MathDialect>();
  }

  void runOnOperation() final {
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

    resolveLengths(getOperation());
    UnknownSumSplitter{getOperation(), Target.IsGPU}.run();

    RewritePatternSet Split(C);
    if (!Target.IsGPU) {
      Split.add<JoinSums>(C, /*benefit=*/5);
      Split.add<CountWords>(C, /*benefit=*/4);
      Split.add<MakePanels>(C, Target);
      Split.add<WidenCounts>(C);
    }
    Split.add<PrepareOperand>(C);
    Split.add<SplitLongReduction>(C, Target);

    if (failed(applyPatternsGreedily(getOperation(), std::move(Split))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createFusePass(const TargetInfo &Target) {
  return std::make_unique<FuseLoops>(Target);
}

} // namespace yo
