//===- Shapes.cpp - Lengths of tensors in steps ---------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Transforms/Shapes.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace yo;

SmallVector<int64_t> yo::getLoopSizes(linalg::LinalgOp Op) {
  return llvm::map_to_vector(Op.getStaticLoopRanges(), getLikelySize);
}

LoopDims yo::getDims(linalg::LinalgOp Op) {
  LoopDims Dims;
  Op.getParallelDims(Dims.Parallel);
  Op.getReductionDims(Dims.Reduced);
  return Dims;
}

int64_t yo::getNumIterations(linalg::LinalgOp Op) {
  int64_t Runs = 1;
  for (int64_t N : getLoopSizes(Op))
    Runs *= N;
  return Runs;
}

int64_t yo::getLikelyElements(ShapedType Ty) {
  int64_t Count = 1;
  for (int64_t N : Ty.getShape())
    Count *= getLikelySize(N);
  return Count;
}

bool yo::hasKnownLoops(linalg::LinalgOp Op) {
  return llvm::none_of(Op.getStaticLoopRanges(), ShapedType::isDynamic);
}

void yo::setLengths(BlockArgument Arg, ArrayRef<OpFoldResult> Shape) {
  auto Func = cast<func::FuncOp>(Arg.getOwner()->getParentOp());
  SmallVector<int64_t> Lengths;
  bool HasDynamic = false;
  for (OpFoldResult N : Shape) {
    std::optional<int64_t> Number = getConstantIntValue(N);
    HasDynamic |= !Number;
    Lengths.push_back(
        Number ? *Number
               : ~int64_t(cast<BlockArgument>(cast<Value>(N)).getArgNumber()));
  }
  if (HasDynamic)
    Func.setArgAttr(Arg.getArgNumber(), mark::Shape,
                    DenseI64ArrayAttr::get(Func.getContext(), Lengths));
}

/// Return the lengths that setLengths noted at \p Arg.
static SmallVector<OpFoldResult> getNoted(BlockArgument Arg) {
  auto Func = dyn_cast<func::FuncOp>(Arg.getOwner()->getParentOp());
  auto Lengths = Func ? Func.getArgAttrOfType<DenseI64ArrayAttr>(
                            Arg.getArgNumber(), mark::Shape)
                      : DenseI64ArrayAttr();
  if (!Lengths)
    return {};
  Builder B(Arg.getContext());
  return llvm::map_to_vector(Lengths.asArrayRef(),
                             [&](int64_t N) -> OpFoldResult {
                               if (N >= 0)
                                 return B.getIndexAttr(N);
                               return Value(Func.getArgument(unsigned(~N)));
                             });
}

SmallVector<OpFoldResult> yo::findLengths(Value V) {
  auto Ty = cast<ShapedType>(V.getType());
  if (Ty.hasStaticShape())
    return getAsIndexOpFoldResult(V.getContext(), Ty.getShape());

  if (auto Arg = dyn_cast<BlockArgument>(V)) {
    if (auto Loop = dyn_cast<scf::ForOp>(Arg.getOwner()->getParentOp()))
      return findLengths(Loop.getTiedLoopInit(Arg)->get());
    return getNoted(Arg);
  }

  unsigned Number = cast<OpResult>(V).getResultNumber();
  using Shape = SmallVector<OpFoldResult>;
  return llvm::TypeSwitch<Operation *, Shape>(V.getDefiningOp())
      .Case<tensor::EmptyOp, memref::AllocOp, tensor::ExtractSliceOp,
            memref::SubViewOp>([](auto Op) {
        if constexpr (std::is_same_v<decltype(Op), tensor::ExtractSliceOp> ||
                      std::is_same_v<decltype(Op), memref::SubViewOp>) {
          Shape Kept;
          llvm::SmallBitVector Dropped = Op.getDroppedDims();
          for (auto [I, Size] : llvm::enumerate(Op.getMixedSizes())) {
            if (!Dropped[unsigned(I)])
              Kept.push_back(Size);
          }
          return Kept;
        } else {
          return Shape(Op.getMixedSizes());
        }
      })
      .Case<tensor::InsertSliceOp>(
          [](auto Op) { return findLengths(Op.getDest()); })
      .Case<memref::ReinterpretCastOp>(
          [](auto Op) { return Shape(Op.getMixedSizes()); })
      .Case<tensor::ExpandShapeOp>(
          [](auto Op) { return Shape(Op.getMixedOutputShape()); })
      .Case<tensor::CastOp, memref::CastOp>(
          [](auto Op) { return findLengths(Op.getSource()); })
      .Case<bufferization::ToTensorOp>(
          [](auto Op) { return findLengths(Op.getBuffer()); })
      .Case<bufferization::AllocTensorOp>([](auto Op) {
        if (Op.getCopy())
          return findLengths(Op.getCopy());
        return getMixedValues(Op.getType().getShape(), Op.getDynamicSizes(),
                              Op.getContext());
      })
      .Case<linalg::LinalgOp>(
          [&](auto Op) { return findLengths(Op.getDpsInits()[Number]); })
      .Case<ScatterOp, WordsOp>(
          [](auto Op) { return findLengths(Op.getDest()); })
      .Case<StepOp>(
          [&](auto Op) { return findLengths(Op.getOutputs()[Number]); })
      .Case<scf::ForOp>(
          [&](auto Op) { return findLengths(Op.getInitArgs()[Number]); })
      .Case<scf::IfOp>([&](auto Op) {
        return findLengths(Op.thenYield().getOperand(Number));
      })
      .Default([](Operation *) { return Shape(); });
}

SmallVector<OpFoldResult> yo::findLoopLengths(linalg::LinalgOp Op) {
  SmallVector<OpFoldResult> Lengths =
      getAsIndexOpFoldResult(Op.getContext(), Op.getStaticLoopRanges());
  for (OpOperand &X : Op->getOpOperands()) {
    SmallVector<OpFoldResult> Shape;
    for (auto [I, Expr] :
         llvm::enumerate(Op.getMatchingIndexingMap(&X).getResults())) {
      auto Dim = dyn_cast<AffineDimExpr>(Expr);
      if (!Dim || getConstantIntValue(Lengths[Dim.getPosition()]) !=
                      ShapedType::kDynamic)
        continue;
      if (Shape.empty())
        Shape = findLengths(X.get());
      if (!Shape.empty())
        Lengths[Dim.getPosition()] = Shape[I];
    }
  }
  return Lengths;
}

Value yo::getPart(OpBuilder &B, Location Loc, Value V,
                  ArrayRef<OpFoldResult> Offsets,
                  ArrayRef<OpFoldResult> Sizes) {
  SmallVector<OpFoldResult> Ones(Sizes.size(), B.getIndexAttr(1));
  return tensor::ExtractSliceOp::create(B, Loc, V, Offsets, Sizes, Ones);
}

Value yo::setPart(OpBuilder &B, Location Loc, Value Part, Value V,
                  ArrayRef<OpFoldResult> Offsets,
                  ArrayRef<OpFoldResult> Sizes) {
  SmallVector<OpFoldResult> Ones(Sizes.size(), B.getIndexAttr(1));
  return tensor::InsertSliceOp::create(B, Loc, Part, V, Offsets, Sizes, Ones);
}

int64_t yo::getLengthOf(Value V) {
  auto Arg = dyn_cast<BlockArgument>(V);
  auto Func = Arg ? dyn_cast<func::FuncOp>(Arg.getOwner()->getParentOp())
                  : func::FuncOp();
  auto Sizes = Func ? Func->getAttrOfType<DenseI64ArrayAttr>(mark::Sizes)
                    : DenseI64ArrayAttr();
  if (!Sizes || !Arg.getType().isIndex())
    return 0;
  size_t First = Func.getNumArguments() - size_t(Sizes.size());
  return Sizes[Arg.getArgNumber() - First];
}

Value yo::addDerivedLength(func::FuncOp Func, int64_t Length, int64_t Divisor,
                           int64_t Factor, int64_t Keep) {
  Builder B(Func.getContext());
  SmallVector<int64_t> Sizes(
      Func->getAttrOfType<DenseI64ArrayAttr>(mark::Sizes).asArrayRef());
  SmallVector<int64_t> Derived;
  if (auto Old = Func->getAttrOfType<DenseI64ArrayAttr>(mark::Derived))
    llvm::append_range(Derived, Old.asArrayRef());

  // The arguments have all lengths of the user, so the next number is free.
  unsigned Next = 0;
  for (int64_t Size : Sizes)
    Next = std::max(Next, getDynamicNumber(Size) + 1);
  Sizes.push_back(getDynamicSize(Next));
  Derived.append({Length, Divisor, Factor, Keep});
  Func->setAttr(mark::Sizes, B.getDenseI64ArrayAttr(Sizes));
  Func->setAttr(mark::Derived, B.getDenseI64ArrayAttr(Derived));
  unsigned Count = Func.getNumArguments();
  (void)Func.insertArgument(Count, B.getIndexType(), {}, Func.getLoc());
  return Func.getArgument(Count);
}

bool yo::hasDynamicLengths(func::FuncOp Func) {
  return llvm::any_of(llvm::seq(Func.getNumArguments()), [&](unsigned I) {
    return bool(Func.getArgAttr(I, mark::Shape));
  });
}

void yo::resolveLengths(func::FuncOp Func) {
  IRRewriter B(Func.getContext());
  Func.walk([&](Operation *Op) {
    if (!isa<tensor::DimOp, memref::DimOp>(Op))
      return;
    auto Dim = getConstantIntValue(Op->getOperand(1));
    SmallVector<OpFoldResult> Lengths = findLengths(Op->getOperand(0));
    if (!Dim || Lengths.empty())
      return;
    B.setInsertionPoint(Op);
    B.replaceOp(Op, getValueOrCreateConstantIndexOp(B, Op->getLoc(),
                                                    Lengths[size_t(*Dim)]));
  });
}

Value yo::copyElements(OpBuilder &B, Location Loc, Value From, AffineMap Map,
                       Value Out,
                       llvm::function_ref<Value(OpBuilder &, Value)> Change) {
  SmallVector<utils::IteratorType> Loops(Map.getNumDims(),
                                         utils::IteratorType::parallel);
  AffineMap Maps[] = {Map, B.getMultiDimIdentityMap(Map.getNumDims())};
  return linalg::GenericOp::create(
             B, Loc, Out.getType(), From, Out, Maps, Loops,
             [&](OpBuilder &B, Location Loc, ValueRange Args) {
               Value V = Change ? Change(B, Args[0]) : Args[0];
               linalg::YieldOp::create(B, Loc, V);
             })
      .getResult(0);
}
