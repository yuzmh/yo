//===- LowerToLinalg.cpp - Axes become loops ------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Each yo.bind, yo.reduce and yo.store becomes one linalg.generic, whose loops
// are the axes of its value.
//
// Scalars have no place of their own in the result: each linalg.generic repeats
// those that it needs. Tensors get the types that they have in memory.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Support/Size.h"
#include "yo/Transforms/Nests.h"
#include "yo/Transforms/Shapes.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace yo {

namespace {

/// Lowers one kernel, operation by operation.
class KernelLowering {
public:
  KernelLowering(OpBuilder &B, const TargetInfo &Target, func::FuncOp Func)
      : B(B), Target(Target), Func(Func), Lengths(Func, B) {}

  void run(KernOp Kern);

private:
  OpBuilder &B;
  const TargetInfo &Target;
  func::FuncOp Func;
  LengthTable Lengths;
  KnownValues Known;

  Value empty(Location Loc, ArrayRef<AxisOp> Dims, Type Element);
  void block(Block &Blk);
  void visit(ConstOp Op);
  void visit(BindOp Op);
  void visit(ReduceOp Op);
  void visit(StoreOp Op);
  void visit(UpdateOp Op);
  Value scatter(UpdateOp Op, ArrayRef<AxisOp> Axes, Value Dest, int64_t First,
                int64_t Count, int64_t Parts);
  int64_t getParts(UpdateOp Op, ArrayRef<AxisOp> Axes, ShapedType Ty);
  void visit(ForOp Op);
  void visit(IfOp Op);
  void visitBranch(OpBuilder &Inner, Block &Blk);
};

/// Return a tensor without values over the axes \p Dims.
Value KernelLowering::empty(Location Loc, ArrayRef<AxisOp> Dims, Type Element) {
  return tensor::EmptyOp::create(B, Loc, Lengths.get(getAxisLengths(Dims)),
                                 getStoredType(Element));
}

void KernelLowering::visit(ConstOp Op) {
  auto All = dyn_cast<DenseElementsAttr>(Op.getValue());

  // Scalars are repeated where they are used.
  if (!All)
    return;

  Type From = All.getElementType(), To = getStoredType(From);
  if (isSmallFloat(From)) {
    All = All.mapValues(To, [&](const APFloat &X) {
      return X.bitcastToAPInt().zext(To.getIntOrFloatBitWidth());
    });
  } else if (isa<IntegerType, IndexType>(From)) {
    unsigned Bits = To.getIntOrFloatBitWidth();
    bool Sign = !From.isUnsignedInteger();

    All = All.mapValues(To, [&](const APInt &X) {
      return Sign ? X.sextOrTrunc(Bits) : X.zextOrTrunc(Bits);
    });
  }

  Known[Op] = arith::ConstantOp::create(B, Op.getLoc(), All);
}

void KernelLowering::visit(BindOp Op) {
  SmallVector<AxisOp> Loops = toAxes(Op.getAxes());
  Value Out = empty(Op.getLoc(), Loops, Op.getValue().getType());

  Known[Op] = NestBuilder(B, Op.getLoc(), Known, Lengths, Loops)
                  .build(Op.getValue(), Out, std::nullopt);
}

/// A reduction is computed once for each index of the axes that are left, even
/// if it is used in more loops.
void KernelLowering::visit(ReduceOp Op) {
  Location Loc = Op.getLoc();
  Type Ty = Op.getType();
  SmallVector<AxisOp> Loops = toAxes(getLayout(Op.getResult()));

  Value Start = arith::getIdentityValue(getArithKind(Op.getKind(), Ty),
                                        getSignlessType(Ty), B, Loc);
  Value Out = empty(Loc, Loops, Ty);
  Out = linalg::FillOp::create(B, Loc, convertToMemory(B, Start, Ty), Out)
            .getResult(0);

  llvm::append_range(Loops, toAxes(Op.getAxes()));
  Known[Op] = NestBuilder(B, Loc, Known, Lengths, Loops)
                  .build(Op.getValue(), Out, Op.getKind());
}

void KernelLowering::visit(StoreOp Op) {
  Location Loc = Op.getLoc();
  Value Dest = Known.lookup(Op.getDest());
  SmallVector<AxisOp> Loops;
  SmallVector<OpFoldResult> Offsets, Sizes;
  SmallVector<OpFoldResult> Strides(Op.getIndices().size(), B.getIndexAttr(1));

  for (Value Idx : Op.getIndices()) {
    AxisOffset Spot = *getAxisOffset(Idx);
    int64_t Size = Spot.Axis ? int64_t(Spot.Axis.getSize()) : 1;

    Offsets.push_back(B.getIndexAttr(Spot.Shift));
    Sizes.push_back(Lengths.get(Size));
    if (Spot.Axis)
      Loops.push_back(Spot.Axis);
  }

  Value Out = empty(Loc, Loops, Op.getValue().getType());
  Value Part = NestBuilder(B, Loc, Known, Lengths, Loops)
                   .build(Op.getValue(), Out, std::nullopt);

  if (ArrayRef<int64_t>(getAxisLengths(Loops)) !=
      getLengths(Op.getDest().getType()))
    Part = tensor::InsertSliceOp::create(B, Loc, Part, Dest, Offsets, Sizes,
                                         Strides);
  Known[Op] = Part;
}

/// Return into how many parts to cut the outer loop of \p Op. Several threads
/// may not change the same element, so each part gets a copy of the tensor,
/// whose type is \p Ty. This pays if there are many more updates than elements.
int64_t KernelLowering::getParts(UpdateOp Op, ArrayRef<AxisOp> Axes,
                                 ShapedType Ty) {
  constexpr int64_t LeastUpdates = 1 << 16, MostBytes = 256 << 10;
  if (Target.IsGPU || !Op.getKind() || Axes.empty() || !Ty.hasStaticShape() ||
      hasDynamicSize(getAxisLengths(Axes)) || Ty.getElementTypeBitWidth() < 8)
    return 1;

  int64_t Updates = 1, Elements = Ty.getNumElements();
  for (AxisOp Axis : Axes)
    Updates *= int64_t(Axis.getSize());
  int64_t Parts = Target.NumCores;
  if (Updates < LeastUpdates || Updates < 8 * Parts * Elements ||
      Elements * Ty.getElementTypeBitWidth() / 8 > MostBytes ||
      int64_t(AxisOp(Axes[0]).getSize()) < Parts)
    return 1;
  return Parts;
}

/// Do the updates of \p Op for \p Count indices of the first of the \p Axes,
/// from
/// \p First on. With several \p Parts, \p Dest has one row for each of them.
Value KernelLowering::scatter(UpdateOp Op, ArrayRef<AxisOp> Axes, Value Dest,
                              int64_t First, int64_t Count, int64_t Parts) {
  Location Loc = Op.getLoc();
  Type Ty = Op.getValue().getType();
  SmallVector<int64_t> Sizes;
  if (Parts > 1)
    Sizes.push_back(Parts);
  for (AxisOp Axis : Axes)
    Sizes.push_back(int64_t(Axis.getSize()));
  if (!Axes.empty())
    Sizes[Parts > 1] = Count;
  SmallVector<int64_t> Fixed;
  SmallVector<Value> Dynamic;
  dispatchIndexOpFoldResults(Lengths.get(Sizes), Dynamic, Fixed);
  auto Scatter = ScatterOp::create(B, Loc, Dest.getType(), Op.getKindAttr(), Ty,
                                   Fixed, bool(Op.getMask()), Dest, Dynamic);

  OpBuilder::InsertionGuard Guard(B);
  Block &Body = Scatter.getBody().emplaceBlock();
  B.setInsertionPointToEnd(&Body);
  SmallVector<Value> Out;
  Value Offset;
  if (Parts > 1) {
    Out.push_back(Body.addArgument(B.getIndexType(), Loc));
    Offset = arith::MulIOp::create(
        B, Loc, Out[0], arith::ConstantIndexOp::create(B, Loc, Count));
  } else if (First) {
    Offset = arith::ConstantIndexOp::create(B, Loc, First);
  }

  llvm::DenseMap<Operation *, Value> Indices;
  for (AxisOp Axis : Axes) {
    Value Idx = Body.addArgument(B.getIndexType(), Loc);
    if (Offset && Indices.empty())
      Idx = arith::AddIOp::create(B, Loc, Offset, Idx);
    Indices[Axis] = Idx;
  }

  auto Idx = [&](AxisOp Axis) { return Indices.lookup(Axis); };
  Cloner Cloner(B, Known, Lengths, Idx);
  for (Value V : Op.getIndices())
    Out.push_back(Cloner.clone(V));
  Out.push_back(convertToMemory(B, Cloner.clone(Op.getValue()), Ty));
  if (Value Mask = Op.getMask())
    Out.push_back(Cloner.clone(Mask));
  YieldOp::create(B, Loc, Out);
  return Scatter->getResult(0);
}

void KernelLowering::visit(UpdateOp Op) {
  Location Loc = Op.getLoc();
  Value Dest = Known.lookup(Op.getDest());
  auto DestTy = cast<RankedTensorType>(Dest.getType());
  llvm::SmallSetVector<Operation *, 4> All;
  for (Value V : Op.getOperands()) {
    if (V != Op.getDest())
      All.insert_range(getAxes(V));
  }
  auto Axes = llvm::map_to_vector(
      All, [](Operation *Axis) { return cast<AxisOp>(Axis); });
  int64_t Size = Axes.empty() ? 1 : int64_t(Axes[0].getSize());

  int64_t Parts = getParts(Op, Axes, DestTy);
  if (Parts == 1) {
    Known[Op] = scatter(Op, Axes, Dest, 0, Size, 1);
    return;
  }

  // Each part starts from nothing.
  Type Ty = Op.getValue().getType();
  auto Kind = getArithKind(*Op.getKind(), Ty);
  SmallVector<int64_t> Shape = {Parts};
  llvm::append_range(Shape, DestTy.getShape());
  Value Start = convertToMemory(
      B, arith::getIdentityValue(Kind, getSignlessType(Ty), B, Loc), Ty);
  Value Copies =
      tensor::EmptyOp::create(B, Loc, Shape, DestTy.getElementType());
  Copies = linalg::FillOp::create(B, Loc, Start, Copies).getResult(0);
  int64_t Count = Size / Parts;
  Copies = scatter(Op, Axes, Copies, 0, Count, Parts);

  // The sum of all parts comes on top of the old elements.
  unsigned Rank = unsigned(DestTy.getRank());
  SmallVector<AffineExpr> From = {B.getAffineDimExpr(Rank)}, To;
  for (unsigned I = 0; I < Rank; ++I) {
    From.push_back(B.getAffineDimExpr(I));
    To.push_back(B.getAffineDimExpr(I));
  }
  AffineMap Maps[] = {AffineMap::get(Rank + 1, 0, From, B.getContext()),
                      AffineMap::get(Rank + 1, 0, To, B.getContext())};
  SmallVector<utils::IteratorType> Loops(Rank, utils::IteratorType::parallel);
  Loops.push_back(utils::IteratorType::reduction);
  Value Sum = linalg::GenericOp::create(
                  B, Loc, DestTy, Copies, Dest, Maps, Loops,
                  [&](OpBuilder &B, Location Loc, ValueRange Args) {
                    Value V = arith::getReductionOp(
                        Kind, B, Loc, convertFromMemory(B, Args[1], Ty),
                        convertFromMemory(B, Args[0], Ty));
                    relax(V);
                    linalg::YieldOp::create(B, Loc, convertToMemory(B, V, Ty));
                  })
                  .getResult(0);

  // What is left over continues it.
  int64_t Done = Count * Parts;
  Known[Op] = Done == Size ? Sum : scatter(Op, Axes, Sum, Done, Size - Done, 1);
}

/// Lower the block \p Blk of a condition to the end of that of \p Inner.
void KernelLowering::visitBranch(OpBuilder &Inner, Block &Blk) {
  OpBuilder::InsertionGuard Guard(B);
  B.setInsertionPointToEnd(Inner.getInsertionBlock());
  block(Blk);
  SmallVector<Value> Last;
  for (Value V : Blk.getTerminator()->getOperands())
    Last.push_back(Known.lookup(V));
  scf::YieldOp::create(B, Blk.getTerminator()->getLoc(), Last);
}

void KernelLowering::visit(IfOp Op) {
  Value Cond =
      TestOp::create(B, Op.getLoc(), B.getI1Type(), Known.lookup(Op.getCond()));
  auto If = scf::IfOp::create(
      B, Op.getLoc(), Cond,
      [&](OpBuilder &Inner, Location) {
        visitBranch(Inner, Op.getThen().front());
      },
      [&](OpBuilder &Inner, Location) {
        visitBranch(Inner, Op.getElse().front());
      });
  for (auto [Old, Now] : llvm::zip(Op.getResults(), If.getResults()))
    Known[Old] = Now;
}

void KernelLowering::visit(ForOp Op) {
  Location Loc = Op.getLoc();
  Value First;
  if (Op.getFirst())
    First = TestOp::create(B, Loc, B.getI1Type(), Known.lookup(Op.getFirst()));

  Value Zero = arith::ConstantIndexOp::create(B, Loc, 0);
  Value One = arith::ConstantIndexOp::create(B, Loc, 1);
  Value Count = arith::ConstantIndexOp::create(B, Loc, int64_t(Op.getCount()));

  SmallVector<Value> Starts;
  for (Value V : Op.getStarts())
    Starts.push_back(Known.lookup(V));

  auto Loop = scf::ForOp::create(B, Loc, Zero, Count, One, Starts);
  OpBuilder::InsertionGuard Guard(B);
  Block &Body = Op.getBody().front();

  if (Starts.empty())
    B.setInsertionPoint(Loop.getBody()->getTerminator());
  else
    B.setInsertionPointToEnd(Loop.getBody());

  for (auto [Old, Now] :
       llvm::zip(Body.getArguments(), Loop.getBody()->getArguments()))
    Known[Old] = Now;

  block(Body);

  SmallVector<Value> Last;
  for (Value V : Body.getTerminator()->getOperands())
    Last.push_back(Known.lookup(V));
  Value Next;
  if (Op.getTested())
    Next = TestOp::create(B, Loc, B.getI1Type(), Last.pop_back_val());
  if (First || Next)
    WhileOp::create(B, Loc, First, Next);
  if (!Starts.empty())
    scf::YieldOp::create(B, Loc, Last);

  for (auto [Old, Now] : llvm::zip(Op.getResults(), Loop.getResults()))
    Known[Old] = Now;
}

void KernelLowering::block(Block &Blk) {
  for (Operation &Op : Blk.without_terminator()) {
    llvm::TypeSwitch<Operation *>(&Op)
        .Case<ConstOp, BindOp, ReduceOp, StoreOp, UpdateOp, ForOp, IfOp>(
            [&](auto X) { visit(X); })
        .Case<EmptyOp>([&](EmptyOp X) {
          auto Ty = getStoredTensor(X.getType());
          Known[X] = tensor::EmptyOp::create(
              B, X.getLoc(), Lengths.get(getLengths(X.getType())),
              Ty.getElementType());
        });
  }
}

void KernelLowering::run(KernOp Kern) {
  Location Loc = Kern.getLoc();
  SmallVector<Type> Types;
  for (Type T : Kern.getArgumentTypes())
    Types.push_back(getStoredTensor(T));

  Func.setFunctionType(B.getFunctionType(Types, Types));
  Block *Entry = Func.addEntryBlock();
  Block &Body = Kern.getBody().front();
  B.setInsertionPointToStart(Entry);

  for (auto [Old, Now] : llvm::zip(Body.getArguments(), Entry->getArguments()))
    Known[Old] = Now;

  block(Body);

  SmallVector<Value> Last;
  for (Value V : Body.getTerminator()->getOperands())
    Last.push_back(Known.lookup(V));
  func::ReturnOp::create(B, Loc, Last);

  // Now all lengths that the kernel needs are arguments.
  for (BlockArgument Arg : Body.getArguments())
    (void)Lengths.get(getLengths(Arg.getType()));
  Types.append(Lengths.getOrder().size(), B.getIndexType());
  Func.setFunctionType(
      B.getFunctionType(Types, Func.getFunctionType().getResults()));
  if (Lengths.getOrder().empty()) {
    Kern.erase();
    return;
  }
  Func->setAttr(mark::Sizes, B.getDenseI64ArrayAttr(Lengths.getOrder()));
  for (BlockArgument Arg : Body.getArguments())
    setLengths(Entry->getArgument(Arg.getArgNumber()),
               Lengths.get(getLengths(Arg.getType())));

  Kern.erase();
}

/// Add the reductions and stores that compute \p V in their loops to \p Out.
void addNests(Value V, llvm::SmallPtrSetImpl<Operation *> &Out) {
  for (Operation *User : V.getUsers()) {
    if (isa<Elementwise>(User))
      addNests(User->getResult(0), Out);
    else
      Out.insert(User);
  }
}

/// Return whether \p Op is a reduction of so many numbers that loops for them
/// alone pay.
bool isLongReduction(Operation *Op) {
  constexpr uint64_t Least = 64;
  auto Reduce = dyn_cast<ReduceOp>(Op);
  uint64_t Length = 1;
  if (Reduce)
    for (AxisOp Axis : toAxes(Reduce.getAxes()))
      Length *= uint64_t(getLikelySize(int64_t(Axis.getSize())));
  return Length >= Least;
}

/// Give expensive numbers that a reduction and somebody else need a tensor, as
/// the loops would compute them twice.
void shareExpensive(KernOp Kern) {
  SmallVector<Value> Shared;
  Kern.walk([&](Elementwise Op) {
    if (!isa<ExpOp, LogOp, SinOp, CosOp, TanhOp, PowOp, ErfOp>(Op) ||
        getAxes(Op->getResult(0)).empty())
      return;
    llvm::SmallPtrSet<Operation *, 4> Nests;
    addNests(Op->getResult(0), Nests);
    if (Nests.size() > 1 && llvm::any_of(Nests, isLongReduction))
      Shared.push_back(Op->getResult(0));
  });

  for (Value V : Shared) {
    OpBuilder B(V.getContext());
    B.setInsertionPointAfterValue(V);
    SmallVector<Value> Axes;
    SmallVector<int64_t> Shape;
    for (AxisOp Axis : getAxes(V)) {
      Axes.push_back(Axis);
      Shape.push_back(int64_t(Axis.getSize()));
    }
    auto All = BindOp::create(B, V.getLoc(), getTensorType(Shape, V.getType()),
                              V, Axes);
    Value Load = LoadOp::create(B, V.getLoc(), V.getType(), All, Axes);
    V.replaceAllUsesExcept(Load, All);
  }
}

struct LowerToLinalg : PassWrapper<LowerToLinalg, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToLinalg)

  TargetInfo Target;

  explicit LowerToLinalg(const TargetInfo &Target) : Target(Target) {}

  StringRef getArgument() const final { return "yo-lower"; }
  StringRef getDescription() const final { return "Turn axes into loops"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<arith::ArithDialect, func::FuncDialect, linalg::LinalgDialect,
             math::MathDialect, scf::SCFDialect, tensor::TensorDialect>();
  }

  void runOnOperation() final {
    ModuleOp Mod = getOperation();
    uint64_t NextId = 0;

    Mod.walk([&](AxisOp Axis) {
      NextId = std::max(NextId, uint64_t(Axis.getId()) + 1);
    });

    // First, only elements are left in the dialect of Yo itself.
    RewritePatternSet Set(&getContext());
    populateWholeTensorPatterns(Set, NextId);
    LoadOp::getCanonicalizationPatterns(Set, &getContext());

    if (failed(applyPatternsGreedily(Mod, std::move(Set))))
      return signalPassFailure();

    OpBuilder B(&getContext());
    for (KernOp Kern : llvm::to_vector(Mod.getOps<KernOp>())) {
      // The memory of a GPU is slower than its functions.
      if (!Target.IsGPU)
        shareExpensive(Kern);
      B.setInsertionPoint(Kern);
      auto Func = func::FuncOp::create(B, Kern.getLoc(), Kern.getSymName(),
                                       B.getFunctionType({}, {}));
      KernelLowering(B, Target, Func).run(Kern);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createLowerToLinalgPass(const TargetInfo &Target) {
  return std::make_unique<LowerToLinalg>(Target);
}

} // namespace yo
