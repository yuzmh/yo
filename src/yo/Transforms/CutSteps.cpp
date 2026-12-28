//===- CutSteps.cpp - Cut a kernel into steps -----------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A step is what the device runs at once: loops that write one tensor, with
// everything that belongs into the same loops. Each step becomes a function,
// and yo.step stays in its place in the kernel.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/RegionUtils.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/Shapes.h"

using namespace mlir;

namespace yo {

namespace {

/// Operations that only name a part of a tensor, or take no time. Steps have
/// copies of them.
bool isView(Operation *Op) {
  if (auto Constant = dyn_cast<arith::ConstantOp>(Op))
    return !isa<ShapedType>(Constant.getType()) ||
           isa<SplatElementsAttr>(Constant.getValue());

  return isa<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
             tensor::CollapseShapeOp, tensor::EmptyOp>(Op);
}

/// What a step is made of.
struct StepGroup {
  /// The operation that writes the result.
  Operation *Root = nullptr;

  /// The insertion of the result into a larger tensor, or null.
  tensor::InsertSliceOp Tail;

  /// All operations, including the root, but not the tail.
  llvm::SmallSetVector<Operation *, 8> Members;

  /// The tensors and numbers from outside.
  llvm::SmallSetVector<Value, 8> Tensors;
  llvm::SmallSetVector<Value, 4> Scalars;

  /// How many outer loops all operations share, or 0 if the root has them all.
  unsigned Rows = 0;

  bool has(Operation *Op) const {
    return Op && (Members.contains(Op) || Op == Tail);
  }
};

/// Return whether each iteration of \p Root reads its own element of \p
/// Operand.
bool isAligned(linalg::LinalgOp Root, OpOperand *Operand) {
  return Root.getNumParallelLoops() == Root.getNumLoops() &&
         Root.getMatchingIndexingMap(Operand).isIdentity();
}

/// Return whether \p Op reads some of its operands for many results, as a
/// matrix product does. A processor needs loops of their own for these, which
/// keep parts of the operands in its caches.
bool isProduct(linalg::GenericOp Op) {
  constexpr int64_t Least = 256;
  SmallVector<int64_t> Sizes = getLoopSizes(Op);
  SmallVector<unsigned> Parallel, Reduced;
  int64_t Length = 1;

  Op.getParallelDims(Parallel);
  Op.getReductionDims(Reduced);
  for (unsigned Dim : Reduced)
    Length *= Sizes[Dim];

  return Length >= Least &&
         llvm::any_of(Op.getDpsInputOperands(), [&](auto *X) {
           AffineMap Map = Op.getMatchingIndexingMap(X);
           return Map.getNumResults() &&
                  llvm::any_of(Parallel, [&](unsigned Dim) {
                    return Sizes[Dim] > 1 && !Map.isFunctionOfDim(Dim);
                  });
         });
}

/// Finds the group of a root, and moves it into a function.
class StepCutter {
public:
  StepCutter(func::FuncOp Kern, bool IsGPU) : Kern(Kern), IsGPU(IsGPU) {}

  void run();

private:
  func::FuncOp Kern;
  bool IsGPU;
  unsigned Count = 0;

  void cutBlock(Block &Blk);
  void addCopies(Block &Blk);
  StepGroup find(Operation *Root);
  void pull(StepGroup &Group, Operation *Op);
  bool findRows(StepGroup &Group);
  void addOutside(StepGroup &Group, Value V);

  int64_t getLength(OpFoldResult Size);
  void setWork(func::FuncOp Func, StepGroup &Group);
  Value getOutput(OpBuilder &B, StepGroup &Group);
  void outline(StepGroup &Group);
  SmallVector<int64_t> getBox(StepGroup &Group);
  Value fill(OpBuilder &B, StepGroup &Group, IRMapping &Map, Value Out);
  std::vector<char> alignments(StepGroup &Group, ArrayRef<Value> Inputs);
};

/// Return a linalg operation before \p Op that copies \p V.
Value createCopyBefore(Operation *Op, Value V) {
  OpBuilder B(Op);
  auto Ty = cast<RankedTensorType>(V.getType());
  Value Out = tensor::EmptyOp::create(B, Op->getLoc(), findLengths(V),
                                      Ty.getElementType());
  AffineMap Map = B.getMultiDimIdentityMap(unsigned(Ty.getRank()));
  SmallVector<utils::IteratorType> Loops(size_t(Ty.getRank()),
                                         utils::IteratorType::parallel);

  return linalg::GenericOp::create(
             B, Op->getLoc(), Ty, V, Out, ArrayRef<AffineMap>{Map, Map}, Loops,
             [](OpBuilder &B, Location Loc, ValueRange Args) {
               linalg::YieldOp::create(B, Loc, Args[0]);
             })
      .getResult(0);
}

/// Add copies where the kernel itself uses a part of a tensor, or inserts
/// something that is not from a linalg operation. Then all work belongs to
/// steps.
void StepCutter::addCopies(Block &Blk) {
  for (Operation &Op : llvm::make_early_inc_range(Blk)) {
    auto Tail = dyn_cast<tensor::InsertSliceOp>(Op);

    if (!Tail && !isa<scf::ForOp, ScatterOp, WordsOp, TestOp>(Op) &&
        !Op.hasTrait<OpTrait::IsTerminator>())
      continue;

    for (OpOperand &Operand : Op.getOpOperands()) {
      Operation *Maker = Operand.get().getDefiningOp();
      bool IsPart =
          isa_and_nonnull<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
                          tensor::CollapseShapeOp>(Maker);

      if (Tail && Operand.get() == Tail.getSource() &&
          &Operand == &Tail.getSourceMutable())
        IsPart =
            !isa_and_nonnull<linalg::LinalgOp>(Maker) || !Maker->hasOneUse();
      if (IsPart)
        Operand.set(createCopyBefore(&Op, Operand.get()));
    }
  }
}

/// Note that \p Group uses the value \p V from outside.
void StepCutter::addOutside(StepGroup &Group, Value V) {
  if (isa<ShapedType>(V.getType()))
    Group.Tensors.insert(V);
  else
    Group.Scalars.insert(V);
}

/// Add \p Op and all views that it uses to \p Group.
void StepCutter::pull(StepGroup &Group, Operation *Op) {
  llvm::SetVector<Value> Used(Op->operand_begin(), Op->operand_end());
  getUsedValuesDefinedAbove(Op->getRegions(), Used);

  for (Value V : Used) {
    Operation *Maker = V.getDefiningOp();

    if (Maker && (isView(Maker) || isa<linalg::FillOp>(Maker)))
      pull(Group, Maker);
    else if (!Maker || !Group.Members.contains(Maker))
      addOutside(Group, V);
  }

  Group.Members.insert(Op);
}

/// Return whether the first results of \p Map are the first \p Rows loops, and
/// no other result depends on these.
bool startsWithRows(AffineMap Map, unsigned Rows) {
  if (Map.getNumResults() < Rows)
    return false;
  for (auto [I, Expr] : llvm::enumerate(Map.getResults())) {
    if (I < Rows ? Expr != getAffineDimExpr(unsigned(I), Map.getContext())
                 : llvm::any_of(
                       llvm::seq(Rows),
                       [&, Expr = Expr](unsigned Dim) {
                         return Expr.isFunctionOfDim(Dim);
                       }))
      return false;
  }
  return true;
}

/// Return whether the length of the rows behind the first \p Rows dimensions is
/// not known. They have no place on the stack then.
bool hasUnknownRow(RankedTensorType Ty, unsigned Rows) {
  return llvm::any_of(Ty.getShape().drop_front(Rows), ShapedType::isDynamic);
}

/// Look for operations that compute a row from the same row of other tensors,
/// as the parts of a softmax do. One after another, they would read the whole
/// memory each time. So they share the loop over the rows, and what one of them
/// leaves for the next stays in the first cache. Return whether there are any.
bool StepCutter::findRows(StepGroup &Group) {
  constexpr int64_t MostBytes = 16 << 10, LeastRows = 16;
  auto Root = dyn_cast<linalg::GenericOp>(Group.Root);
  if (!Root || Root.getNumDpsInits() != 1)
    return false;

  // Only the root tells how many loops there are, if it is a reduction.
  auto IsRow = [](linalg::GenericOp Op, unsigned Rows) {
    unsigned Parallel = Op.getNumParallelLoops();
    return Rows && Rows <= Parallel && Op.getNumDpsInits() == 1 &&
           Op.getMatchingIndexingMap(Op.getDpsInitOperand(0)) ==
               AffineMap::getMultiDimIdentityMap(Op.getNumLoops(),
                                                 Op.getContext())
                   .getMajorSubMap(Parallel);
  };
  unsigned Rows = Root.getNumReductionLoops() ? Root.getNumParallelLoops() : 0;
  if (isProduct(Root))
    return false;

  llvm::SmallSetVector<Operation *, 8> Found;
  Found.insert(Root);
  for (Operation *Op = Root->getPrevNode(); Op; Op = Op->getPrevNode()) {
    auto Maker = dyn_cast<linalg::GenericOp>(Op);
    if (!Maker || Maker->use_empty() || isProduct(Maker))
      continue;
    unsigned Shared = Rows;
    if (!Shared && Maker.getNumReductionLoops() &&
        Maker.getNumParallelLoops() < Root.getNumParallelLoops())
      Shared = Maker.getNumParallelLoops();
    if (!IsRow(Maker, Shared) || !IsRow(Root, Shared))
      continue;

    // More results than one need the loops of a matrix product.
    if (Maker.getNumReductionLoops() && Maker.getNumParallelLoops() != Shared)
      continue;

    auto Ty = cast<RankedTensorType>(Maker->getResult(0).getType());
    int64_t Bytes = Ty.getElementTypeBitWidth() / 8;
    if (hasUnknownRow(Ty, Shared))
      continue;
    for (int64_t Size : Ty.getShape().drop_front(Shared))
      Bytes *= Size;
    int64_t NumRows = 1;
    for (int64_t Size : Ty.getShape().take_front(Shared))
      NumRows *= getLikelySize(Size);
    if (!Bytes || Bytes > MostBytes || NumRows < LeastRows)
      continue;

    if (llvm::all_of(Maker->getUses(), [&](OpOperand &Use) {
          auto User = dyn_cast<linalg::GenericOp>(Use.getOwner());
          return User && Found.contains(User) && User.isDpsInput(&Use) &&
                 startsWithRows(User.getMatchingIndexingMap(&Use), Shared);
        })) {
      Found.insert(Maker);
      Rows = Shared;
    }
  }
  if (Found.size() < 2)
    return false;

  for (Operation *Op : llvm::reverse(Found))
    pull(Group, Op);
  Group.Rows = Rows;
  return true;
}

StepGroup StepCutter::find(Operation *Root) {
  StepGroup Group;
  Group.Root = Root;

  if (Root->hasOneUse())
    Group.Tail = dyn_cast<tensor::InsertSliceOp>(*Root->user_begin());
  if (Group.Tail && Group.Tail.getSource().getDefiningOp() != Root)
    Group.Tail = nullptr;

  // A reduction moves into the loops that use each of its results once.
  auto Linalg = dyn_cast<linalg::LinalgOp>(Root);
  if (!IsGPU && findRows(Group)) {
    // The root is already in the group.
  } else if (Linalg) {
    for (OpOperand *Operand : Linalg.getDpsInputOperands()) {
      auto Maker = Operand->get().getDefiningOp<linalg::GenericOp>();

      if (Maker && Maker->hasOneUse() && isAligned(Linalg, Operand) &&
          Maker->getBlock() == Root->getBlock() && (IsGPU || !isProduct(Maker)))
        pull(Group, Maker);
    }
  }

  pull(Group, Root);

  if (Group.Tail) {
    Group.Tensors.insert(Group.Tail.getDest());
    for (Value V : Group.Tail->getOperands().drop_front(2))
      Group.Scalars.insert(V);
  }

  return Group;
}

/// Return the length \p Size of the kernel as a number that the launch knows.
int64_t StepCutter::getLength(OpFoldResult Size) {
  if (auto Number = getConstantIntValue(Size))
    return getLikelySize(*Number);
  auto Arg = dyn_cast<BlockArgument>(cast<Value>(Size));
  auto Sizes = Kern->getAttrOfType<DenseI64ArrayAttr>(mark::Sizes);
  if (!Arg || Arg.getOwner() != &Kern.getBody().front() || !Sizes)
    return LikelySize;
  return Sizes[size_t(Arg.getArgNumber()) + Sizes.size() -
               Kern.getNumArguments()];
}

/// Note at \p Func about how many nanoseconds \p Group takes on one thread. If
/// this depends on unknown lengths, there is a list of terms too: each has a
/// factor, the number of its lengths, and these.
void StepCutter::setWork(func::FuncOp Func, StepGroup &Group) {
  int64_t Work = 0;
  SmallVector<int64_t> Terms;

  for (Operation *Op : Group.Members) {
    int64_t Runs = 1, Cost = 1;
    SmallVector<OpFoldResult> Sizes;

    if (auto Scatter = dyn_cast<ScatterOp>(Op)) {
      Sizes = Scatter.getMixedSizes();
      Cost = 16;
    } else if (auto Words = dyn_cast<WordsOp>(Op)) {
      Runs = cast<ShapedType>(Words.getSource().getType()).getNumElements();
    } else if (auto Linalg = dyn_cast<linalg::LinalgOp>(Op)) {
      Sizes = findLoopLengths(Linalg);
      for (Operation &X : *Linalg.getBlock())
        Cost += isa<math::MathDialect>(X.getDialect()) ? 20 : 1;
    } else {
      continue;
    }

    SmallVector<int64_t> Unknown;
    for (OpFoldResult Size : Sizes) {
      int64_t Length = getLength(Size);
      if (isUnknownSize(Length))
        Unknown.push_back(Length);
      else
        Runs *= Length;
    }
    // Vectors of eight elements, two of them in a cycle.
    if (Unknown.empty()) {
      Work += Runs * Cost / 32 + 1;
      continue;
    }
    Terms.append({Runs * Cost, int64_t(Unknown.size())});
    llvm::append_range(Terms, Unknown);
  }

  Builder B(Func.getContext());
  Func->setAttr(mark::Work, B.getI64IntegerAttr(Work));
  if (!Terms.empty())
    Func->setAttr(mark::WorkTerms, B.getDenseI64ArrayAttr(Terms));
}

/// Return the tensor of the kernel that \p Group writes to.
Value StepCutter::getOutput(OpBuilder &B, StepGroup &Group) {
  if (Group.Tail)
    return Group.Tail.getDest();
  if (auto Scatter = dyn_cast<ScatterOp>(Group.Root))
    return Scatter.getDest();

  auto Words = dyn_cast<WordsOp>(Group.Root);
  Value Init = Words ? Words.getDest()
                     : cast<linalg::LinalgOp>(Group.Root).getDpsInits()[0];
  Operation *Maker = Init.getDefiningOp();

  if (Maker && !isa<tensor::EmptyOp, linalg::FillOp>(Maker))
    return Init;
  if (!Maker)
    return Init;

  auto Ty = cast<RankedTensorType>(Init.getType());

  return tensor::EmptyOp::create(B, Init.getLoc(), findLengths(Init),
                                 Ty.getElementType());
}

/// Return for each of \p Inputs whether \p Group only reads the elements at the
/// position that it writes.
std::vector<char> StepCutter::alignments(StepGroup &Group,
                                         ArrayRef<Value> Inputs) {
  auto Root = dyn_cast<linalg::LinalgOp>(Group.Root);
  std::vector<char> Out;

  auto IsFine = [&](OpOperand &Use) {
    Operation *User = Use.getOwner();

    // A part is aligned if it is the part that is written.
    if (auto Part = dyn_cast<tensor::ExtractSliceOp>(User)) {
      return Group.Tail &&
             Part.getMixedOffsets() == Group.Tail.getMixedOffsets() &&
             Part.getMixedSizes() == Group.Tail.getMixedSizes() &&
             llvm::all_of(Part->getUses(), [&](OpOperand &Inner) {
               return Inner.getOwner() == Group.Root && isAligned(Root, &Inner);
             });
    }

    return User == Group.Root && !Group.Tail && isAligned(Root, &Use);
  };

  for (Value V : Inputs) {
    bool All = bool(Root);

    for (OpOperand &Use : V.getUses()) {
      bool Inside = false;
      for (Operation *Op : Group.Members)
        Inside |= Op->isAncestor(Use.getOwner());
      if (Inside && All)
        All = IsFine(Use);
    }

    Out.push_back(All);
  }

  return Out;
}

/// Copy the operations of \p Group to \p B. \p Out is the tensor to write.
/// Return the result.
Value StepCutter::fill(OpBuilder &B, StepGroup &Group, IRMapping &Map,
                       Value Out) {
  Value Target = Out;
  auto GetInner = [&](ArrayRef<OpFoldResult> All) {
    return llvm::map_to_vector(All, [&](OpFoldResult N) -> OpFoldResult {
      auto V = dyn_cast<Value>(N);
      return V ? Map.lookupOrDefault(V) : N;
    });
  };

  // The loops write directly into the part that would be inserted.
  if (auto Tail = Group.Tail)
    Target = tensor::ExtractSliceOp::create(
        B, Tail.getLoc(), Tail.getSourceType(), Out,
        GetInner(Tail.getMixedOffsets()), GetInner(Tail.getMixedSizes()),
        Tail.getMixedStrides());

  for (Operation *Op : Group.Members)
    B.clone(*Op, Map);

  // Start from the memory of the output, and not from a new tensor.
  OpOperand *Init = nullptr;
  Operation *Root = Map.lookup(Group.Root->getResult(0)).getDefiningOp();

  if (auto Scatter = dyn_cast<ScatterOp>(Root)) {
    Init = &Scatter.getDestMutable();
  } else if (auto Words = dyn_cast<WordsOp>(Root)) {
    Init = &Words.getDestMutable();
  } else {
    Init = &cast<linalg::LinalgOp>(Root).getDpsInitsMutable()[0];
    if (auto Start = Init->get().getDefiningOp<linalg::FillOp>()) {
      B.setInsertionPoint(Root);
      auto Own = cast<linalg::FillOp>(B.clone(*Start));
      Init->set(Own.getResult(0));
      Init = &Own.getDpsInitsMutable()[0];
      B.setInsertionPointAfter(Root);
    }
  }
  Init->set(Target);

  Value Result = Map.lookup(Group.Root->getResult(0));

  if (auto Tail = Group.Tail)
    Result = tensor::InsertSliceOp::create(
        B, Tail.getLoc(), Result, Out, GetInner(Tail.getMixedOffsets()),
        GetInner(Tail.getMixedSizes()), Tail.getMixedStrides());

  return Result;
}

/// Return the offsets and sizes of the part that \p Group replaces, or nothing
/// if it writes the whole output or needs its old elements.
SmallVector<int64_t> StepCutter::getBox(StepGroup &Group) {
  auto Root = dyn_cast<linalg::LinalgOp>(Group.Root);
  if (!Root || !Group.Tail || !Group.Tail.hasUnitStride())
    return {};
  if (!Root.getDpsInits()[0].getDefiningOp<tensor::EmptyOp>() &&
      !Root.getDpsInits()[0].getDefiningOp<linalg::FillOp>())
    return {};

  SmallVector<int64_t> Box(Group.Tail.getStaticOffsets());
  llvm::append_range(Box, Group.Tail.getStaticSizes());
  return llvm::any_of(Box, ShapedType::isDynamic) ? SmallVector<int64_t>()
                                                  : Box;
}

void StepCutter::outline(StepGroup &Group) {
  Operation *Last = Group.Tail ? Group.Tail.getOperation() : Group.Root;
  Location Loc = Last->getLoc();
  OpBuilder B(Last);

  Value Output = getOutput(B, Group);
  bool Keeps = !Output.getDefiningOp<tensor::EmptyOp>();

  // The old elements of the output are its own input only if they are read in
  // another way too.
  SmallVector<Value> Inputs;
  for (Value V : Group.Tensors) {
    bool IsRead = V != Output || llvm::any_of(V.getUses(), [&](auto &Use) {
                    for (Operation *Op : Group.Members) {
                      if (!Op->isAncestor(Use.getOwner()))
                        continue;
                      auto Root = dyn_cast<linalg::LinalgOp>(Use.getOwner());
                      if (isa<ScatterOp>(Use.getOwner()) ||
                          (Root && Root.isDpsInit(&Use)))
                        continue;
                      return true;
                    }
                    return false;
                  });
    if (IsRead)
      Inputs.push_back(V);
  }

  SmallVector<Value> Args(Inputs);
  Args.push_back(Output);
  // Each tensor comes with its lengths.
  for (Value V : Args) {
    for (OpFoldResult Size : findLengths(V)) {
      if (auto Length = dyn_cast<Value>(Size))
        Group.Scalars.insert(Length);
    }
  }
  llvm::append_range(Args, Group.Scalars);

  std::string Name = (Kern.getName() + "_" + Twine(Count++)).str();
  auto Func = func::FuncOp::create(
      Loc, Name,
      B.getFunctionType(ValueRange(Args).getTypes(), Output.getType()));
  Func.setPrivate();
  Func->setAttr(mark::Step, B.getUnitAttr());
  setWork(Func, Group);
  if (Group.Rows)
    Func->setAttr(mark::Rows, B.getI64IntegerAttr(Group.Rows));
  if (auto Box = getBox(Group); !Box.empty())
    Func->setAttr(mark::Box, B.getDenseI64ArrayAttr(Box));
  Kern->getParentOfType<ModuleOp>().push_back(Func);

  Block *Entry = Func.addEntryBlock();
  OpBuilder Inner = OpBuilder::atBlockBegin(Entry);
  IRMapping Map;
  Value Out = Entry->getArgument(unsigned(Inputs.size()));

  // Reads of the old elements of the output go to the input.
  Map.map(Output, Out);
  for (auto [V, Arg] : llvm::zip(Inputs, Entry->getArguments()))
    Map.map(V, Arg);
  for (auto [V, Arg] : llvm::zip(
           Group.Scalars, Entry->getArguments().drop_front(Inputs.size() + 1)))
    Map.map(V, Arg);

  for (auto [V, Arg] : llvm::zip(Args, Entry->getArguments())) {
    if (!isa<ShapedType>(V.getType()))
      break;
    SmallVector<OpFoldResult> Lengths = findLengths(V);
    for (OpFoldResult &Size : Lengths) {
      if (auto Length = dyn_cast<Value>(Size))
        Size = Map.lookup(Length);
    }
    setLengths(Arg, Lengths);
  }

  Value Result = fill(Inner, Group, Map, Out);
  func::ReturnOp::create(Inner, Loc, Result);

  auto Flags = alignments(Group, Inputs);
  SmallVector<bool> Aligned(Flags.begin(), Flags.end());

  auto Step = StepOp::create(B, Loc, Output.getType(), Name, Inputs, Output,
                             Group.Scalars.getArrayRef(), Keeps, Aligned);
  Last->getResult(0).replaceAllUsesWith(Step.getResult(0));

  if (Group.Tail)
    Group.Tail.erase();
  for (Operation *Op : llvm::reverse(Group.Members)) {
    if (Op->use_empty())
      Op->erase();
  }
}

void StepCutter::cutBlock(Block &Blk) {
  addCopies(Blk);

  // From the end, each operation that is left over is the last of a step.
  for (Operation *Op = Blk.empty() ? nullptr : &Blk.back(); Op;) {
    if (isa<linalg::LinalgOp, ScatterOp, WordsOp>(Op) && !Op->use_empty()) {
      StepGroup Group = find(Op);

      Operation *Last = Group.Tail ? Group.Tail.getOperation() : Op;
      Operation *Next = Last->getNextNode();
      outline(Group);
      Op = Next->getPrevNode();
      continue;
    }

    if (isa<scf::ForOp, scf::IfOp>(Op)) {
      for (Region &Rgn : Op->getRegions()) {
        if (!Rgn.empty())
          cutBlock(Rgn.front());
      }
    }

    Op = Op->getPrevNode();
  }
}

void StepCutter::run() {
  resolveLengths(Kern);
  cutBlock(Kern.getBody().front());
}

struct CutSteps : PassWrapper<CutSteps, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CutSteps)

  bool IsGPU;

  explicit CutSteps(bool IsGPU) : IsGPU(IsGPU) {}

  StringRef getArgument() const final { return "yo-cut"; }
  StringRef getDescription() const final { return "Cut kernels into steps"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<YoDialect>();
  }

  void runOnOperation() final {
    for (auto Kern : llvm::to_vector(getOperation().getOps<func::FuncOp>()))
      StepCutter(Kern, IsGPU).run();
  }
};

} // namespace

std::unique_ptr<Pass> createCutStepsPass(const TargetInfo &Target) {
  return std::make_unique<CutSteps>(Target.IsGPU);
}

} // namespace yo
