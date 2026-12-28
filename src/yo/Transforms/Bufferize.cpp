//===- Bufferize.cpp - Give tensors memory --------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// MLIR decides which tensors can share memory, and copies as little as
// possible. Kernels and their steps are separate: a kernel only gives whole
// tensors to its steps, and a step only has memory of its own for small
// temporary copies, on the stack.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Transforms/Shapes.h"
#include "yo/Transforms/Tiling.h"

using namespace mlir;

namespace yo {

namespace {

/// Add the arguments whose memory \p V may use to \p Out. Steps, loops and
/// conditions may write their results into the memory that they start from.
void addRoots(Value V, llvm::SetVector<Value> &Out) {
  if (!Out.insert(V))
    return;

  if (auto Arg = dyn_cast<BlockArgument>(V)) {
    if (auto Loop = dyn_cast<scf::ForOp>(Arg.getOwner()->getParentOp()))
      addRoots(Loop.getTiedLoopInit(Arg)->get(), Out);
    return;
  }

  if (auto Step = V.getDefiningOp<StepOp>())
    addRoots(Step.getOutputs()[0], Out);

  if (auto Loop = V.getDefiningOp<scf::ForOp>()) {
    unsigned Number = cast<OpResult>(V).getResultNumber();
    addRoots(Loop.getInitArgs()[Number], Out);
    addRoots(Loop.getYieldedValues()[Number], Out);
  }

  if (auto If = V.getDefiningOp<scf::IfOp>()) {
    unsigned Number = cast<OpResult>(V).getResultNumber();
    addRoots(If.thenYield().getOperand(Number), Out);
    addRoots(If.elseYield().getOperand(Number), Out);
  }
}

/// The kernel stores its results into the arguments one after another. Copy
/// those that may be in the memory of an argument that was already changed.
void addCopies(Block &Entry) {
  Operation *End = Entry.getTerminator();
  OpBuilder B(End);

  for (OpOperand &Result : End->getOpOperands()) {
    llvm::SetVector<Value> Roots;
    addRoots(Result.get(), Roots);

    bool Shared = llvm::any_of(Roots, [&](Value V) {
      auto Arg = dyn_cast<BlockArgument>(V);
      return Arg && Arg.getOwner() == &Entry &&
             Arg.getArgNumber() != Result.getOperandNumber() &&
             End->getOperand(Arg.getArgNumber()) != Arg;
    });
    if (!Shared || Result.get() == Entry.getArgument(Result.getOperandNumber()))
      continue;

    Result.set(bufferization::AllocTensorOp::create(
        B, End->getLoc(), cast<RankedTensorType>(Result.get().getType()),
        ValueRange(), Result.get()));
  }
}

/// Make the arguments of the kernel \p Func memory, into which it stores its
/// results.
void takeMemory(func::FuncOp Func) {
  Block &Entry = Func.getBody().front();
  OpBuilder B = OpBuilder::atBlockBegin(&Entry);
  Operation *End = Entry.getTerminator();
  Location Loc = Func.getLoc();
  SmallVector<Type> Types;

  addCopies(Entry);

  for (auto [I, Arg] : llvm::enumerate(Entry.getArguments())) {
    // The lengths come last.
    auto Ty = dyn_cast<RankedTensorType>(Arg.getType());
    if (!Ty)
      break;
    auto Memory = MemRefType::get(Ty.getShape(), Ty.getElementType());
    Value Last = End->getOperand(unsigned(I));
    bool Changed = Last != Arg;

    B.setInsertionPointToStart(&Entry);
    Arg.setType(Memory);
    auto Before = bufferization::ToTensorOp::create(B, Loc, Ty, Arg,
                                                    /*restrict=*/true,
                                                    /*writable=*/Changed);
    Arg.replaceAllUsesExcept(Before, Before);
    Types.push_back(Memory);

    if (!Changed)
      continue;

    B.setInsertionPoint(End);
    auto Store = bufferization::MaterializeInDestinationOp::create(
        B, Loc, End->getOperand(unsigned(I)), Arg);
    Store.setRestrict(true);
    Store.setWritable(true);
  }

  End->setOperands({});
  Types.append(Func.getNumArguments() - Types.size(), B.getIndexType());
  Func.setFunctionType(B.getFunctionType(Types, {}));
}

/// Replace all tensors of \p Func by memory.
LogicalResult bufferize(func::FuncOp Func) {
  IRRewriter Rewriter(Func.getContext());
  if (failed(bufferization::eliminateEmptyTensors(Rewriter, Func)))
    return failure();

  // This may leave several tensors for one argument. The analysis only sees
  // which of them depend on each other if they are the same value.
  for (BlockArgument Arg : Func.getArguments()) {
    bufferization::ToTensorOp First;
    Func.walk([&](bufferization::ToTensorOp Now) {
      if (Now.getBuffer() != Arg)
        return;
      if (First)
        Rewriter.replaceOp(Now, First);
      else
        First = Now;
    });
  }

  bufferization::OneShotBufferizationOptions Options;
  bufferization::BufferizationState State;
  Options.allowReturnAllocsFromLoops = true;
  Options.bufferAlignment = 64;

  return bufferization::runOneShotBufferize(Func, Options, State);
}

struct BufferizeKernels
    : PassWrapper<BufferizeKernels, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BufferizeKernels)

  StringRef getArgument() const final { return "yo-place"; }
  StringRef getDescription() const final { return "Give tensors memory"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<bufferization::BufferizationDialect, memref::MemRefDialect>();
  }

  void runOnOperation() final {
    for (auto Func : getOperation().getOps<func::FuncOp>()) {
      if (Func->hasAttr(mark::Step))
        continue;
      takeMemory(Func);
      if (failed(bufferize(Func)))
        return signalPassFailure();
    }
  }
};

/// The same for steps.
struct BufferizeSteps
    : PassWrapper<BufferizeSteps, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BufferizeSteps)

  StringRef getArgument() const final { return "yo-settle"; }
  StringRef getDescription() const final { return "Give steps memory"; }

  void getDependentDialects(DialectRegistry &R) const final {
    R.insert<arith::ArithDialect, bufferization::BufferizationDialect,
             memref::MemRefDialect>();
  }

  void runOnOperation() final {
    func::FuncOp Func = getOperation();
    if (!Func->hasAttr(mark::Step))
      return;

    BlockArgument Out = takeStep(Func);
    if (failed(bufferize(Func)))
      return signalPassFailure();

    // A step in place reads what it will replace.
    for (BlockArgument Arg : Func.getArguments()) {
      if (Func.removeArgAttr(Arg.getArgNumber(), mark::Same))
        Arg.replaceAllUsesWith(Out);
    }

    if (failed(moveToStack(Func)))
      signalPassFailure();
  }

  BlockArgument takeStep(func::FuncOp Func);
  LogicalResult moveToStack(func::FuncOp Func);
};

/// Return the memory of type \p Ty with the lengths \p Lengths that starts at
/// \p Start.
Value getWhole(OpBuilder &B, Value Start, MemRefType Ty,
               ArrayRef<OpFoldResult> Lengths) {
  Location Loc = Start.getLoc();
  SmallVector<OpFoldResult> Strides(Lengths.size());
  OpFoldResult Stride = B.getIndexAttr(1);
  for (size_t I = Lengths.size(); I--;) {
    Strides[I] = Stride;
    if (!I)
      break;
    auto X = getConstantIntValue(Stride), Y = getConstantIntValue(Lengths[I]);
    if (X && Y)
      Stride = B.getIndexAttr(*X * *Y);
    else
      Stride = arith::MulIOp::create(
                   B, Loc, getValueOrCreateConstantIndexOp(B, Loc, Stride),
                   getValueOrCreateConstantIndexOp(B, Loc, Lengths[I]),
                   arith::IntegerOverflowFlags::nsw)
                   .getResult();
  }
  Value Whole = memref::ReinterpretCastOp::create(
      B, Loc, Start, B.getIndexAttr(0), Lengths, Strides);
  return memref::CastOp::create(B, Loc, Ty, Whole);
}

/// Make the tensors that \p Func takes memory. Return the output.
BlockArgument BufferizeSteps::takeStep(func::FuncOp Func) {
  Block &Entry = Func.getBody().front();
  Operation *End = Entry.getTerminator();
  OpBuilder B(Func.getContext());
  BlockArgument Out;
  Value Target;

  // The output is the last tensor.
  for (BlockArgument Arg : Entry.getArguments()) {
    if (isa<RankedTensorType>(Arg.getType()))
      Out = Arg;
  }

  B.setInsertionPointToStart(&Entry);
  for (BlockArgument Arg : Entry.getArguments()) {
    auto Ty = dyn_cast<RankedTensorType>(Arg.getType());
    if (!Ty)
      continue;

    // Without known lengths, the argument is only the start of the memory.
    SmallVector<OpFoldResult> Lengths = findLengths(Arg);
    bool IsKnown = Ty.hasStaticShape();
    auto Memory = MemRefType::get(Ty.getShape(), Ty.getElementType());
    SmallVector<Operation *> Users(Arg.getUsers());
    Arg.setType(IsKnown ? Memory : MemRefType::get({}, Ty.getElementType()));
    Value Whole = IsKnown ? Value(Arg) : getWhole(B, Arg, Memory, Lengths);
    auto Before = bufferization::ToTensorOp::create(B, Func.getLoc(), Ty, Whole,
                                                    /*restrict=*/true,
                                                    /*writable=*/Arg == Out);
    Arg.replaceUsesWithIf(Before, [&](OpOperand &Use) {
      return llvm::is_contained(Users, Use.getOwner());
    });
    if (Arg == Out)
      Target = Whole;
  }

  B.setInsertionPoint(End);
  auto Store = bufferization::MaterializeInDestinationOp::create(
      B, Func.getLoc(), End->getOperand(0), Target);
  Store.setRestrict(true);
  Store.setWritable(true);

  End->setOperands({});
  Func.setFunctionType(B.getFunctionType(Entry.getArgumentTypes(), {}));

  return Out;
}

/// Move temporary memory of \p Func to the stack.
LogicalResult BufferizeSteps::moveToStack(func::FuncOp Func) {
  resolveLengths(Func);
  SmallVector<memref::AllocOp> All;
  Func.walk([&](memref::AllocOp Op) { All.push_back(Op); });

  for (memref::AllocOp Op : All) {
    MemRefType Ty = Op.getType(), Own = Ty;
    if (!Ty.hasStaticShape()) {
      RankedTensorType Room = findRoom(Op.getMixedSizes(), Ty.getElementType());
      if (Room)
        Ty = MemRefType::get(Room.getShape(), Ty.getElementType());
    }
    if (!Ty.hasStaticShape() ||
        Ty.getNumElements() * Ty.getElementTypeBitWidth() > 8 * MaxStackBytes)
      return Op.emitError("a step needs too much memory of its own");

    OpBuilder B = OpBuilder::atBlockBegin(&Func.getBody().front());
    auto Stack =
        memref::AllocaOp::create(B, Op.getLoc(), Ty, B.getI64IntegerAttr(64));
    if (Ty == Own) {
      Op.replaceAllUsesWith(Stack.getResult());
      Op.erase();
      continue;
    }
    // The rows only have the length that is needed.
    B.setInsertionPoint(Op);
    Value Start = memref::ReinterpretCastOp::create(
        B, Op.getLoc(), MemRefType::get({}, Ty.getElementType()), Stack,
        B.getIndexAttr(0), ArrayRef<OpFoldResult>(), ArrayRef<OpFoldResult>());
    Op.replaceAllUsesWith(getWhole(B, Start, Own, Op.getMixedSizes()));
    Op.erase();
  }

  return success();
}

} // namespace

std::unique_ptr<Pass> createBufferizeKernelsPass() {
  return std::make_unique<BufferizeKernels>();
}

std::unique_ptr<Pass> createBufferizeStepsPass() {
  return std::make_unique<BufferizeSteps>();
}

} // namespace yo
