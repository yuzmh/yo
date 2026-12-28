//===- WriteCommands.cpp - Commands and the arena -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Tensors that are not needed at the same time overlap in the arena. A loop
// that computes a tensor from its own old elements gets two buffers and
// exchanges them, instead of copying one into the other.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "yo/IR/YoDialect.h"
#include "yo/Pipeline.h"
#include "yo/Support/Error.h"
#include "yo/Transforms/Shapes.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace yo {

namespace {

/// The bytes of memory, or the bits without its unknown lengths, and these.
struct MemorySize {
  uint64_t Size;
  std::vector<int64_t> Lengths;
};

/// Writes the commands of a kernel.
class Planner {
public:
  Planner(func::FuncOp Func, const TargetInfo &Target, CompiledKernel &P)
      : Func(Func), Target(Target), P(P) {}

  LogicalResult run();

private:
  func::FuncOp Func;
  const TargetInfo &Target;
  CompiledKernel &P;

  llvm::DenseMap<Value, uint32_t> Slots;
  llvm::DenseMap<Value, uint32_t> Depths;
  llvm::DenseMap<Value, uint32_t> Flags;
  std::vector<LiveRange> Spans;

  /// For each slot in the arena, its block, and -1 for others.
  std::vector<int> RangeOf;

  /// Slots that exchange their memory, as pairs.
  std::vector<std::pair<uint32_t, uint32_t>> Pairs;

  int64_t getLength(Value V);
  MemorySize getSize(Value V);
  uint32_t createSlot(SlotOrigin Origin, uint64_t Val, int Blk);
  int createLiveRange(MemorySize Size);
  uint32_t createBlock(MemorySize Size);
  Command &add(CommandKind Kind, uint32_t A = 0, uint32_t B = 0);
  void copy(uint32_t From, uint32_t To, MemorySize Size);

  LogicalResult visit(Block &Blk, uint32_t Depth);
  void visitCopy(memref::CopyOp Op);
  void visitSelect(arith::SelectOp Op);
  LogicalResult visitStep(StepOp Op);
  LogicalResult visitConstant(memref::GetGlobalOp Op);
  LogicalResult visitLoop(scf::ForOp Op, uint32_t Depth);
  LogicalResult visitIf(scf::IfOp Op, uint32_t Depth);
  uint32_t getFlag(Value V) { return V ? Flags.at(V) : NoFlag; }
  bool isFree(Value V, scf::ForOp Loop);
  void turn(scf::ForOp Op, ArrayRef<uint32_t> Now);

  void use(uint32_t Slot, size_t At);
  void findLiveRanges();
  void assign();
};

/// Return the length that the argument \p V of the kernel is.
int64_t Planner::getLength(Value V) {
  auto Sizes = Func->getAttrOfType<DenseI64ArrayAttr>(mark::Sizes);
  return Sizes[size_t(cast<BlockArgument>(V).getArgNumber()) + Sizes.size() -
               Func.getNumArguments()];
}

MemorySize Planner::getSize(Value V) {
  auto Ty = cast<MemRefType>(V.getType());
  MemorySize Out = {getStorageWidth(Ty.getElementType()), {}};
  for (OpFoldResult N : findLengths(V)) {
    if (auto Number = getConstantIntValue(N))
      Out.Size *= uint64_t(*Number);
    else
      Out.Lengths.push_back(getLength(cast<Value>(N)));
  }
  if (Out.Lengths.empty())
    Out.Size = llvm::divideCeil(Out.Size, 8);
  return Out;
}

uint32_t Planner::createSlot(SlotOrigin Origin, uint64_t Val, int Blk) {
  P.Slots.push_back({Origin, 0, Val});
  RangeOf.push_back(Blk);

  return uint32_t(P.Slots.size() - 1);
}

/// Return the number of a new span for \p Size bytes. Memory that is exchanged
/// with an argument has to live as long as the argument is in use, so that this
/// gets a span without bytes.
int Planner::createLiveRange(MemorySize Size) {
  if (Size.Lengths.empty())
    Size.Size = llvm::alignTo(Size.Size, 64);
  Spans.push_back({Size.Size, SIZE_MAX, 0, 0, std::move(Size.Lengths)});

  return int(Spans.size()) - 1;
}

uint32_t Planner::createBlock(MemorySize Size) {
  return createSlot(SlotOrigin::Arena, 0, createLiveRange(std::move(Size)));
}

Command &Planner::add(CommandKind Kind, uint32_t A, uint32_t B) {
  Command &C = P.Commands.emplace_back();

  C.Kind = Kind;
  C.A = A;
  C.B = B;

  return C;
}

void Planner::copy(uint32_t From, uint32_t To, MemorySize Size) {
  Command &C = add(CommandKind::Copy, From, To);

  C.Size = Size.Size;
  C.Lengths = std::move(Size.Lengths);
  if (P.Slots[To].Origin == SlotOrigin::Argument)
    P.Slots[To].Written = 1;
}

LogicalResult Planner::visitStep(StepOp Op) {
  auto Step = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      Op, Op.getCalleeAttr());
  Command &C = add(CommandKind::Step, uint32_t(P.Names.size()));

  P.Names.push_back(Op.getCallee().str());
  C.Extent.Work = Step->getAttrOfType<IntegerAttr>(mark::Work).getInt();
  C.Extent.Units = Step->getAttrOfType<IntegerAttr>(mark::Units).getInt();

  uint32_t Output = Slots.at(Op.getOutputs()[0]);
  for (auto [I, V] : llvm::enumerate(Op.getInputs())) {
    uint32_t Slot = Slots.at(V);
    if (Slot == Output)
      Step.setArgAttr(unsigned(I), mark::Same, UnitAttr::get(Op.getContext()));
    C.Slots.push_back(Slot);
  }
  for (Value V : Op.getOutputs()) {
    uint32_t Slot = Slots.at(V);
    C.Slots.push_back(Slot);
    P.Slots[Slot].Written = 1;
  }
  for (Value V : Op.getScalars()) {
    auto Depth = Depths.find(V);
    if (Depth != Depths.end())
      C.Numbers.push_back({StepNumber::Iteration, Depth->second});
    else
      C.Numbers.push_back({StepNumber::Length, getLength(V)});
  }
  if (auto Terms = Step->getAttrOfType<DenseI64ArrayAttr>(mark::WorkTerms))
    C.WorkTerms = Terms.asArrayRef().vec();
  if (auto Terms = Step->getAttrOfType<DenseI64ArrayAttr>(mark::UnitTerms)) {
    C.UnitTerms = Terms.asArrayRef().vec();
    for (size_t I = 0; I < C.UnitTerms.size(); I += 2)
      C.UnitTerms[I] = getLength(Op->getOperand(unsigned(C.UnitTerms[I])));
    C.Numbers.push_back({StepNumber::Units, 0});
  }

  return success();
}

LogicalResult Planner::visitConstant(memref::GetGlobalOp Op) {
  auto Global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
      Op, Op.getNameAttr());
  auto All = cast<DenseElementsAttr>(*Global.getInitialValue());
  unsigned Bits = All.getElementType().getIntOrFloatBitWidth();
  unsigned Room = getStorageWidth(All.getElementType());

  P.Constants.resize(llvm::alignTo(P.Constants.size(), 64));
  uint64_t Start = P.Constants.size();
  P.Constants.resize(Start + getSize(Op).Size);

  size_t I = 0;
  for (Attribute X : All.getValues<Attribute>()) {
    auto Real = dyn_cast<FloatAttr>(X);
    APInt Val = Real ? Real.getValue().bitcastToAPInt()
                     : cast<IntegerAttr>(X).getValue();
    size_t At = I++ * Room;

    for (unsigned Done = 0; Done < Bits; Done += 8) {
      unsigned Count = std::min(Bits, 8u);
      uint64_t Byte = Val.extractBitsAsZExtValue(Count, Done);
      P.Constants[Start + (At + Done) / 8] |= char(Byte << At % 8);
    }
  }

  Slots[Op] = createSlot(SlotOrigin::Constant, Start, -1);

  return success();
}

/// Return the memory that \p V is, without the casts of its type.
Value strip(Value V) {
  while (auto Cast = V.getDefiningOp<memref::CastOp>())
    V = Cast.getSource();

  return V;
}

/// Add the operations that use the memory \p V to \p Out.
void addUses(Value V, SmallVectorImpl<Operation *> &Out) {
  for (Operation *User : V.getUsers()) {
    if (auto Cast = dyn_cast<memref::CastOp>(User))
      addUses(Cast, Out);
    else
      Out.push_back(User);
  }
}

/// Return whether nobody needs the elements of \p V after \p Loop has begun
/// with them, and the memory may be written.
bool Planner::isFree(Value V, scf::ForOp Loop) {
  Block *Blk = Loop->getBlock();
  SmallVector<Operation *> Users;

  V = strip(V);
  addUses(V, Users);

  // A loop around this one would need the elements again.
  if (V.getParentBlock() != Blk)
    return false;

  Operation *Next = nullptr;
  for (Operation *User : Users) {
    Operation *Here = Blk->findAncestorOpInBlock(*User);

    if (User == Loop || (Here != Loop && Here->isBeforeInBlock(Loop)))
      continue;
    if (User != Here)
      return false;
    if (!Next || User->isBeforeInBlock(Next))
      Next = User;
  }

  // The first use after the loop has to overwrite all elements.
  if (Next) {
    auto Copy = dyn_cast<memref::CopyOp>(Next);
    return Copy && strip(Copy.getTarget()) == V && strip(Copy.getSource()) != V;
  }

  // An argument may only be written if the kernel stores into it.
  return !isa<BlockArgument>(V) || Blk != &Func.front();
}

/// At the end of an iteration of \p Op, let the slots \p Now of its values
/// point to what the iteration yielded.
void Planner::turn(scf::ForOp Op, ArrayRef<uint32_t> Now) {
  // The slot that has the memory which slot I had before.
  llvm::DenseMap<uint32_t, uint32_t> Where;
  auto PlaceOf = [&](uint32_t Slot) {
    auto It = Where.find(Slot);
    return It == Where.end() ? Slot : It->second;
  };

  llvm::SmallDenseSet<uint32_t> Taken;
  SmallVector<std::pair<unsigned, uint32_t>> Copies;

  for (auto [I, V] : llvm::enumerate(Op.getYieldedValues())) {
    uint32_t Next = Slots.at(V);
    Operation *Maker = V.getDefiningOp();
    bool Inside =
        Maker ? Op->isProperAncestor(Maker) : llvm::is_contained(Now, Next);

    if (!Inside || !Taken.insert(Next).second) {
      Copies.push_back({unsigned(I), Next});
      continue;
    }

    uint32_t From = PlaceOf(Next), To = Now[I];
    if (From == To)
      continue;

    add(CommandKind::Swap, From, To);
    Pairs.push_back({From, To});

    // The memory that was in To is in From now.
    uint32_t Other = To;
    for (auto &Entry : Where) {
      if (Entry.second == To)
        Other = Entry.first;
    }
    Where[Next] = To;
    Where[Other] = From;
  }

  for (auto [I, Next] : Copies)
    copy(PlaceOf(Next), Now[I], getSize(Op.getInitArgs()[I]));
}

LogicalResult Planner::visitLoop(scf::ForOp Op, uint32_t Depth) {
  IntegerAttr Lower, Upper;
  matchPattern(Op.getLowerBound(), m_Constant(&Lower));
  matchPattern(Op.getUpperBound(), m_Constant(&Upper));

  SmallVector<uint32_t> Now;
  for (auto [Init, Arg] : llvm::zip(Op.getInitArgs(), Op.getRegionIterArgs())) {
    uint32_t Old = Slots.at(Init);
    uint32_t Slot;

    if (!isFree(Init, Op)) {
      Slot = createBlock(getSize(Init));
      copy(Old, Slot, getSize(Init));
    } else if (llvm::is_contained(Func.getArguments(), strip(Init))) {
      // The slot of the argument itself never changes.
      Slot = createSlot(SlotOrigin::Argument, P.Slots[Old].Value,
                        createLiveRange({0, {}}));
      P.Slots[Old].Written = P.Slots[Slot].Written = 1;
    } else {
      Slot = Old;
    }

    Now.push_back(Slot);
    Slots[Arg] = Slot;
  }

  Depths[Op.getInductionVar()] = Depth;
  WhileOp While;
  for (auto X : Op.getBody()->getOps<WhileOp>())
    While = X;
  add(CommandKind::Loop, While ? getFlag(While.getFirst()) : NoFlag).Size =
      uint64_t(Upper.getInt() - Lower.getInt());

  if (failed(visit(*Op.getBody(), Depth + 1)))
    return failure();

  turn(Op, Now);
  add(CommandKind::End, While ? getFlag(While.getNext()) : NoFlag);

  for (auto [Result, Slot] : llvm::zip(Op.getResults(), Now))
    Slots[Result] = Slot;

  return success();
}

/// Run one of two blocks. Its values either have the same memory in both, or go
/// to a new block of memory: by an exchange if the block of commands made them,
/// and else by a copy.
LogicalResult Planner::visitIf(scf::IfOp Op, uint32_t Depth) {
  size_t Begin = P.Commands.size();
  add(CommandKind::If, getFlag(Op.getCondition()));
  if (failed(visit(*Op.thenBlock(), Depth)))
    return failure();
  size_t Middle = P.Commands.size();
  bool HasElse = !Op.getElseRegion().empty();
  if (HasElse && failed(visit(*Op.elseBlock(), Depth)))
    return failure();

  // The commands that make the results, for each of the blocks.
  std::vector<Command> Moves[2];
  llvm::SmallDenseSet<uint32_t> Taken;
  auto Settle = [&](unsigned Block, Value V, uint32_t To) {
    uint32_t From = Slots.at(V);
    Operation *Maker = strip(V).getDefiningOp();
    bool Swaps = Maker && Op->isProperAncestor(Maker) &&
                 P.Slots[From].Origin != SlotOrigin::Constant &&
                 Taken.insert(From).second;
    Command C;
    C.Kind = Swaps ? CommandKind::Swap : CommandKind::Copy;
    C.A = From;
    C.B = To;
    if (!Swaps) {
      MemorySize Size = getSize(V);
      C.Size = Size.Size;
      C.Lengths = std::move(Size.Lengths);
    }
    if (Swaps)
      Pairs.push_back({From, To});
    // Copies come first, while all values are still in their own slots.
    Moves[Block].insert(Swaps ? Moves[Block].end() : Moves[Block].begin(),
                        std::move(C));
  };

  for (OpResult Result : Op.getResults()) {
    Value Then = Op.thenYield().getOperand(Result.getResultNumber());
    Value Else = Op.elseYield().getOperand(Result.getResultNumber());
    if (Slots.at(Then) == Slots.at(Else)) {
      Slots[Result] = Slots.at(Then);
      continue;
    }
    uint32_t To = createBlock(getSize(Result));
    Settle(0, Then, To);
    Settle(1, Else, To);
    Slots[Result] = To;
  }

  // The number of commands to pass over does not count from the start, so that
  // those of the second block may still move.
  llvm::append_range(P.Commands, Moves[1]);
  size_t Rest = P.Commands.size() - Middle;
  if (Rest) {
    Command Else;
    Else.Kind = CommandKind::Else;
    Else.Size = Rest;
    Moves[0].push_back(std::move(Else));
  }
  P.Commands.insert(P.Commands.begin() + ptrdiff_t(Middle), Moves[0].begin(),
                    Moves[0].end());
  P.Commands[Begin].Size = Middle + Moves[0].size() - Begin - 1;
  return success();
}

/// Return the parts of memory of type \p Ty outside of \p Box, which has
/// offsets and then sizes. Return nothing if there are too many.
std::vector<CopyPiece> getPiecesOutside(MemRefType Ty, ArrayRef<int64_t> Box) {
  constexpr size_t Most = 4096;
  unsigned Bits = getStorageWidth(Ty.getElementType());
  ArrayRef<int64_t> Shape = Ty.getShape();
  if (Bits < 8 || !Ty.hasStaticShape() || Box.size() != 2 * Shape.size())
    return {};

  // Of the elements that are inside in all dimensions before Dim, take those
  // that are outside in this one, with everything behind.
  std::vector<CopyPiece> Pieces;
  SmallVector<uint64_t> Starts = {0};
  uint64_t Bytes = uint64_t(Ty.getNumElements()) * Bits / 8;
  for (auto [Dim, Size] : llvm::enumerate(Shape)) {
    uint64_t First = uint64_t(Box[Dim]),
             Inside = uint64_t(Box[Dim + Shape.size()]);
    uint64_t Row = Bytes, Gap = Bytes / uint64_t(Size);
    uint64_t After = (uint64_t(Size) - First - Inside) * Gap;
    Bytes = Gap;

    // Rows at the same distance are one piece.
    SmallVector<uint64_t> Heads;
    uint64_t Count = 1;
    if (Dim) {
      Count = uint64_t(Box[Dim - 1 + Shape.size()]);
      for (size_t I = 0; I < Starts.size(); I += Count)
        Heads.push_back(Starts[I]);
    } else {
      Heads = Starts;
    }
    for (uint64_t Head : Heads) {
      if (First)
        Pieces.push_back({Head, First * Gap, Row, Count});
      if (After)
        Pieces.push_back({Head + (First + Inside) * Gap, After, Row, Count});
    }

    SmallVector<uint64_t> Next;
    if (Dim + 1 < Shape.size()) {
      if (Starts.size() * Inside > (1 << 16) || Pieces.size() > Most)
        return {};
      for (uint64_t Start : Starts) {
        for (uint64_t I = 0; I < Inside; ++I)
          Next.push_back(Start + (First + I) * Gap);
      }
    }
    Starts = std::move(Next);
  }
  return Pieces;
}

void Planner::visitCopy(memref::CopyOp Op) {
  uint32_t From = Slots.at(Op.getSource()), To = Slots.at(Op.getTarget());
  if (From == To)
    return;
  copy(From, To, getSize(Op.getSource()));

  // What the next step replaces does not have to be copied. A GPU copies all of
  // it faster than many parts.
  auto Step = dyn_cast_or_null<StepOp>(Op->getNextNode());
  if (Target.IsGPU || !Step || Step.getOutputs()[0] != Op.getTarget() ||
      llvm::is_contained(Step.getInputs(), Op.getTarget()))
    return;
  auto Func = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      Step, Step.getCalleeAttr());
  if (auto Box = Func->getAttrOfType<DenseI64ArrayAttr>(mark::Box))
    P.Commands.back().Pieces = getPiecesOutside(
        cast<MemRefType>(Op.getTarget().getType()), Box.asArrayRef());
}

/// MLIR makes this of conditions with empty blocks.
void Planner::visitSelect(arith::SelectOp Op) {
  MemorySize Size = getSize(Op);
  uint32_t To = createBlock(Size);
  add(CommandKind::If, getFlag(Op.getCondition())).Size = 2;
  copy(Slots.at(Op.getTrueValue()), To, Size);
  add(CommandKind::Else).Size = 1;
  copy(Slots.at(Op.getFalseValue()), To, Size);
  Slots[Op] = To;
}

LogicalResult Planner::visit(Block &Blk, uint32_t Depth) {
  for (Operation &Op : Blk.without_terminator()) {
    LogicalResult Result = success();

    if (auto Step = dyn_cast<StepOp>(Op))
      Result = visitStep(Step);
    else if (auto Loop = dyn_cast<scf::ForOp>(Op))
      Result = visitLoop(Loop, Depth);
    else if (auto If = dyn_cast<scf::IfOp>(Op))
      Result = visitIf(If, Depth);
    else if (auto Test = dyn_cast<TestOp>(Op))
      add(CommandKind::Test, Slots.at(Test.getSource()),
          Flags[Test] = P.NumFlags++);
    else if (auto Constant = dyn_cast<memref::GetGlobalOp>(Op))
      Result = visitConstant(Constant);
    else if (auto Memory = dyn_cast<memref::AllocOp>(Op))
      Slots[Memory] = createBlock(getSize(Memory));
    else if (auto Move = dyn_cast<memref::CopyOp>(Op))
      visitCopy(Move);
    else if (auto Cast = dyn_cast<memref::CastOp>(Op))
      Slots[Cast] = Slots.at(Cast.getSource());
    else if (auto Pick = dyn_cast<arith::SelectOp>(Op))
      visitSelect(Pick);
    else if (!isa<arith::ConstantOp, WhileOp>(Op))
      Result = reportError("internal: %s is left in a kernel",
                           Op.getName().getStringRef().str().c_str());

    if (failed(Result))
      return failure();
  }

  return success();
}

/// Note that command \p At uses \p Slot.
void Planner::use(uint32_t Slot, size_t At) {
  if (RangeOf[Slot] < 0)
    return;

  LiveRange &Blk = Spans[size_t(RangeOf[Slot])];
  Blk.First = std::min(Blk.First, At);
  Blk.Last = std::max(Blk.Last, At);
}

/// Find out when each block is in use.
void Planner::findLiveRanges() {
  std::vector<size_t> Begins;
  std::vector<std::pair<size_t, size_t>> Loops;

  for (size_t I = 0; I < P.Commands.size(); I++) {
    const Command &C = P.Commands[I];

    if (C.Kind == CommandKind::Loop)
      Begins.push_back(I);
    if (C.Kind == CommandKind::End) {
      Loops.push_back({Begins.back(), I});
      Begins.pop_back();
    }
    if (C.Kind == CommandKind::Copy || C.Kind == CommandKind::Swap) {
      use(C.A, I);
      use(C.B, I);
    }
    if (C.Kind == CommandKind::Test)
      use(C.A, I);
    for (uint32_t Slot : C.Slots)
      use(Slot, I);
  }

  // Blocks that are exchanged live as long as each other, and in all iterations
  // of the loop. What enters or leaves a loop also stays for all of it. Repeat
  // this until nothing changes.
  for (bool Again = true; Again;) {
    Again = false;

    auto Widen = [&](LiveRange &Blk, size_t First, size_t Last) {
      if (Blk.First <= First && Blk.Last >= Last)
        return;
      Blk.First = std::min(Blk.First, First);
      Blk.Last = std::max(Blk.Last, Last);
      Again = true;
    };

    for (auto [Begin, End] : Loops) {
      for (LiveRange &Blk : Spans) {
        bool Before = Blk.First < Begin && Blk.Last >= Begin;
        bool After = Blk.First <= End && Blk.Last > End;
        if ((Before || After) && Blk.First <= End)
          Widen(Blk, Begin, End);
      }

      for (size_t I = Begin; I < End; I++) {
        const Command &C = P.Commands[I];
        if (C.Kind != CommandKind::Swap)
          continue;
        for (uint32_t Slot : {C.A, C.B}) {
          if (RangeOf[Slot] >= 0)
            Widen(Spans[size_t(RangeOf[Slot])], Begin, End);
        }
      }
    }

    for (auto [A, B] : Pairs) {
      if (RangeOf[A] < 0 || RangeOf[B] < 0)
        continue;
      LiveRange &X = Spans[size_t(RangeOf[A])];
      LiveRange &Y = Spans[size_t(RangeOf[B])];
      Widen(X, Y.First, Y.Last);
      Widen(Y, X.First, X.Last);
    }
  }
}

/// Place the blocks, or leave that to the launch if it has to find lengths.
void Planner::assign() {
  P.HasUnknown = Func->hasAttr(mark::Sizes);
  if (!P.HasUnknown)
    P.ArenaSize = placeRanges(Spans);

  for (size_t I = 0; I < P.Slots.size(); I++) {
    if (P.Slots[I].Origin == SlotOrigin::Arena)
      P.Slots[I].Value = P.HasUnknown ? uint64_t(RangeOf[I])
                                      : Spans[size_t(RangeOf[I])].Offset;
  }
  if (P.HasUnknown)
    P.Ranges = std::move(Spans);
}

LogicalResult Planner::run() {
  resolveLengths(Func);
  for (auto [I, Arg] : llvm::enumerate(Func.getArguments())) {
    if (isa<MemRefType>(Arg.getType()))
      Slots[Arg] = createSlot(SlotOrigin::Argument, I, -1);
  }

  if (failed(visit(Func.getBody().front(), 0)))
    return failure();

  findLiveRanges();
  assign();

  return success();
}

} // namespace

LogicalResult writeCommands(func::FuncOp Func, const TargetInfo &Target,
                            CompiledKernel &P) {
  return Planner(Func, Target, P).run();
}

} // namespace yo
