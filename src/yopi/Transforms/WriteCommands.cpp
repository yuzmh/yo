//===- WriteCommands.cpp - Commands and the arena -------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Tensors that are not needed at the same time overlap in the arena. A loop
// that computes a tensor from its own old elements gets two buffers and
// exchanges them, instead of copying one into the other.
//
//===----------------------------------------------------------------------===//

#include "yopi/Pipeline.h"
#include "yopi/Support/Error.h"
#include "yopi/IR/YopiDialect.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;

namespace yopi {

namespace {

/// Memory of the arena, and the commands between which it is in use.
struct LiveRange {
    uint64_t Size;
    size_t First, Last;
    uint64_t Offset = 0;
};

/// Writes the commands of a kernel.
class Planner {
public:
    Planner(func::FuncOp Func, CompiledKernel &P) : Func(Func), P(P) {}

    LogicalResult run();

private:
    func::FuncOp Func;
    CompiledKernel &P;

    llvm::DenseMap<Value, uint32_t> Slots;
    llvm::DenseMap<Value, uint32_t> Depths;
    std::vector<LiveRange> Spans;

    /// For each slot in the arena, its block, and -1 for others.
    std::vector<int> RangeOf;

    /// Slots that exchange their memory, as pairs.
    std::vector<std::pair<uint32_t, uint32_t>> Pairs;

    static uint64_t getSizeInBytes(Value V);
    uint32_t createSlot(SlotOrigin Origin, uint64_t Val, int Blk);
    int createLiveRange(uint64_t Size);
    uint32_t createBlock(uint64_t Size);
    Command &add(CommandKind Kind, uint32_t A = 0, uint32_t B = 0);
    void copy(uint32_t From, uint32_t To, uint64_t Size);

    LogicalResult visit(Block &Blk, uint32_t Depth);
    LogicalResult visitStep(StepOp Op);
    LogicalResult visitConstant(memref::GetGlobalOp Op);
    LogicalResult visitLoop(scf::ForOp Op, uint32_t Depth);
    bool isFree(Value V, scf::ForOp Loop);
    void turn(scf::ForOp Op, ArrayRef<uint32_t> Now);

    void use(uint32_t Slot, size_t At);
    void findLiveRanges();
    void assign();
};

uint64_t Planner::getSizeInBytes(Value V)
{
    auto Ty = cast<MemRefType>(V.getType());
    uint64_t Bits = uint64_t(Ty.getNumElements()) *
                    getStorageWidth(Ty.getElementType());

    return llvm::divideCeil(Bits, 8);
}

uint32_t Planner::createSlot(SlotOrigin Origin, uint64_t Val, int Blk)
{
    P.Slots.push_back({Origin, 0, Val});
    RangeOf.push_back(Blk);

    return uint32_t(P.Slots.size() - 1);
}

/// Return the number of a new span for \p Size bytes. Memory that is exchanged
/// with an argument has to live as long as the argument is in use, so that this
/// gets a span without bytes.
int Planner::createLiveRange(uint64_t Size)
{
    Spans.push_back({llvm::alignTo(Size, 64), SIZE_MAX, 0});

    return int(Spans.size()) - 1;
}

uint32_t Planner::createBlock(uint64_t Size)
{
    return createSlot(SlotOrigin::Arena, 0, createLiveRange(Size));
}

Command &Planner::add(CommandKind Kind, uint32_t A, uint32_t B)
{
    Command &C = P.Commands.emplace_back();

    C.Kind = Kind;
    C.A = A;
    C.B = B;

    return C;
}

void Planner::copy(uint32_t From, uint32_t To, uint64_t Size)
{
    Command &C = add(CommandKind::Copy, From, To);

    C.Size = Size;
    if (P.Slots[To].Origin == SlotOrigin::Argument)
        P.Slots[To].Written = 1;
}

LogicalResult Planner::visitStep(StepOp Op)
{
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
            Step.setArgAttr(unsigned(I), mark::Same,
                            UnitAttr::get(Op.getContext()));
        C.Slots.push_back(Slot);
    }
    for (Value V : Op.getOutputs()) {
        uint32_t Slot = Slots.at(V);
        C.Slots.push_back(Slot);
        P.Slots[Slot].Written = 1;
    }
    for (Value V : Op.getScalars())
        C.Loops.push_back(Depths.at(V));

    return success();
}

LogicalResult Planner::visitConstant(memref::GetGlobalOp Op)
{
    auto Global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
        Op, Op.getNameAttr());
    auto All = cast<DenseElementsAttr>(*Global.getInitialValue());
    unsigned Bits = All.getElementType().getIntOrFloatBitWidth();
    unsigned Room = getStorageWidth(All.getElementType());

    P.Constants.resize(llvm::alignTo(P.Constants.size(), 64));
    uint64_t Start = P.Constants.size();
    P.Constants.resize(Start + getSizeInBytes(Op));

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
Value strip(Value V)
{
    while (auto Cast = V.getDefiningOp<memref::CastOp>())
        V = Cast.getSource();

    return V;
}

/// Add the operations that use the memory \p V to \p Out.
void addUses(Value V, SmallVectorImpl<Operation *> &Out)
{
    for (Operation *User : V.getUsers()) {
        if (auto Cast = dyn_cast<memref::CastOp>(User))
            addUses(Cast, Out);
        else
            Out.push_back(User);
    }
}

/// Return whether nobody needs the elements of \p V after \p Loop has begun
/// with them, and the memory may be written.
bool Planner::isFree(Value V, scf::ForOp Loop)
{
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
        return Copy && strip(Copy.getTarget()) == V &&
               strip(Copy.getSource()) != V;
    }

    // An argument may only be written if the kernel stores into it.
    return !isa<BlockArgument>(V) || Blk != &Func.front();
}

/// At the end of an iteration of \p Op, let the slots \p Now of its values
/// point to what the iteration yielded.
void Planner::turn(scf::ForOp Op, ArrayRef<uint32_t> Now)
{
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
        bool Inside = Maker ? Op->isProperAncestor(Maker)
                            : llvm::is_contained(Now, Next);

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
        copy(PlaceOf(Next), Now[I], getSizeInBytes(Op.getInitArgs()[I]));
}

LogicalResult Planner::visitLoop(scf::ForOp Op, uint32_t Depth)
{
    IntegerAttr Lower, Upper;
    matchPattern(Op.getLowerBound(), m_Constant(&Lower));
    matchPattern(Op.getUpperBound(), m_Constant(&Upper));

    SmallVector<uint32_t> Now;
    for (auto [Init, Arg] :
         llvm::zip(Op.getInitArgs(), Op.getRegionIterArgs())) {
        uint32_t Old = Slots.at(Init);
        uint32_t Slot;

        if (!isFree(Init, Op)) {
            Slot = createBlock(getSizeInBytes(Init));
            copy(Old, Slot, getSizeInBytes(Init));
        } else if (llvm::is_contained(Func.getArguments(), strip(Init))) {
            // The slot of the argument itself never changes.
            Slot = createSlot(SlotOrigin::Argument, P.Slots[Old].Value,
                           createLiveRange(0));
            P.Slots[Old].Written = P.Slots[Slot].Written = 1;
        } else {
            Slot = Old;
        }

        Now.push_back(Slot);
        Slots[Arg] = Slot;
    }

    Depths[Op.getInductionVar()] = Depth;
    add(CommandKind::Loop).Size = uint64_t(Upper.getInt() - Lower.getInt());

    if (failed(visit(*Op.getBody(), Depth + 1)))
        return failure();

    turn(Op, Now);
    add(CommandKind::End);

    for (auto [Result, Slot] : llvm::zip(Op.getResults(), Now))
        Slots[Result] = Slot;

    return success();
}

LogicalResult Planner::visit(Block &Blk, uint32_t Depth)
{
    for (Operation &Op : Blk.without_terminator()) {
        LogicalResult Result = success();

        if (auto Step = dyn_cast<StepOp>(Op))
            Result = visitStep(Step);
        else if (auto Loop = dyn_cast<scf::ForOp>(Op))
            Result = visitLoop(Loop, Depth);
        else if (auto Constant = dyn_cast<memref::GetGlobalOp>(Op))
            Result = visitConstant(Constant);
        else if (auto Memory = dyn_cast<memref::AllocOp>(Op))
            Slots[Memory] = createBlock(getSizeInBytes(Memory));
        else if (auto Move = dyn_cast<memref::CopyOp>(Op))
            copy(Slots.at(Move.getSource()), Slots.at(Move.getTarget()),
                 getSizeInBytes(Move.getSource()));
        else if (auto Cast = dyn_cast<memref::CastOp>(Op))
            Slots[Cast] = Slots.at(Cast.getSource());
        else if (!isa<arith::ConstantOp>(Op))
            Result = reportError("internal: %s is left in a kernel",
                          Op.getName().getStringRef().str().c_str());

        if (failed(Result))
            return failure();
    }

    return success();
}

/// Note that command \p At uses \p Slot.
void Planner::use(uint32_t Slot, size_t At)
{
    if (RangeOf[Slot] < 0)
        return;

    LiveRange &Blk = Spans[size_t(RangeOf[Slot])];
    Blk.First = std::min(Blk.First, At);
    Blk.Last = std::max(Blk.Last, At);
}

/// Find out when each block is in use.
void Planner::findLiveRanges()
{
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

/// Give each block an offset. Large spans come first, and each takes the
/// smallest gap that is free as long as it lives.
void Planner::assign()
{
    std::vector<LiveRange *> Order;
    for (LiveRange &Blk : Spans) {
        if (Blk.Size && Blk.First != SIZE_MAX)
            Order.push_back(&Blk);
    }
    llvm::stable_sort(Order, [](LiveRange *A, LiveRange *B) {
        return A->Size > B->Size;
    });

    std::vector<LiveRange *> Placed;
    for (LiveRange *Blk : Order) {
        uint64_t Best = 0, Bestgap = UINT64_MAX, End = 0;

        for (LiveRange *Other : Placed) {
            if (Other->Last < Blk->First || Other->First > Blk->Last)
                continue;
            uint64_t Gap = Other->Offset > End ? Other->Offset - End : 0;
            if (Gap >= Blk->Size && Gap < Bestgap) {
                Best = End;
                Bestgap = Gap;
            }
            End = std::max(End, Other->Offset + Other->Size);
        }

        Blk->Offset = Bestgap == UINT64_MAX ? End : Best;
        P.ArenaSize = std::max(P.ArenaSize, Blk->Offset + Blk->Size);

        auto After = llvm::partition_point(
            Placed, [&](LiveRange *X) { return X->Offset < Blk->Offset; });
        Placed.insert(After, Blk);
    }

    for (size_t I = 0; I < P.Slots.size(); I++) {
        if (P.Slots[I].Origin == SlotOrigin::Arena)
            P.Slots[I].Value = Spans[size_t(RangeOf[I])].Offset;
    }
}

LogicalResult Planner::run()
{
    for (auto [I, Arg] : llvm::enumerate(Func.getArguments()))
        Slots[Arg] = createSlot(SlotOrigin::Argument, I, -1);

    if (failed(visit(Func.getBody().front(), 0)))
        return failure();

    findLiveRanges();
    assign();

    return success();
}

} // namespace

LogicalResult writeCommands(func::FuncOp Func, CompiledKernel &P)
{
    return Planner(Func, P).run();
}

} // namespace yopi
