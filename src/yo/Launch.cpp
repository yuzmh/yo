//===- Launch.cpp - Compilation and launches ------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Impl.h"
#include "yo/Pipeline.h"
#include "yo/Support/Error.h"
#include "yo/Support/Size.h"

using namespace mlir;
using namespace yo;
using namespace yo::detail;

namespace {

/// The state of a launch.
struct Launcher {
  Device &Dev;
  CompiledKernel &Program;
  const LaunchPlan &Plan;

  /// The memory of each slot.
  SmallVector<void *, 16> Slots;

  /// The iterations of the loops around the present command.
  SmallVector<int64_t, 4> Loops;

  /// The conditions that were tested.
  SmallVector<bool, 4> Flags;

  /// Whether the innermost loop goes on.
  bool GoesOn = true;

  bool isSet(uint32_t Flag) const { return Flag == NoFlag || Flags[Flag]; }
  size_t findEnd(size_t At) const;
  LogicalResult run(size_t &At);
  LogicalResult runStep(const Command &C);
  LogicalResult runCopy(const Command &C);
};

} // namespace

LogicalResult Launcher::runStep(const Command &C) {
  SmallVector<void *, 16> Pointers;
  SmallVector<int64_t, 4> Scalars;
  for (uint32_t Slot : C.Slots)
    Pointers.push_back(Slots[Slot]);
  for (const StepNumber &N : C.Numbers)
    Scalars.push_back(N.Origin == StepNumber::Iteration ? Loops[size_t(N.Value)]
                                                        : N.Value);
  return Dev.run(*Program.Code, C.A, Pointers, Scalars, C.Extent);
}

LogicalResult Launcher::runCopy(const Command &C) {
  if (C.Pieces.empty())
    return Dev.copy(Slots[C.B], Slots[C.A], C.Size);

  for (const CopyPiece &Piece : C.Pieces) {
    for (uint64_t I = 0; I < Piece.Count; ++I) {
      uint64_t Offset = Piece.Offset + I * Piece.Stride;
      if (failed(Dev.copy(static_cast<char *>(Slots[C.B]) + Offset,
                          static_cast<char *>(Slots[C.A]) + Offset,
                          Piece.Size)))
        return failure();
    }
  }
  return success();
}

/// Return the number of the command that ends the loop \p At.
size_t Launcher::findEnd(size_t At) const {
  for (size_t Depth = 0;; ++At) {
    Depth += Plan.Commands[At].Kind == CommandKind::Loop;
    if (Plan.Commands[At].Kind == CommandKind::End && !--Depth)
      return At;
  }
}

/// Run the commands from number \p At to the end of the loop or of the program,
/// and set \p At to the command after them.
LogicalResult Launcher::run(size_t &At) {
  for (; At < Plan.Commands.size(); ++At) {
    const Command &C = Plan.Commands[At];

    switch (C.Kind) {
    case CommandKind::Step:
      if (failed(runStep(C)))
        return failure();
      break;

    case CommandKind::Copy:
      if (Slots[C.A] != Slots[C.B] && failed(runCopy(C)))
        return failure();
      break;

    case CommandKind::Swap:
      std::swap(Slots[C.A], Slots[C.B]);
      break;

    case CommandKind::Test: {
      uint8_t Bit = 0;
      if (failed(Dev.read(&Bit, Slots[C.A], 1)))
        return failure();
      Flags[C.B] = Bit & 1;
      break;
    }

    case CommandKind::If:
      if (!Flags[C.A])
        At += C.Size;
      break;

    case CommandKind::Else:
      At += C.Size;
      break;

    case CommandKind::Loop: {
      // The search for the end is only needed without any iteration.
      size_t End = At;
      Loops.push_back(0);
      GoesOn = isSet(C.A);
      for (uint64_t I = 0; I < C.Size && GoesOn; ++I) {
        Loops.back() = int64_t(I);
        End = At + 1;
        if (failed(run(End)))
          return failure();
      }
      GoesOn = true;
      if (End == At)
        End = findEnd(At);
      Loops.pop_back();
      At = End;
      break;
    }

    case CommandKind::End:
      GoesOn = isSet(C.A);
      return success();
    }
  }
  return success();
}

/// Make sure that the arena has \p Size bytes.
static LogicalResult reserveArena(ContextImpl &Ctx, size_t Size) {
  if (Size <= Ctx.ArenaSize)
    return success();

  if (failed(Ctx.Dev->wait()))
    return failure();
  if (Ctx.Arena)
    Ctx.Dev->release(Ctx.Arena, Ctx.ArenaSize);

  ++Ctx.Epoch;
  Ctx.Arena = Ctx.Dev->allocate(Size);
  Ctx.ArenaSize = Ctx.Arena ? Size : 0;
  if (!Ctx.Arena)
    return reportError("there is no memory for %zu bytes of temporary values",
                       Size);
  return success();
}

/// Return a length that may be dynamic as text.
static std::string getText(int64_t Size, ArrayRef<int64_t> Known) {
  return std::to_string(getActualSize(Size, Known));
}

/// Find the dynamic lengths of \p K in the shape of argument \p I, or check
/// those that are \p Known already.
static LogicalResult matchShape(FunctionImpl &K, size_t I,
                                ArrayRef<int64_t> Shape,
                                MutableArrayRef<int64_t> Known) {
  ArrayRef<int64_t> Want = K.ArgShapes[I];
  if (Shape.size() != Want.size())
    return reportError("buffer %zu has another shape than the argument", I);
  for (auto [Have, Size] : llvm::zip(Shape, Want)) {
    if (!isDynamicSize(Size)) {
      if (Have != Size)
        return reportError("buffer %zu has another shape than the argument", I);
      continue;
    }
    int64_t &N = Known[getDynamicNumber(Size)];
    int64_t Now = Have - getDynamicOffset(Size);
    if (Now <= 0)
      return reportError("a dimension of buffer %zu is too short", I);
    if (N && N != Now)
      return reportError("buffer %zu does not fit to the others: its dimension "
                         "of length %lld should have %s",
                         I, (long long)Have, getText(Size, Known).c_str());
    N = Now;
  }
  return success();
}

/// Check that the lengths \p Known fit to what \p K does.
static LogicalResult checkLengths(FunctionImpl &K, ArrayRef<int64_t> Known) {
  for (auto [Last, Size] : K.Limits) {
    if (getActualSize(Last, Known) >= getActualSize(Size, Known))
      return reportError("the kernel reaches position %s of a dimension of "
                         "length %s",
                         getText(Last, Known).c_str(),
                         getText(Size, Known).c_str());
  }
  return success();
}

/// Check that the buffers \p Args fit the arguments of \p K, and find the
/// dynamic lengths \p Known.
static LogicalResult checkArguments(FunctionImpl &K, ListRef<Buffer> Args,
                                    SmallVectorImpl<int64_t> &Known) {
  Known.assign(K.NumSizes, 0);
  if (Args.size() != K.ArgTys.size())
    return reportError("the kernel has %zu arguments, but got %zu buffers",
                       K.ArgTys.size(), Args.size());

  for (size_t I = 0; I < Args.size(); ++I) {
    const BufferImpl *B = Args[I].getImpl();
    if (!B)
      return reportError("buffer %zu is null", I);
    if (&B->Ctx != &K.Ctx)
      return reportError("buffer %zu belongs to another context", I);
    if (B->Ty != K.ArgTys[I])
      return reportError("buffer %zu has another type than the argument", I);
    if (failed(matchShape(K, I, B->Shape, Known)))
      return failure();
  }
  return checkLengths(K, Known);
}

/// Check that nothing that \p Program stores into is also another argument.
static LogicalResult checkShared(const CompiledKernel &Program,
                                 ListRef<Buffer> Args) {
  auto GetBegin = [&](size_t I) {
    return reinterpret_cast<uintptr_t>(Args[I].getImpl()->Memory);
  };
  for (const yo::MemorySlot &Slot : Program.Slots) {
    if (Slot.Origin != SlotOrigin::Argument || !Slot.Written)
      continue;
    size_t Out = size_t(Slot.Value);
    for (size_t I = 0; I < Args.size(); ++I) {
      if (I != Out && GetBegin(I) < GetBegin(Out) + Args[Out].getSize() &&
          GetBegin(Out) < GetBegin(I) + Args[I].getSize())
        return reportError("the kernel stores into buffer %zu, which shares "
                           "memory with buffer %zu",
                           Out, I);
    }
  }
  return success();
}

bool Kernel::compile() {
  if (!Impl || !Impl->IsKernel)
    return succeeded(reportError("only a kernel can be compiled"));
  if (compileKernel(*Impl))
    return true;
  // The name comes first, if the mistake does not tell it yet.
  std::string Text = getLastError();
  if (!Impl->Name.empty() && !StringRef(Text).starts_with(Impl->Name + ": "))
    (void)reportError("%s: %s", Impl->Name.c_str(), Text.c_str());
  return false;
}

unsigned Kernel::getNumSteps() const {
  return Impl && Impl->Program ? unsigned(Impl->Program->Names.size()) : 0;
}

size_t Kernel::getTempSize() const {
  if (!Impl || !Impl->Program)
    return 0;
  return size_t(Impl->OwnPlan ? Impl->OwnPlan->ArenaSize
                              : Impl->Program->ArenaSize);
}

/// Check the buffers \p Args for the compiled kernel \p K, and find the memory
/// of its slots.
static LogicalResult prepare(FunctionImpl &K, ListRef<Buffer> Args) {
  ContextImpl &Ctx = K.Ctx;
  CompiledKernel &Program = *K.Program;
  K.LastEpoch = 0;
  SmallVector<int64_t> Known;
  if (failed(checkArguments(K, Args, Known)) ||
      failed(checkShared(Program, Args)))
    return failure();
  if (Program.HasDynamic && (!K.OwnPlan || K.LastSizes != Known)) {
    K.OwnPlan = std::make_unique<LaunchPlan>(
        resolve(Program, Known, Ctx.Dev->Target.IsGPU));
    K.LastSizes = Known;
  }
  const LaunchPlan &Plan = Program.HasDynamic ? *K.OwnPlan : Program;
  if (failed(reserveArena(Ctx, Plan.ArenaSize)))
    return failure();

  K.LastSlots.clear();
  for (const yo::MemorySlot &Slot : Plan.Slots) {
    void *Memory = nullptr;
    switch (Slot.Origin) {
    case SlotOrigin::Argument:
      Memory = Args[Slot.Value].getImpl()->Memory;
      break;
    case SlotOrigin::Arena:
      Memory = static_cast<char *>(Ctx.Arena) + Slot.Value;
      break;
    case SlotOrigin::Constant:
      Memory = static_cast<char *>(Program.Data) + Slot.Value;
      break;
    }
    K.LastSlots.push_back(Memory);
  }

  K.LastArgs.clear();
  for (Buffer B : Args)
    K.LastArgs.push_back(B.getImpl());
  K.LastEpoch = Ctx.Epoch;
  return success();
}

/// Return whether \p K was launched with the buffers \p Args just before, and
/// all of its memory is still there.
static bool isRepeated(const FunctionImpl &K, ListRef<Buffer> Args) {
  if (K.LastEpoch != K.Ctx.Epoch || Args.size() != K.LastArgs.size())
    return false;
  for (size_t I = 0; I < Args.size(); ++I) {
    if (Args[I].getImpl() != K.LastArgs[I])
      return false;
  }
  return true;
}

bool Kernel::launch(ListRef<Buffer> Args) {
  // This also refuses a null handle.
  if ((!Impl || !Impl->Program) && !compile())
    return false;
  if (!isRepeated(*Impl, Args) && failed(prepare(*Impl, Args)))
    return false;

  CompiledKernel &Program = *Impl->Program;
  const LaunchPlan &Plan = Program.HasDynamic ? *Impl->OwnPlan : Program;
  Launcher L{*Impl->Ctx.Dev, Program, Plan, Impl->LastSlots, {}, {}};
  L.Flags.resize(Program.NumFlags);
  size_t At = 0;
  return succeeded(L.run(At));
}
