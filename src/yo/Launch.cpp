//===- Launch.cpp - Compilation and launches ------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Impl.h"
#include "yo/Pipeline.h"
#include "yo/Support/Error.h"

using namespace mlir;
using namespace yo;
using namespace yo::detail;

namespace {

/// The state of a launch.
struct Launcher {
  Device &Dev;
  CompiledKernel &Program;

  /// The memory of each slot.
  SmallVector<void *, 16> Slots;

  /// The iterations of the loops around the present command.
  SmallVector<int64_t, 4> Loops;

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
  for (uint32_t Depth : C.Loops)
    Scalars.push_back(Loops[Depth]);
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

/// Run the commands from number \p At to the end of the loop or of the program,
/// and set \p At to the command after them.
LogicalResult Launcher::run(size_t &At) {
  for (; At < Program.Commands.size(); ++At) {
    const Command &C = Program.Commands[At];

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

    case CommandKind::Loop: {
      size_t End = At + 1;
      Loops.push_back(0);
      for (uint64_t I = 0; I < C.Size; ++I) {
        Loops.back() = int64_t(I);
        End = At + 1;
        if (failed(run(End)))
          return failure();
      }
      Loops.pop_back();
      At = End;
      break;
    }

    case CommandKind::End:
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

  Ctx.Arena = Ctx.Dev->allocate(Size);
  Ctx.ArenaSize = Ctx.Arena ? Size : 0;
  if (!Ctx.Arena)
    return reportError("there is no memory for %zu bytes of temporary values",
                       Size);
  return success();
}

/// Check that the buffers \p Args fit the arguments of \p K.
static LogicalResult checkArguments(FunctionImpl &K, ListRef<Buffer> Args) {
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
    if (ArrayRef<int64_t>(B->Shape) !=
        cast<ShapedType>(K.Func.getArgumentTypes()[I]).getShape())
      return reportError("buffer %zu has another shape than the argument", I);
  }
  return success();
}

/// Check that no buffer that \p Program stores into is passed twice.
static LogicalResult checkShared(const CompiledKernel &Program,
                                 ListRef<Buffer> Args) {
  for (const MemorySlot &Slot : Program.Slots) {
    if (Slot.Origin != SlotOrigin::Argument || !Slot.Written)
      continue;
    for (size_t I = 0; I < Args.size(); ++I) {
      if (I != Slot.Value && Args[I] == Args[Slot.Value])
        return reportError("the kernel stores into buffer %zu, which is also "
                           "buffer %zu",
                           size_t(Slot.Value), I);
    }
  }
  return success();
}

bool Kernel::compile() {
  if (!Impl || !Impl->IsKernel)
    return succeeded(reportError("only a kernel can be compiled"));
  return compileKernel(*Impl) != nullptr;
}

bool Kernel::launch(ListRef<Buffer> Args) {
  if (!compile())
    return false;

  ContextImpl &Ctx = Impl->Ctx;
  CompiledKernel &Program = *Impl->Program;
  if (failed(checkArguments(*Impl, Args)) ||
      failed(checkShared(Program, Args)) ||
      failed(reserveArena(Ctx, Program.ArenaSize)))
    return false;

  Launcher L{*Ctx.Dev, Program, {}, {}};
  for (const MemorySlot &Slot : Program.Slots) {
    switch (Slot.Origin) {
    case SlotOrigin::Argument:
      L.Slots.push_back(Args[Slot.Value].getImpl()->Memory);
      break;
    case SlotOrigin::Arena:
      L.Slots.push_back(static_cast<char *>(Ctx.Arena) + Slot.Value);
      break;
    case SlotOrigin::Constant:
      L.Slots.push_back(static_cast<char *>(Program.Data) + Slot.Value);
      break;
    }
  }

  size_t At = 0;
  return succeeded(L.run(At));
}
