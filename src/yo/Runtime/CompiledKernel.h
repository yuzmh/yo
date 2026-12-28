//===- CompiledKernel.h - Machine code and commands -------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_RUNTIME_COMPILEDKERNEL_H
#define YO_RUNTIME_COMPILEDKERNEL_H

#include "yo/Runtime/Device.h"

namespace yo {

/// A launch has a table of pointers, the slots. Commands name memory by the
/// number of its slot, so that a loop can exchange two buffers without a copy.
enum class SlotOrigin : uint32_t {
  Argument, // Argument number VALUE of the kernel.
  Arena,    // VALUE bytes behind the start of the arena.
  Constant  // VALUE bytes behind the start of the constants.
};

struct MemorySlot {
  SlotOrigin Origin;
  uint32_t Written;
  uint64_t Value;
};

enum class CommandKind : uint32_t {
  Step, // Run a step.
  Copy, // Copy SIZE bytes, or only the pieces, from slot A to slot B, unless
        // they are equal.
  Loop, // Repeat the commands up to End SIZE times, or not at all if there is
        // a flag A and it is 0.
  End,  // Leave the loop if there is a flag A and it is 0.
  Swap, // Exchange slots A and B.
  Test, // Set flag B to the bit in slot A.
  If,   // Pass over the next SIZE commands if flag A is 0.
  Else  // Pass over the next SIZE commands.
};

/// COUNT rows of SIZE bytes, whose starts are STRIDE bytes apart. The first is
/// OFFSET bytes behind the start of the memory.
struct CopyPiece {
  uint64_t Offset, Size, Stride, Count;
};

/// The number of a flag that does not exist.
constexpr uint32_t NoFlag = UINT32_MAX;

/// A number that a step gets.
struct StepNumber {
  enum Kind : uint32_t {
    Iteration, // That of the loop with depth VALUE.
    Length,    // VALUE is a length.
    Units      // How many units run as one, or how many a GPU has.
  } Origin;
  int64_t Value;
};

struct Command {
  CommandKind Kind;
  uint32_t A = 0, B = 0;
  uint64_t Size = 0;

  /// For steps: the slots and the numbers that they get.
  StepExtent Extent = {0, 0};
  std::vector<uint32_t> Slots;
  std::vector<StepNumber> Numbers;

  /// For copies with dynamic lengths: these. SIZE is the bits of an element
  /// then.
  std::vector<int64_t> Lengths;

  /// For steps with dynamic lengths: what comes on top of the work, as terms of
  /// a factor, the number of its lengths, and these, and what to multiply the
  /// units with, as pairs of a length and what a unit has of it.
  std::vector<int64_t> WorkTerms, UnitTerms;

  /// For steps with dynamic lengths: the most units of a launch.
  int64_t MostUnits = 96;

  /// For copies: the parts that are needed, or none for all of the memory.
  std::vector<CopyPiece> Pieces;
};

/// Memory of the arena, and the commands between which it is in use.
struct LiveRange {
  uint64_t Size;
  size_t First, Last;
  uint64_t Offset = 0;

  /// The dynamic lengths, if there are any. SIZE is the bits of the rest then.
  std::vector<int64_t> Lengths = {};
};

/// Give each range an offset, and return the bytes of all of them.
uint64_t placeRanges(std::vector<LiveRange> &Ranges);

/// A dynamic length that the launch computes from another one, as
/// LENGTH / DIVISOR * FACTOR + LENGTH * KEEP.
struct DerivedSize {
  int64_t Length, Divisor, Factor, Keep;
};

/// What a launch does.
struct LaunchPlan {
  std::vector<MemorySlot> Slots;
  std::vector<Command> Commands;
  uint64_t ArenaSize = 0;
};

/// A kernel that is ready for launches. If it has ranges, the values of the
/// slots in the arena are the numbers of these, and each launch with other
/// lengths needs a plan of its own.
struct CompiledKernel : LaunchPlan {
  std::vector<LiveRange> Ranges;
  std::vector<DerivedSize> Derived;
  bool HasDynamic = false;
  std::vector<std::string> Names;
  std::vector<char> Constants;

  /// The object file of each name.
  std::vector<std::vector<char>> Objects;

  /// The conditions that the program tests, each with a flag of its own.
  uint32_t NumFlags = 0;

  /// What the device made of the objects and of the constants.
  std::unique_ptr<LoadedCode> Code;
  void *Data = nullptr;

  /// The key in the caches.
  std::string Key;
};

/// Return the plan of \p P if the dynamic lengths are \p Known.
LaunchPlan resolve(const CompiledKernel &P, llvm::SmallVector<int64_t> Known,
                   bool IsGPU);

/// Convert the parts of \p P that do not depend on the process to bytes, and
/// back. The latter returns null if the bytes are damaged.
std::vector<char> pack(const CompiledKernel &P);
std::unique_ptr<CompiledKernel> unpack(llvm::ArrayRef<char> Bytes);

} // namespace yo

#endif // YO_RUNTIME_COMPILEDKERNEL_H
