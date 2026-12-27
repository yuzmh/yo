//===- CompiledKernel.h - Machine code and commands -------------*- C++ -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_RUNTIME_COMPILEDKERNEL_H
#define YOPI_RUNTIME_COMPILEDKERNEL_H

#include <optional>
#include "yopi/Runtime/Device.h"

namespace yopi {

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
    Copy, // Copy SIZE bytes from slot A to slot B, unless they are equal.
    Loop, // Repeat the commands up to End SIZE times.
    End,
    Swap  // Exchange slots A and B.
};

struct Command {
    CommandKind Kind;
    uint32_t A = 0, B = 0;
    uint64_t Size = 0;

    /// For steps: the slots, and the depths of the loops whose iterations are the
    /// scalars.
    StepExtent Extent = {0, 0};
    std::vector<uint32_t> Slots;
    std::vector<uint32_t> Loops;
};

/// A kernel that is ready for launches.
struct CompiledKernel {
    std::vector<MemorySlot> Slots;
    std::vector<Command> Commands;
    std::vector<std::string> Names;
    std::vector<char> Constants;
    std::vector<char> Object;
    uint64_t ArenaSize = 0;

    /// What the device made of the object and of the constants.
    std::unique_ptr<LoadedCode> Code;
    void *Data = nullptr;

    /// The key in the caches.
    std::string Key;
};

/// Convert the parts of \p P that do not depend on the process to bytes, and
/// back. The latter returns NULL if the bytes are damaged.
std::vector<char> pack(const CompiledKernel &P);
std::unique_ptr<CompiledKernel> unpack(llvm::ArrayRef<char> Bytes);

} // namespace yopi

#endif // YOPI_RUNTIME_COMPILEDKERNEL_H
