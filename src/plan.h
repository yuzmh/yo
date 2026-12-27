/* Compiled kernels: machine code, and the commands that launch it.
   SPDX-License-Identifier: MIT  */

#ifndef YO_PLAN_H
#define YO_PLAN_H

#include <optional>

#include "dev.h"

namespace yo {

/* A launch has a table of pointers, the slots.  Commands name memory by the
   number of its slot, so that a loop can exchange two buffers without a
   copy.  */
enum class Origin : uint32_t {
    Argument, /* Argument number VALUE of the kernel.  */
    Arena,    /* VALUE bytes behind the start of the arena.  */
    Constant  /* VALUE bytes behind the start of the constants.  */
};

struct Slot {
    Origin origin;
    uint32_t written;
    uint64_t value;
};

enum class Verb : uint32_t {
    Step, /* Run a step.  */
    Copy, /* Copy SIZE bytes from slot A to slot B, unless they are equal.  */
    Loop, /* Repeat the commands up to End SIZE times.  */
    End,
    Swap  /* Exchange slots A and B.  */
};

struct Command {
    Verb verb;
    uint32_t a = 0, b = 0;
    uint64_t size = 0;

    /* For steps: the slots, and the depths of the loops whose iterations are
       the scalars.  */
    Extent extent = {0, 0};
    std::vector<uint32_t> slots;
    std::vector<uint32_t> loops;
};

/* A kernel that is ready for launches.  */
struct Program {
    std::vector<Slot> slots;
    std::vector<Command> commands;
    std::vector<std::string> names;
    std::vector<char> constants;
    std::vector<char> object;
    uint64_t arena = 0;

    /* What the device made of the object and of the constants.  */
    std::unique_ptr<Code> code;
    void *data = nullptr;

    /* The key in the caches.  */
    std::string key;
};

/* Convert the parts of P that do not depend on the process to bytes, and
   back.  The latter returns NULL if the bytes are damaged.  */
std::vector<char> pack(const Program &p);
std::unique_ptr<Program> unpack(llvm::ArrayRef<char> bytes);

} // namespace yo

#endif /* YO_PLAN_H */
