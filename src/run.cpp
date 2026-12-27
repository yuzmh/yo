/* Launches.
   SPDX-License-Identifier: MIT  */

#include "core.h"
#include "err.h"
#include "gen.h"

using namespace yo;

namespace {

/* The state of a launch.  */
struct Launch {
    yo_ctx *ctx;
    Program &program;

    /* The memory of each slot.  */
    llvm::SmallVector<void *, 16> slots;

    /* The iterations of the loops around the present command.  */
    llvm::SmallVector<int64_t, 4> loops;

    int run(size_t &at);
    int step(const Command &c);
};

int Launch::step(const Command &c)
{
    llvm::SmallVector<void *, 16> pointers;
    llvm::SmallVector<int64_t, 4> scalars;

    for (uint32_t slot : c.slots)
        pointers.push_back(slots[slot]);
    for (uint32_t depth : c.loops)
        scalars.push_back(loops[depth]);

    return ctx->device->run(*program.code, c.a, pointers, scalars, c.extent);
}

/* Run the commands from number AT to the end of the loop or of the program, and
   set AT to the command after them.  */
int Launch::run(size_t &at)
{
    for (; at < program.commands.size(); at++) {
        const Command &c = program.commands[at];
        int bad = 0;

        switch (c.verb) {
        case Verb::Step:
            bad = step(c);
            break;

        case Verb::Copy:
            if (slots[c.a] != slots[c.b])
                bad = ctx->device->copy(slots[c.b], slots[c.a], c.size);
            break;

        case Verb::Swap:
            std::swap(slots[c.a], slots[c.b]);
            break;

        case Verb::Loop: {
            size_t end = at + 1;
            loops.push_back(0);
            for (uint64_t i = 0; i < c.size && !bad; i++) {
                loops.back() = int64_t(i);
                end = at + 1;
                bad = run(end);
            }
            loops.pop_back();
            at = end;
            break;
        }

        case Verb::End:
            return 0;
        }

        if (bad)
            return -1;
    }

    return 0;
}

/* Make sure that the arena of C has SIZE bytes.  */
int reserve(yo_ctx *c, size_t size)
{
    if (size <= c->arenasize)
        return 0;

    if (c->device->wait())
        return -1;
    if (c->arena)
        c->device->release(c->arena, c->arenasize);

    c->arena = c->device->allocate(size);
    c->arenasize = c->arena ? size : 0;

    return c->arena ? 0 : yo_fail("there is no memory for %zu bytes of "
                                  "temporary values", size);
}

/* Check that the buffers ARGS fit the arguments of K.  */
int checkargs(yo_kern *k, int n, yo_buf *const *args)
{
    if (n != int(k->args.size()))
        return yo_fail("the kernel has %zu arguments, but got %d buffers",
                       k->args.size(), n);

    for (int i = 0; i < n; i++) {
        const yo_buf *b = args[i];
        auto type = llvm::cast<mlir::ShapedType>(
            k->func.getArgumentTypes()[size_t(i)]);

        if (!b)
            return yo_fail("buffer %d is NULL", i);
        if (b->ctx != k->ctx)
            return yo_fail("buffer %d belongs to another context", i);
        if (b->type != k->args[size_t(i)])
            return yo_fail("buffer %d has another type than the argument", i);
        if (llvm::ArrayRef<int64_t>(b->shape) != type.getShape())
            return yo_fail("buffer %d has another shape than the argument", i);
    }

    return 0;
}

/* Check that no buffer that P stores into is passed twice.  */
int checkshared(const Program &p, int n, yo_buf *const *args)
{
    for (const Slot &slot : p.slots) {
        if (slot.origin != Origin::Argument || !slot.written)
            continue;
        for (int i = 0; i < n; i++) {
            if (uint64_t(i) != slot.value && args[i] == args[slot.value])
                return yo_fail("the kernel stores into buffer %d, which is "
                               "also buffer %d", int(slot.value), i);
        }
    }

    return 0;
}

} // namespace

int yo_compile(yo_kern *k)
{
    if (!k)
        return yo_fail("yo_compile needs a kernel");
    if (!k->iskern)
        return yo_fail("a definition cannot run; only kernels can");

    return build(k) ? 0 : -1;
}

int yo_launchn(yo_kern *k, int n, yo_buf *const *args)
{
    if (yo_compile(k))
        return -1;

    yo_ctx *c = k->ctx;
    Program &p = *k->program;
    if (checkargs(k, n, args) || checkshared(p, n, args) ||
        reserve(c, p.arena))
        return -1;

    Launch launch{c, p, {}, {}};
    for (const Slot &slot : p.slots) {
        void *memory = nullptr;
        if (slot.origin == Origin::Argument)
            memory = args[slot.value]->memory;
        if (slot.origin == Origin::Arena)
            memory = static_cast<char *>(c->arena) + slot.value;
        if (slot.origin == Origin::Constant)
            memory = static_cast<char *>(p.data) + slot.value;
        launch.slots.push_back(memory);
    }

    size_t at = 0;

    return launch.run(at);
}

int yo_wait(yo_ctx *c)
{
    if (!c)
        return yo_fail("yo_wait needs a context");

    return c->device->wait();
}
