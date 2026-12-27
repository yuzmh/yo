/* Contexts.
   SPDX-License-Identifier: MIT  */

#include <cstdlib>
#include <cstring>

#include "core.h"
#include "err.h"
#include "gen.h"

using namespace mlir;

yo_ctx::yo_ctx() : mlir(yo::dialects(), MLIRContext::Threading::DISABLED)
{
    mlir.loadDialect<yo::YoDialect>();
    module = ModuleOp::create(UnknownLoc::get(&mlir));
}

yo_ctx::~yo_ctx()
{
    if (!device)
        return;

    device->wait();

    for (auto &b : bufs)
        device->release(b->memory, b->size);

    for (auto &p : programs) {
        if (p->data)
            device->release(p->data, p->constants.size());
    }

    if (arena)
        device->release(arena, arenasize);
}

/* Open the device with the name NAME.  */
static std::unique_ptr<yo::Device> opendevice(const char *name)
{
    if (!strcmp(name, "cpu"))
        return yo::opencpu();
    if (!strcmp(name, "rocm"))
        return yo::openrocm(0);

    if (!strncmp(name, "rocm:", 5)) {
        char *end;
        long index = strtol(name + 5, &end, 10);

        if (end != name + 5 && !*end && index >= 0 && index < 1024)
            return yo::openrocm(int(index));
    }

    yo_fail("there is no device \"%s\"; use \"cpu\" or \"rocm:0\"", name);

    return nullptr;
}

yo_ctx *yo_open(const char *name)
{
    if (!name) {
        yo_fail("yo_open needs the name of a device");
        return nullptr;
    }

    auto device = opendevice(name);
    if (!device)
        return nullptr;

    auto *c = new yo_ctx;
    c->device = std::move(device);

    return c;
}

void yo_close(yo_ctx *c)
{
    delete c;
}
