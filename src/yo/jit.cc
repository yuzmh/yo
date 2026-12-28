/* jit.cc - Loads code for the processor.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "core.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Host.h"

using namespace llvm;

/* The same as in cpu.c.  */
struct yo_code
{
    yo_step_t *steps;
    orc::JITDylib *library;
};

static yo_code_t *
fail (Error error)
{
    yo_fail ("LLVM cannot load a kernel: %s",
             toString (std::move (error)).c_str ());

    return nullptr;
}

static Error
load (void **jit, const yo_image_t *image, yo_code_t *code)
{
    auto *loader = static_cast<orc::LLJIT *> (*jit);

    if (!loader)
    {
        InitializeNativeTarget ();
        InitializeNativeTargetAsmPrinter ();
        auto made = orc::LLJITBuilder ().create ();

        if (!made)
            return made.takeError ();

        *jit = loader = made->release ();
    }

    static unsigned loaded;
    auto library = loader->createJITDylib (
        "kernel"
        + std::to_string (__atomic_fetch_add (&loaded, 1, __ATOMIC_RELAXED)));

    if (!library)
        return library.takeError ();

    code->library = &*library;

    /* Kernels may call the C library.  */
    auto process = orc::DynamicLibrarySearchGenerator::GetForCurrentProcess (
        loader->getDataLayout ().getGlobalPrefix ());

    if (!process)
        return process.takeError ();

    library->addGenerator (std::move (*process));

    /* The image lives longer than this.  */
    const char *bytes = yo_get (image, char, yo_partcode);
    const uint64_t *ends = yo_get (image, uint64_t, yo_partends);
    uint64_t begin = 0;

    for (uint32_t i = 0; i < yo_numof (image, yo_partends); begin = ends[i++])
        if (Error error = loader->addObjectFile (
                *library,
                MemoryBuffer::getMemBuffer (
                    StringRef (bytes + begin, ends[i] - begin), "", false)))
            return error;

    for (uint32_t i = 0; i < image->nsteps; i++)
    {
        auto found = loader->lookup (*library, "step" + std::to_string (i));

        if (!found)
            return found.takeError ();

        code->steps[i] = found->toPtr<yo_step_t> ();
    }

    return Error::success ();
}

yo_code_t *
yo_jitload (void **jit, const yo_image_t *image)
{
    auto *code = static_cast<yo_code_t *> (
        calloc (1, sizeof (yo_code_t) + image->nsteps * sizeof (yo_step_t)));

    if (!code)
        return nullptr;

    code->steps = reinterpret_cast<yo_step_t *> (code + 1);

    if (Error error = load (jit, image, code))
    {
        fail (std::move (error));
        yo_jitunload (*jit, code);

        return nullptr;
    }

    return code;
}

void
yo_jitunload (void *jit, yo_code_t *code)
{
    if (code->library)
        consumeError (static_cast<orc::LLJIT *> (jit)
                          ->getExecutionSession ()
                          .removeJITDylib (*code->library));

    free (code);
}

void
yo_jitfree (void *jit)
{
    delete static_cast<orc::LLJIT *> (jit);
}

/* What the compiler has to know about this processor.  */

char *
yo_hosttriple ()
{
    return strdup (sys::getProcessTriple ().c_str ());
}

char *
yo_hostcpu ()
{
    return strdup (sys::getHostCPUName ().str ().c_str ());
}

char *
yo_hostfeatures ()
{
    SmallVector<std::string> list;

    for (auto &entry : sys::getHostCPUFeatures ())
        list.push_back ((entry.second ? "+" : "-") + entry.first ().str ());

    sort (list);

    return strdup (join (list, ",").c_str ());
}
