/* jit.cc - Loads code for the processor.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include <dlfcn.h>
#include <pthread.h>

#include "core.h"
#include "llvm-c/Target.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Host.h"

using namespace llvm;

/* Start the parts of LLVM for GPUs and for this processor.  */
static void
start (void)
{
    LLVMInitializeAMDGPUTargetInfo ();
    LLVMInitializeAMDGPUTarget ();
    LLVMInitializeAMDGPUTargetMC ();
    LLVMInitializeAMDGPUAsmPrinter ();

    LLVMInitializeNVPTXTargetInfo ();
    LLVMInitializeNVPTXTarget ();
    LLVMInitializeNVPTXTargetMC ();
    LLVMInitializeNVPTXAsmPrinter ();

    InitializeNativeTarget ();
    InitializeNativeTargetAsmPrinter ();
    InitializeNativeTargetAsmParser ();
}

void
yo_startllvm (void)
{
    static pthread_once_t once = PTHREAD_ONCE_INIT;

    pthread_once (&once, start);
}

/* Set JIT to a new loader of code for this processor.  */
static Error
openjit (void **jit)
{
    yo_startllvm ();

    auto made = orc::LLJITBuilder ().create ();

    if (!made)
        return made.takeError ();

    *jit = made->release ();

    return Error::success ();
}

/* Load all files of IMAGE as the library NAME, and find their steps.  */
static Error
load (orc::LLJIT &jit, const char *name, const yo_image_t *image,
      yo_code_t *code)
{
    auto library = jit.createJITDylib (name);

    if (!library)
        return library.takeError ();

    code->library = &*library;

    /* Kernels may call libm and libgcc.  RTLD_DEFAULT also finds them if Yo was
       loaded for one module only, as Python does it.  */
    library->addGenerator (
        std::make_unique<orc::DynamicLibrarySearchGenerator> (
            sys::DynamicLibrary (RTLD_DEFAULT),
            jit.getDataLayout ().getGlobalPrefix ()));

    /* The image lives longer than this.  */
    StringRef bytes (static_cast<const char *> (yo_get (image, yo_partcode)),
                     yo_numof (image, yo_partcode));

    auto *ends = static_cast<const uint64_t *> (yo_get (image, yo_partends));
    uint64_t begin = 0;

    for (uint32_t i = 0; i < yo_numof (image, yo_partends); i++)
    {
        StringRef file = bytes.slice (begin, ends[i]);

        if (Error error = jit.addObjectFile (
                *library, MemoryBuffer::getMemBuffer (file, "", false)))
            return error;

        begin = ends[i];
    }

    for (uint32_t i = 0; i < image->nsteps; i++)
    {
        auto found = jit.lookup (*library, "step" + utostr (i));

        if (!found)
            return found.takeError ();

        code->steps[i].run = found->toPtr<yo_step_t> ();
    }

    return Error::success ();
}

yo_code_t *
yo_jitcode (yo_dev_t *d, const yo_image_t *image)
{
    static unsigned loaded;
    unsigned i = __atomic_fetch_add (&loaded, 1, __ATOMIC_RELAXED);
    size_t size = sizeof (yo_code_t) + image->nsteps * sizeof (yo_step_t);
    auto *code = static_cast<yo_code_t *> (calloc (1, size));
    Error error = Error::success ();

    if (!code)
        return yo_fail ("there is no memory for a kernel"), nullptr;

    if (!d->driver)
        error = openjit (&d->driver);

    if (!error)
        error = load (*static_cast<orc::LLJIT *> (d->driver),
                      ("kernel" + utostr (i)).c_str (), image, code);

    if (!error)
        return code;

    yo_fail ("LLVM cannot load a kernel: %s",
             toString (std::move (error)).c_str ());

    yo_jitcodefree (d, code);

    return nullptr;
}

void
yo_jitcodefree (yo_dev_t *d, yo_code_t *code)
{
    auto *library = static_cast<orc::JITDylib *> (code->library);

    if (library)
        consumeError (static_cast<orc::LLJIT *> (d->driver)
                          ->getExecutionSession ()
                          .removeJITDylib (*library));

    free (code);
}

void
yo_jitclose (yo_dev_t *d)
{
    delete static_cast<orc::LLJIT *> (d->driver);
    free (d);
}

/* Return the features of this processor as LLVM writes them.  The loops that
   LLVM 23 makes for SVE can give wrong results, and vectors here have a known
   length anyway, so ARM does without it.  */
static std::string
listfeatures ()
{
    SmallVector<std::string> list;

    for (auto &entry : sys::getHostCPUFeatures ())
    {
        StringRef name = entry.first ();
        bool isscalable = name.starts_with ("sve") || name.starts_with ("sme");

        if (!isscalable)
            list.push_back ((entry.second ? "+" : "-") + name.str ());
    }

#ifdef __aarch64__
    list.push_back ("-sve");
#endif

    sort (list);

    return join (list, ",");
}

void
yo_describecpu (yo_target_t *t)
{
    static const std::string triple = sys::getProcessTriple ();
    static const std::string cpu = sys::getHostCPUName ().str ();
    static const std::string features = listfeatures ();

    t->triple = triple.c_str ();
    t->cpu = cpu.c_str ();
    t->features = features.c_str ();
}
