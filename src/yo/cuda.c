/* cuda.c - GPUs of NVIDIA.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   This only needs the driver, whose library is opened when it is needed, and
   nothing of the CUDA toolkit.  LLVM writes kernels as PTX, the assembly for
   all GPUs of NVIDIA.  The driver makes the code of one chip of it.  */

#include "gpu.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* clang-format off */
/* The functions of the driver that are in yo_gpuapi_t.  A new form of one gets
   a name with a new number, and the old ones stay.  */
#define cudafuncs(x)                                                          \
    x (init, "cuInit")                                                        \
    x (devicecount, "cuDeviceGetCount")                                       \
    x (attribute, "cuDeviceGetAttribute")                                     \
    x (totalmem, "cuDeviceTotalMem_v2")                                       \
    x (malloc, "cuMemAlloc_v2")                                               \
    x (free, "cuMemFree_v2")                                                  \
    x (hostmalloc, "cuMemHostAlloc")                                          \
    x (hostfree, "cuMemFreeHost")                                             \
    x (upload, "cuMemcpyHtoDAsync_v2")                                        \
    x (download, "cuMemcpyDtoHAsync_v2")                                      \
    x (copy, "cuMemcpyDtoDAsync_v2")                                          \
    x (fill, "cuMemsetD8Async")                                               \
    x (newstream, "cuStreamCreate")                                           \
    x (freestream, "cuStreamDestroy_v2")                                      \
    x (syncstream, "cuStreamSynchronize")                                     \
    x (askstream, "cuStreamQuery")                                            \
    x (newevent, "cuEventCreate")                                             \
    x (freeevent, "cuEventDestroy_v2")                                        \
    x (record, "cuEventRecord")                                               \
    x (syncevent, "cuEventSynchronize")                                       \
    x (loadmodule, "cuModuleLoadData")                                        \
    x (freemodule, "cuModuleUnload")                                          \
    x (getfunction, "cuModuleGetFunction")                                    \
    x (launch, "cuLaunchKernel")

/* Those that only this driver has.  */
#define ownfuncs(x)                                                           \
    x (getdevice, "cuDeviceGet", (int *dev, int i))                           \
    x (getname, "cuDeviceGetName", (char *name, int size, int dev))           \
    x (gettext, "cuGetErrorString", (int code, const char **text))            \
    x (retain, "cuDevicePrimaryCtxRetain", (void **context, int dev))         \
    x (release, "cuDevicePrimaryCtxRelease_v2", (int dev))                    \
    x (getcontext, "cuCtxGetCurrent", (void **context))                       \
    x (setcontext, "cuCtxSetCurrent", (void *context))                        \
    x (newlink, "cuLinkCreate_v2",                                            \
       (unsigned count, int *options, void **values, void **state))           \
    x (addtolink, "cuLinkAddData_v2",                                         \
       (void *state, int kind, void *data, size_t size, const char *name,     \
        unsigned count, int *options, void **values))                         \
    x (endlink, "cuLinkComplete", (void *state, void **code, size_t *size))   \
    x (freelink, "cuLinkDestroy", (void *state))

#define x(name, symbol, args) int (*name) args;

static struct
{
    ownfuncs (x)
} own;

#undef x
/* clang-format on */

static const char *errortext (int code);
static intptr_t enter (const yo_gpu_t *g);
static void leave (intptr_t old);
static void closecontext (yo_gpu_t *g);
static char *linkfiles (yo_gpu_t *g, int count, const yo_block_t *files,
                        size_t *size);

static yo_gpuapi_t cuda = {
    .name = "the driver of NVIDIA",
    .errortext = errortext,
    .end = NULL,
    .enter = enter,
    .leave = leave,
    .close = closecontext,
    .link = linkfiles,
};

/* Numbers from the header of the driver.  */
enum
{
    cudamostitems = 1, /* The most threads of a block.  */
    cudawarp = 10,     /* The threads that run in step.  */
    cudaunits = 16,    /* The multiprocessors.  */
    cudamajor = 75,    /* The version of the chip.  */
    cudaminor = 76,
    cudalog = 5, /* Options of a link: the text of errors, and its room.  */
    cudalogsize = 6,
    cudaptx = 1
};

/* The library.  */

/* Load the driver, and count the GPUs.  Set cuda.error if this fails.  */
static void
start (void)
{
    void *library = dlopen ("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);

    if (!library)
    {
        snprintf (cuda.error, sizeof cuda.error, "%s", dlerror ());

        return;
    }

#define x(name, symbol) yo_gpufind (library, symbol, &cuda.name, cuda.error);
    cudafuncs (x);
#undef x
#define x(name, symbol, args)                                                  \
    yo_gpufind (library, symbol, &own.name, cuda.error);
    ownfuncs (x);
#undef x

    if (*cuda.error)
        return;

    int code = cuda.init (0);

    if (!code)
        code = cuda.devicecount (&cuda.count);

    if (code)
        snprintf (cuda.error, sizeof cuda.error, "it does not start: %s",
                  errortext (code));
}

/* Return 0 if the driver is ready.  */
static int
opendriver (void)
{
    static pthread_once_t once = PTHREAD_ONCE_INIT;

    pthread_once (&once, start);

    return *cuda.error
               ? yo_fail ("cannot use the driver of NVIDIA: %s", cuda.error)
               : 0;
}

/* Return the text of the error CODE.  */
static const char *
errortext (int code)
{
    const char *text = NULL;

    own.gettext (code, &text);

    return text ? text : "unknown error";
}

/* Contexts.  */

/* Make the context of G the current one.  */
static intptr_t
enter (const yo_gpu_t *g)
{
    void *old = NULL;

    own.getcontext (&old);

    if (old == g->context)
        return -1;

    own.setcontext (g->context);

    return (intptr_t)old;
}

/* Make the context OLD the current one again.  */
static void
leave (intptr_t old)
{
    own.setcontext ((void *)old);
}

/* Give the context of G back.  */
static void
closecontext (yo_gpu_t *g)
{
    if (g->context)
        own.release (g->i);
}

/* Links.  */

/* Let the driver compile the PTX in FILES, and link it.  */
static char *
linkfiles (yo_gpu_t *g, int count, const yo_block_t *files, size_t *size)
{
    char log[2048] = "", name[32];
    int options[] = { cudalog, cudalogsize };
    void *values[] = { log, (void *)sizeof log };
    void *state = NULL, *code = NULL;
    char *out = NULL;

    int bad = own.newlink (2, options, values, &state);

    /* The driver needs the zero after each text.  */
    for (int i = 0; i < count && !bad; i++)
    {
        snprintf (name, sizeof name, "step%d.ptx", i);
        bad = own.addtolink (state, cudaptx, files[i].ptr, files[i].size + 1,
                             name, 0, NULL, NULL);
    }

    if (!bad)
        bad = own.endlink (state, &code, size);

    if (bad)
        yo_fail ("the driver of NVIDIA cannot compile a kernel: %s%s%s",
                 errortext (bad), *log ? ": " : "", log);
    else if (!(out = malloc (*size)))
        yo_fail ("there is no memory for a kernel");
    else
        memcpy (out, code, *size);

    /* The code belongs to this.  */
    if (state)
        own.freelink (state);

    return out;
}

/* Devices.  */

int
yo_countcuda (void)
{
    return opendriver () ? 0 : cuda.count;
}

/* Return the newest chip that LLVM knows and whose code a chip of the version
   HAVE runs, or 0.  Code for one chip also runs on all later ones.  */
static int
findchip (int have)
{
    static const int chips[]
        = { 60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 120 };

    int best = 0;

    for (size_t i = 0; i < sizeof chips / sizeof *chips; i++)
        if (chips[i] <= have)
            best = chips[i];

    return best;
}

/* Find out what the compiler has to know, and open the context.  */
static int
describe (yo_gpu_t *g)
{
    int major = 0, minor = 0, items = 0, units = 0;
    yo_target_t *t = &g->d.target;
    yo_info_t *info = &g->d.info;
    const char *what = "read the properties of the GPU";

    if (yo_gpucheck (&cuda, own.getdevice (&g->i, g->i), what)
        || yo_gpucheck (&cuda,
                        own.getname (info->name, sizeof info->name, g->i), what)
        || yo_gpucheck (&cuda, cuda.attribute (&major, cudamajor, g->i), what)
        || yo_gpucheck (&cuda, cuda.attribute (&minor, cudaminor, g->i), what)
        || yo_gpucheck (&cuda, cuda.attribute (&g->wave, cudawarp, g->i), what)
        || yo_gpucheck (&cuda, cuda.attribute (&items, cudamostitems, g->i),
                        what)
        || yo_gpucheck (&cuda, cuda.attribute (&units, cudaunits, g->i), what))
        return -1;

    int chip = findchip (major * 10 + minor);

    snprintf (info->chip, sizeof info->chip, "sm_%d%d", major, minor);

    if (!chip || g->wave != 32 || items < yo_groupsize)
        return yo_fail ("Yo needs a GPU with the chip sm_60 or a later one, "
                        "and this is %s",
                        info->chip);

    snprintf (g->cpu, sizeof g->cpu, "sm_%d", chip);

    /* The driver does not tell the sizes of the caches.  No chip has less than
       these.  */
    t->triple = "nvptx64-nvidia-cuda";
    t->vectorbits = 32;
    t->registers = 256;
    t->l1 = 16 << 10;
    t->l2 = 2 << 20;
    t->cores = units > 0 ? units : 1;

    info->cores = t->cores;
    info->vector = g->wave * 32;
    info->l2 = t->l2;

    /* The first context of a GPU is the one that other libraries use too.  */
    return yo_gpucheck (&cuda, own.retain (&g->context, g->i),
                        "open a context");
}

yo_dev_t *
yo_opencuda (int i)
{
    return opendriver () ? NULL : yo_gpuopen (&cuda, i, describe);
}
