/* rocm.c - GPUs of AMD.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The libraries of ROCm are opened when they are needed, so that Yo works
   without them.  HIP runs kernels, and amd_comgr links them.  */

#include "gpu.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* clang-format off */
/* The functions of HIP that are in yo_gpuapi_t.  They are the same from HIP 6
   on.  */
#define hipfuncs(x)                                                           \
    x (init, "hipInit")                                                       \
    x (devicecount, "hipGetDeviceCount")                                      \
    x (attribute, "hipDeviceGetAttribute")                                    \
    x (totalmem, "hipDeviceTotalMem")                                         \
    x (malloc, "hipMalloc")                                                   \
    x (free, "hipFree")                                                       \
    x (hostmalloc, "hipHostMalloc")                                           \
    x (hostfree, "hipHostFree")                                               \
    x (upload, "hipMemcpyHtoDAsync")                                          \
    x (download, "hipMemcpyDtoHAsync")                                        \
    x (copy, "hipMemcpyDtoDAsync")                                            \
    x (fill, "hipMemsetAsync")                                                \
    x (newstream, "hipStreamCreateWithFlags")                                 \
    x (freestream, "hipStreamDestroy")                                        \
    x (syncstream, "hipStreamSynchronize")                                    \
    x (askstream, "hipStreamQuery")                                           \
    x (newevent, "hipEventCreateWithFlags")                                   \
    x (freeevent, "hipEventDestroy")                                          \
    x (record, "hipEventRecord")                                              \
    x (syncevent, "hipEventSynchronize")                                      \
    x (loadmodule, "hipModuleLoadData")                                       \
    x (freemodule, "hipModuleUnload")                                         \
    x (getfunction, "hipModuleGetFunction")                                   \
    x (launch, "hipModuleLaunchKernel")                                       \
    x (errortext, "hipGetErrorString")

/* Those of amd_comgr, whose objects are numbers.  */
#define comgrfuncs(x)                                                         \
    x (newdata, "amd_comgr_create_data", (int kind, uint64_t *data))          \
    x (freedata, "amd_comgr_release_data", (uint64_t data))                   \
    x (setdata, "amd_comgr_set_data",                                         \
       (uint64_t data, size_t size, const char *bytes))                       \
    x (setname, "amd_comgr_set_data_name", (uint64_t data, const char *name)) \
    x (getdata, "amd_comgr_get_data",                                         \
       (uint64_t data, size_t *size, char *bytes))                            \
    x (newset, "amd_comgr_create_data_set", (uint64_t *set))                  \
    x (freeset, "amd_comgr_destroy_data_set", (uint64_t set))                 \
    x (addtoset, "amd_comgr_data_set_add", (uint64_t set, uint64_t data))     \
    x (getfromset, "amd_comgr_action_data_get_data",                          \
       (uint64_t set, int kind, size_t i, uint64_t *data))                    \
    x (newaction, "amd_comgr_create_action_info", (uint64_t *action))         \
    x (freeaction, "amd_comgr_destroy_action_info", (uint64_t action))        \
    x (setchip, "amd_comgr_action_info_set_isa_name",                         \
       (uint64_t action, const char *name))                                   \
    x (setlogging, "amd_comgr_action_info_set_logging",                       \
       (uint64_t action, bool on))                                            \
    x (act, "amd_comgr_do_action",                                            \
       (int kind, uint64_t action, uint64_t input, uint64_t output))          \
    x (statustext, "amd_comgr_status_string", (int code, const char **text))

#define x(name, symbol, args) int (*name) args;

static struct
{
    comgrfuncs (x)
    void (*version) (size_t *major, size_t *minor);
    char error[512];
} comgr;

#undef x
/* clang-format on */

/* Functions that only HIP has.  */
static int (*getdevice) (int *i);
static int (*setdevice) (int i);
static int (*properties) (void *all, int i);

/* Numbers from the headers of HIP and amd_comgr.  */
enum
{
    hipl2 = 19,        /* The bytes of the second cache.  */
    hipmostitems = 56, /* See yo_gpuapi_t.  */
    hipcores = 63,
    hipbus = 67, /* The place of the GPU in the computer.  */
    hipslot = 68,
    hipdomain = 69,
    hipwave = 87,
    comgrlog = 5,
    comgrrelocatable = 7,
    comgrexecutable = 8,
    comgrlink = 7
};

/* Libraries.  */

/* Open a library in the folder that the user wants, where the system looks, or
   where ROCm is by default.  */
static void *
openlibrary (const char *name)
{
    const char *root = getenv ("ROCM_PATH");
    char path[4096];
    void *library = NULL;

    if (root)
    {
        snprintf (path, sizeof path, "%s/lib/%s", root, name);
        library = dlopen (path, RTLD_NOW | RTLD_LOCAL);
    }

    if (!library)
    {
        snprintf (path, sizeof path, "/opt/rocm/lib/%s", name);
        library = dlopen (path, RTLD_NOW | RTLD_LOCAL);
    }

    /* The last one sets the text of dlerror.  */
    return library ? library : dlopen (name, RTLD_NOW | RTLD_LOCAL);
}

static yo_gpuapi_t hip;

/* Load HIP, and count the GPUs.  Set hip.error if this fails.  */
static void
starthip (void)
{
    void *library = openlibrary ("libamdhip64.so.7");

    if (!library)
        library = openlibrary ("libamdhip64.so.6");

    if (!library)
    {
        snprintf (hip.error, sizeof hip.error, "%s", dlerror ());

        return;
    }

#define x(name, symbol) yo_gpufind (library, symbol, &hip.name, hip.error);
    hipfuncs (x);
#undef x
    yo_gpufind (library, "hipGetDevice", &getdevice, hip.error);
    yo_gpufind (library, "hipSetDevice", &setdevice, hip.error);
    yo_gpufind (library, "hipGetDevicePropertiesR0600", &properties, hip.error);

    yo_gpustart (&hip);
}

/* Load amd_comgr.  Set comgr.error if this fails.  */
static void
startcomgr (void)
{
    void *library = openlibrary ("libamd_comgr.so.3");
    size_t major = 0, minor = 0;

    if (!library)
    {
        snprintf (comgr.error, sizeof comgr.error, "%s", dlerror ());

        return;
    }

#define x(name, symbol, args)                                                  \
    yo_gpufind (library, symbol, &comgr.name, comgr.error);
    comgrfuncs (x);
#undef x
    yo_gpufind (library, "amd_comgr_get_version", &comgr.version, comgr.error);

    if (*comgr.error)
        return;

    comgr.version (&major, &minor);

    if (major != 3)
        snprintf (comgr.error, sizeof comgr.error,
                  "it has version %zu.%zu, but Yo needs version 3", major,
                  minor);
}

/* Return 0 if HIP is ready.  */
static int
openhip (void)
{
    static pthread_once_t once = PTHREAD_ONCE_INIT;

    pthread_once (&once, starthip);

    return *hip.error
               ? yo_fail ("cannot use HIP, the runtime of ROCm: %s", hip.error)
               : 0;
}

/* Make the GPU the current one.  A single GPU always is.  */
static intptr_t
enter (const yo_gpu_t *g)
{
    int old = -1;

    if (hip.count == 1)
        return -1;

    if (getdevice (&old) || old == g->i)
        old = -1;

    setdevice (g->i);

    return old;
}

/* Make the GPU number OLD the current one again.  */
static void
leave (intptr_t old)
{
    setdevice (old);
}

/* The function that waits does not tell when a kernel has failed, but all
   others do.  */
static int
failure (void)
{
    int now;

    return getdevice (&now);
}

/* Links.  */

/* Fail with the text of amd_comgr unless CODE is 0.  */
static int
checklink (int code)
{
    const char *text = "unknown error";

    if (!code)
        return 0;

    comgr.statustext (code, &text);

    return yo_fail ("amd_comgr cannot link a kernel: %s", text);
}

/* Return the first data of KIND in SET, or NULL.  */
static char *
firstdata (uint64_t set, int kind, size_t *size)
{
    uint64_t data = 0;
    char *bytes = NULL;

    *size = 0;

    if (checklink (comgr.getfromset (set, kind, 0, &data)))
        return NULL;

    if (!checklink (comgr.getdata (data, size, NULL)))
        bytes = malloc (*size + 1);

    if (bytes && checklink (comgr.getdata (data, size, bytes)))
    {
        free (bytes);
        bytes = NULL;
    }

    comgr.freedata (data);

    return bytes;
}

/* Add FILE to SET.  */
static int
addfile (uint64_t set, int i, const yo_block_t *file)
{
    uint64_t data = 0;
    char name[32];

    snprintf (name, sizeof name, "step%d.o", i);

    if (checklink (comgr.newdata (comgrrelocatable, &data)))
        return -1;

    int bad = checklink (comgr.setdata (data, file->size, file->ptr))
              || checklink (comgr.setname (data, name))
              || checklink (comgr.addtoset (set, data));

    /* The set keeps it.  */
    comgr.freedata (data);

    return bad;
}

/* Link what is in INPUT.  */
static char *
linkset (uint64_t action, uint64_t input, uint64_t output, size_t *size)
{
    int code = comgr.act (comgrlink, action, input, output);

    if (!code)
        return firstdata (output, comgrexecutable, size);

    char *log = firstdata (output, comgrlog, size);

    if (log && *size)
        yo_fail ("amd_comgr cannot link a kernel: %.*s", (int)*size, log);
    else
        checklink (code);

    free (log);

    return NULL;
}

/* Link the object files FILES with amd_comgr.  */
static char *
linkfiles (yo_gpu_t *g, int count, const yo_block_t *files, size_t *size)
{
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    uint64_t input = 0, output = 0, action = 0;
    char name[128], *out = NULL;

    pthread_once (&once, startcomgr);

    if (*comgr.error)
        return yo_none ("cannot use amd_comgr, the linker of ROCm: %s",
                        comgr.error);

    snprintf (name, sizeof name, "amdgcn-amd-amdhsa--%s", g->d.info.chip);

    int bad = checklink (comgr.newset (&input))
              || checklink (comgr.newset (&output))
              || checklink (comgr.newaction (&action))
              || checklink (comgr.setchip (action, name))
              || checklink (comgr.setlogging (action, true));

    for (int i = 0; i < count && !bad; i++)
        bad = addfile (input, i, &files[i]);

    if (!bad)
        out = linkset (action, input, output, size);

    if (input)
        comgr.freeset (input);

    if (output)
        comgr.freeset (output);

    if (action)
        comgr.freeaction (action);

    return out;
}

/* Devices.  */

/* Return the number after NAME in the file PATH of the driver, or -1.  */
static long
readnumber (const char *path, const char *name)
{
    char word[64];
    long n, found = -1;
    FILE *f = fopen (path, "re");

    if (!f)
        return -1;

    while (found < 0 && fscanf (f, "%63s %ld", word, &n) == 2)
    {
        if (!strcmp (word, name))
            found = n;
    }

    fclose (f);

    return found;
}

/* Return the bytes of the third cache of the GPU, or 0.  Only the driver tells
   them, which knows the GPU by its place.  */
static size_t
lastcache (yo_gpu_t *g)
{
    static const char nodes[] = "/sys/class/kfd/kfd/topology/nodes";
    char path[128];
    int bus, slot, domain;
    long at;

    if (hip.attribute (&bus, hipbus, g->i)
        || hip.attribute (&slot, hipslot, g->i)
        || hip.attribute (&domain, hipdomain, g->i))
        return 0;

    for (int node = 0;; node++)
    {
        snprintf (path, sizeof path, "%s/%d/properties", nodes, node);
        at = readnumber (path, "location_id");

        if (at < 0)
            return 0;

        /* The last three bits are the function.  */
        if (at >> 3 != (bus << 5 | slot)
            || readnumber (path, "domain") != domain)
            continue;

        for (int i = 0;; i++)
        {
            snprintf (path, sizeof path, "%s/%d/caches/%d/properties", nodes,
                      node, i);

            long level = readnumber (path, "level");

            if (level < 0)
                return 0;

            if (level == 3)
                return readnumber (path, "size") << 10;
        }
    }
}

/* Read the names of the GPU.  That of the chip may end with settings, such as
   "gfx90a:sramecc+:xnack-".  One like ":xnack-" is the feature "-xnack".  */
static int
describe (yo_gpu_t *g)
{
    /* The structure hipDeviceProp_tR0600 has 1472 bytes.  The product is at its
       start, and the chip at byte 1160.  A new layout would get a new name.  */
    _Alignas (16) char all[8192] = { 0 };
    const char *chip = all + 1160, *what = "read the properties of the GPU";
    int l2 = 0, wave = 0;

    if (yo_gpucheck (g, properties (all, g->i), what)
        || yo_gpucheck (g, hip.attribute (&l2, hipl2, g->i), what)
        || yo_gpucheck (g, hip.attribute (&wave, hipwave, g->i), what))
        return -1;

    snprintf (g->d.info.name, sizeof g->d.info.name, "%.255s", all);
    snprintf (g->d.info.chip, sizeof g->d.info.chip, "%.63s", chip);

    if (strncmp (chip, "gfx", 3) || (wave != 32 && wave != 64))
        return yo_fail ("Yo does not know the GPU \"%s\" with waves of %d "
                        "work items",
                        g->d.info.chip, wave);

    if (l2 > 0)
        g->d.target.l2 = l2;

    g->d.target.l3 = lastcache (g);

    size_t end = strcspn (chip, ":");
    int n
        = snprintf (g->features, sizeof g->features, "+wavefrontsize%d", wave);

    snprintf (g->cpu, sizeof g->cpu, "%.*s", (int)end, chip);

    for (chip += end; *chip; chip += end)
    {
        end = strcspn (++chip, ":");

        if (end)
            n += snprintf (g->features + n, sizeof g->features - n, ",%c%.*s",
                           chip[end - 1], (int)end - 1, chip);
    }

    return 0;
}

static yo_gpuapi_t hip = {
    .name = "HIP",
    .hint = "; is there a GPU, and may this user open /dev/kfd?",
    .triple = "amdgcn-amd-amdhsa",
    .end = (void *)3, /* The driver of NVIDIA has another number here.  */
    .mostitems = hipmostitems,
    .wave = hipwave,
    .cores = hipcores,
    .describe = describe,
    .enter = enter,
    .leave = leave,
    .failure = failure,
    .link = linkfiles,
};

int
yo_countrocm (void)
{
    return openhip () ? 0 : hip.count;
}

yo_dev_t *
yo_openrocm (int i)
{
    return openhip () ? NULL : yo_gpuopen (&hip, i);
}
