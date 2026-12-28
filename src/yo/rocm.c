/* rocm.c - GPUs of AMD.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The libraries of ROCm are opened when they are needed, so that Yo works
   without them.  HIP runs kernels, and amd_comgr links them.  */

#include "core.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The functions of HIP that return 0, or the code of an error.  They are the
   same from HIP 6 on.  */
#define hipfuncs(x)                                                            \
    x (init, "hipInit", (unsigned flags)) x (                                  \
        devicecount, "hipGetDeviceCount",                                      \
        (int *count)) x (getdevice, "hipGetDevice",                            \
                         (int *i)) x (setdevice, "hipSetDevice", (int i))      \
        x (attribute, "hipDeviceGetAttribute",                                 \
           (int *value, int which,                                             \
            int i)) x (properties, "hipGetDevicePropertiesR0600",              \
                       (void *all, int i)) x (totalmem, "hipDeviceTotalMem",   \
                                              (size_t *bytes, int i))          \
            x (malloc, "hipMalloc", (void **ptr, size_t size)) x (             \
                free, "hipFree",                                               \
                (void *ptr)) x (hostmalloc, "hipHostMalloc",                   \
                                (void **ptr, size_t size, unsigned flags))     \
                x (hostfree, "hipHostFree", (void *ptr)) x (                   \
                    upload, "hipMemcpyHtoDAsync",                              \
                    (void *to, const void *from, size_t size, void *stream))   \
                    x (download, "hipMemcpyDtoHAsync",                         \
                       (void *to, void *from, size_t size, void *stream))      \
                        x (copy, "hipMemcpyDtoDAsync",                         \
                           (void *to, void *from, size_t size,                 \
                            void *stream)) x (fill, "hipMemsetAsync",          \
                                              (void *to, int byte,             \
                                               size_t size, void *stream))     \
                            x (                                                \
                                newstream,                                     \
                                "hipStreamCreateWithFlags",                    \
                                (void **stream,                                \
                                 unsigned flags)) x (freestream,               \
                                                     "hipStreamDestroy",       \
                                                     (void *stream))           \
                                x (syncstream, "hipStreamSynchronize",         \
                                   (void *stream)) x (askstream,               \
                                                      "hipStreamQuery",        \
                                                      (void *stream))          \
                                    x (newevent, "hipEventCreateWithFlags",    \
                                       (void **event,                          \
                                        unsigned flags)) x (freeevent,         \
                                                            "hipEventDestroy", \
                                                            (void *event))     \
                                        x (record, "hipEventRecord",           \
                                           (void *event,                       \
                                            void                               \
                                                *stream)) x (syncevent,        \
                                                             "hipEventSynchro" \
                                                             "nize",           \
                                                             (void *event))    \
                                            x (loadmodule,                     \
                                               "hipModuleLoadData",            \
                                               (void **module,                 \
                                                const void                     \
                                                    *bytes))                   \
                                                x (freemodule,                 \
                                                   "hipModuleUnload",          \
                                                   (void *module))             \
                                                    x (getfunction,            \
                                                       "hipModuleGetFunction", \
                                                       (void **function,       \
                                                        void *module,          \
                                                        const char *name))     \
                                                        x (launch,             \
                                                           "hipModuleLaunchKe" \
                                                           "rnel",             \
                                                           (void *function,    \
                                                            unsigned groupsx,  \
                                                            unsigned groupsy,  \
                                                            unsigned groupsz,  \
                                                            unsigned itemsx,   \
                                                            unsigned itemsy,   \
                                                            unsigned itemsz,   \
                                                            unsigned shared,   \
                                                            void *stream,      \
                                                            void **args,       \
                                                            void **extra))

/* Those of amd_comgr, whose objects are numbers.  */
#define comgrfuncs(x)                                                          \
    x (newdata, "amd_comgr_create_data", (int kind, uint64_t *data)) x (       \
        freedata, "amd_comgr_release_data",                                    \
        (uint64_t data)) x (setdata, "amd_comgr_set_data",                     \
                            (uint64_t data, size_t size, const char *bytes))   \
        x (setname, "amd_comgr_set_data_name",                                 \
           (uint64_t data,                                                     \
            const char *name)) x (getdata, "amd_comgr_get_data",               \
                                  (uint64_t data, size_t *size, char *bytes))  \
            x (newset, "amd_comgr_create_data_set", (uint64_t *set)) x (       \
                freeset, "amd_comgr_destroy_data_set",                         \
                (uint64_t set)) x (addtoset, "amd_comgr_data_set_add",         \
                                   (uint64_t set, uint64_t data))              \
                x (getfromset, "amd_comgr_action_data_get_data",               \
                   (uint64_t set, int kind, size_t i, uint64_t *data))         \
                    x (newaction, "amd_comgr_create_action_info",              \
                       (uint64_t *action)) x (freeaction,                      \
                                              "amd_comgr_destroy_action_info", \
                                              (uint64_t action))               \
                        x (setchip, "amd_comgr_action_info_set_isa_name",      \
                           (uint64_t action, const char *name))                \
                            x (setlogging,                                     \
                               "amd_comgr_action_info_set_logging",            \
                               (uint64_t action, bool on))                     \
                                x (act, "amd_comgr_do_action",                 \
                                   (int kind, uint64_t action, uint64_t input, \
                                    uint64_t output))                          \
                                    x (statustext, "amd_comgr_status_string",  \
                                       (int code, const char **text))

#define x(name, symbol, args) int (*name) args;

static struct
{
    hipfuncs (x) const char *(*errortext) (int code);
    int count; /* The number of GPUs.  */
    char error[512];
} hip;

static struct
{
    comgrfuncs (x) void (*version) (size_t *major, size_t *minor);
    char error[512];
} comgr;

#undef x

/* Numbers from the headers of HIP and amd_comgr.  */
enum
{
    hipnodevice = 100,
    hipl2 = 19,        /* The bytes of the second cache.  */
    hipmostitems = 56, /* The most work items of a group.  */
    hipunits = 63,     /* The compute units.  */
    hipwave = 87,      /* The work items that run in step.  */
    hipplainevent = 2,
    comgrlog = 5,
    comgrrelocatable = 7,
    comgrexecutable = 8,
    comgrlink = 7
};

/* Libraries.  */

/* Open the first of two names that exists: in the folder that the user wants,
   where the system looks, or where ROCm is by default.  */
static void *
openlibrary (const char *a, const char *b, char error[512])
{
    const char *root = getenv ("ROCM_PATH");
    char path[4096];
    void *library = NULL;

    for (int place = 0; place < 3 && !library; place++)
        for (int i = 0; i < 2 && !library; i++)
        {
            const char *name = i ? b : a;

            if (!name || (!place && !root))
                continue;

            snprintf (path, sizeof path, "%s%s%s",
                      place == 0   ? root
                      : place == 1 ? ""
                                   : "/opt/rocm",
                      place == 1 ? "" : "/lib/", name);

            library = dlopen (path, RTLD_NOW | RTLD_LOCAL);

            if (!library && place == 1 && !i)
                snprintf (error, 512, "%s", dlerror ());
        }

    if (library)
        *error = 0;

    return library;
}

/* Return the function NAME, or set the error.  */
static void *
find (void *library, const char *name, char error[512])
{
    void *found = library ? dlsym (library, name) : NULL;

    if (library && !found && !*error)
        snprintf (error, 512, "this version of ROCm has no %s", name);

    return found;
}

#define x(name, symbol, args)                                                  \
    *(void **)&api.name = find (library, symbol, api.error);

static void
starthip (void)
{
#define api hip
    void *library
        = openlibrary ("libamdhip64.so.7", "libamdhip64.so.6", hip.error);

    hipfuncs (x) * (void **)&hip.errortext
        = find (library, "hipGetErrorString", hip.error);
#undef api
    if (*hip.error)
        return;

    int code = hip.init (0);

    code = code ? code : hip.devicecount (&hip.count);

    if (code)
        snprintf (hip.error, sizeof hip.error, "HIP does not start: %s%s",
                  hip.errortext (code),
                  code == hipnodevice
                      ? "; is there a GPU, and may this user open /dev/kfd?"
                      : "");
}

static void
startcomgr (void)
{
#define api comgr
    void *library = openlibrary ("libamd_comgr.so.3", NULL, comgr.error);

    comgrfuncs (x) * (void **)&comgr.version
        = find (library, "amd_comgr_get_version", comgr.error);
#undef api
    size_t major = 0, minor = 0;

    if (*comgr.error)
        return;

    comgr.version (&major, &minor);

    if (major != 3)
        snprintf (comgr.error, sizeof comgr.error,
                  "it has version %zu.%zu, but Yo needs version 3", major,
                  minor);
}

#undef x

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

/* Fail unless CODE is 0.  */
static int
check (int code, const char *what)
{
    if (!code)
        return 0;

    const char *text = hip.errortext (code);

    return yo_fail ("HIP cannot %s: %s", what, text ? text : "unknown error");
}

/* Links.  */

static int
checklink (int code)
{
    const char *text = NULL;

    if (code)
        comgr.statustext (code, &text);

    return code ? yo_fail ("amd_comgr cannot link a kernel: %s",
                           text ? text : "unknown error")
                : 0;
}

/* Return the first data of KIND in SET, or NULL.  */
static char *
firstdata (uint64_t set, int kind, size_t *size)
{
    uint64_t data = 0;
    char *bytes = NULL;

    *size = 0;

    if (!checklink (comgr.getfromset (set, kind, 0, &data))
        && !checklink (comgr.getdata (data, size, NULL))
        && (bytes = malloc (*size + 1))
        && checklink (comgr.getdata (data, size, bytes)))
    {
        free (bytes);
        bytes = NULL;
    }

    if (data)
        comgr.freedata (data);

    return bytes;
}

char *
yo_link (const char *chip, unsigned count, const yo_block_t *files,
         size_t *size)
{
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    uint64_t input = 0, output = 0, action = 0;
    char name[128], *out = NULL;

    pthread_once (&once, startcomgr);

    if (*comgr.error)
        return yo_fail ("cannot use amd_comgr, the linker of ROCm: %s",
                        comgr.error),
               NULL;

    snprintf (name, sizeof name, "amdgcn-amd-amdhsa--%s", chip);
    int bad = checklink (comgr.newset (&input))
              || checklink (comgr.newset (&output))
              || checklink (comgr.newaction (&action))
              || checklink (comgr.setchip (action, name))
              || checklink (comgr.setlogging (action, true));

    for (unsigned i = 0; i < count && !bad; i++)
    {
        uint64_t data = 0;

        snprintf (name, sizeof name, "step%u.o", i);
        bad = checklink (comgr.newdata (comgrrelocatable, &data))
              || checklink (comgr.setdata (data, files[i].size, files[i].ptr))
              || checklink (comgr.setname (data, name))
              || checklink (comgr.addtoset (input, data));

        if (data)
            comgr.freedata (data); /* The set keeps it.  */
    }

    if (!bad)
    {
        int code = comgr.act (comgrlink, action, input, output);

        out = code ? NULL : firstdata (output, comgrexecutable, size);
        char *log = code ? firstdata (output, comgrlog, size) : NULL;

        if (code)
            checklink (code);

        if (log && *size)
            yo_fail ("amd_comgr cannot link a kernel: %.*s", (int)*size, log);

        free (log);
    }

    if (input)
        comgr.freeset (input);

    if (output)
        comgr.freeset (output);

    if (action)
        comgr.freeaction (action);

    return out;
}

/* Devices.  */

/* Copies go through memory of the host that the system cannot move, since the
   GPU is slow with other memory.  It is a row of pieces that are used in
   turns: while the GPU copies some, the host works with another.  */
#define npieces 4
#define piecesize ((size_t)2 << 20)

struct ring
{
    char *bytes;
    void *events[npieces];
    bool busy[npieces];
};

struct rocm
{
    yo_dev_t d;
    int i;
    int wave;
    char triple[24], cpu[64], features[128];
    void *stream;
    struct ring up, down;

    /* The piece of UP that is filled now, and how much of it is taken.  */
    size_t now, taken;
};

struct yo_code
{
    void *module;
    void *steps[];
};

/* Make the GPU the current one of this thread, as HIP needs for most calls.
   Return the old one for restore, since other parts of the process may use HIP
   too.  A single GPU always is the current one.  */
static int
enter (const struct rocm *r)
{
    int old = -1;

    if (hip.count == 1)
        return -1;

    if (hip.getdevice (&old) || old == r->i)
        old = -1;

    hip.setdevice (r->i);

    return old;
}

static int
leave (int old, int result)
{
    if (old >= 0)
        hip.setdevice (old);

    return result;
}

static int
openring (struct ring *g)
{
    void *bytes = NULL;
    int bad = check (hip.hostmalloc (&bytes, npieces * piecesize, 0),
                     "reserve memory for copies");

    g->bytes = bytes;

    for (int i = 0; i < npieces && !bad; i++)
        bad = check (hip.newevent (&g->events[i], hipplainevent),
                     "create an event");

    return bad;
}

static void
closering (struct ring *g)
{
    for (int i = 0; i < npieces; i++)
        if (g->events[i])
            hip.freeevent (g->events[i]);

    if (g->bytes)
        hip.hostfree (g->bytes);
}

/* Note that the work so far uses piece I.  */
static int
mark (struct rocm *r, struct ring *g, size_t i)
{
    g->busy[i] = true;

    return check (hip.record (g->events[i], r->stream), "mark a copy");
}

/* Wait until the GPU does not use piece I any more.  */
static int
finish (struct ring *g, size_t i)
{
    bool busy = g->busy[i];

    g->busy[i] = false;

    return busy ? check (hip.syncevent (g->events[i]), "finish earlier work")
                : 0;
}

static void *
rocmalloc (yo_dev_t *d, size_t size)
{
    void *ptr = NULL;
    int old = enter ((struct rocm *)d);

    return leave (old, hip.malloc (&ptr, size)) ? NULL : ptr;
}

static void
rocmfree (yo_dev_t *d, void *ptr)
{
    leave (enter ((struct rocm *)d), hip.free (ptr));
}

static int
rocmwrite (yo_dev_t *d, void *to, const void *from, size_t size)
{
    struct rocm *r = (struct rocm *)d;
    int old = enter (r), bad = 0;

    while (size && !bad)
    {
        if (r->taken == piecesize)
        {
            bad = mark (r, &r->up, r->now);
            r->now = (r->now + 1) % npieces;
            r->taken = 0;
        }

        if (bad || (bad = finish (&r->up, r->now)))
            break;

        char *room = r->up.bytes + r->now * piecesize + r->taken;
        size_t part = piecesize - r->taken;

        part = size < part ? size : part;
        r->taken += yo_roundup (part, 64);
        memcpy (room, from, part);
        bad = check (hip.upload (to, room, part, r->stream), "copy to the GPU");
        to = (char *)to + part;
        from = (const char *)from + part;
        size -= part;
    }

    return leave (old, bad);
}

static int
rocmsync (yo_dev_t *d)
{
    struct rocm *r = (struct rocm *)d;
    int old = enter (r), now;

    /* The first function does not tell when a kernel has failed, but all others
       do.  */
    int bad = check (hip.syncstream (r->stream), "finish a launch");

    return leave (old,
                  bad ? bad : check (hip.getdevice (&now), "finish a launch"));
}

static int
rocmread (yo_dev_t *d, void *to, const void *from, size_t size)
{
    struct rocm *r = (struct rocm *)d;
    struct ring *g = &r->down;
    size_t parts = (size + piecesize - 1) / piecesize, sent = 0;
    int old = enter (r), bad = 0;
#define partsize(i)                                                            \
    ((i) + 1 < parts ? piecesize : size - (parts - 1) * piecesize)
    for (size_t done = 0; done < parts && !bad; done++)
    {
        /* Keep the GPU busy with all pieces.  */
        for (; sent < parts && sent < done + npieces && !bad; sent++)
        {
            size_t i = sent % npieces;

            bad = check (hip.download (g->bytes + i * piecesize,
                                       (char *)from + sent * piecesize,
                                       partsize (sent), r->stream),
                         "copy from the GPU")
                  || mark (r, g, i);
        }

        size_t i = done % npieces;

        if (!bad && !(bad = finish (g, i)))
            memcpy ((char *)to + done * piecesize, g->bytes + i * piecesize,
                    partsize (done));
    }

    /* This tells whether a launch failed.  */
    return leave (old, bad) ? -1 : rocmsync (d);
}

static int
rocmcopy (yo_dev_t *d, void *to, const void *from, size_t size)
{
    struct rocm *r = (struct rocm *)d;
    int old = enter (r);

    return leave (old, check (hip.copy (to, (void *)from, size, r->stream),
                              "copy on the GPU"));
}

static int
rocmfill (yo_dev_t *d, void *to, uint8_t byte, size_t size)
{
    struct rocm *r = (struct rocm *)d;
    int old = enter (r);

    return leave (old, check (hip.fill (to, byte, size, r->stream),
                              "fill memory of the GPU"));
}

static int
rocmidle (yo_dev_t *d)
{
    struct rocm *r = (struct rocm *)d;
    int old = enter (r);

    return leave (old, !hip.askstream (r->stream));
}

static void *
rocmqueue (yo_dev_t *d)
{
    return ((struct rocm *)d)->stream;
}

static void
rocmunload (yo_dev_t *d, yo_code_t *code)
{
    /* The GPU may still run a step.  */
    struct rocm *r = (struct rocm *)d;
    int old = enter (r);

    hip.syncstream (r->stream);

    if (code->module)
        hip.freemodule (code->module);

    leave (old, 0);
    free (code);
}

static yo_code_t *
rocmload (yo_dev_t *d, const yo_image_t *image)
{
    struct rocm *r = (struct rocm *)d;

    yo_code_t *code
        = calloc (1, sizeof *code + image->nsteps * sizeof (void *));

    if (!code)
        return NULL;

    int old = enter (r);
    int bad = check (
        hip.loadmodule (&code->module, yo_get (image, char, yo_partcode)),
        "load a kernel");

    for (uint32_t i = 0; i < image->nsteps && !bad; i++)
    {
        char name[16];

        snprintf (name, sizeof name, "step%u", i);
        bad = check (hip.getfunction (&code->steps[i], code->module, name),
                     "find a step of a kernel");
    }

    if (leave (old, bad))
        return rocmunload (d, code), NULL;

    return code;
}

static int
rocmrun (yo_dev_t *d, yo_code_t *code, unsigned step, uint64_t *args,
         unsigned nptrs, unsigned nnums, int64_t units, int64_t work)
{
    struct rocm *r = (struct rocm *)d;

    (void)work;

    if (units < 1)
        return 0;

    if (units > (int64_t)UINT32_MAX + 1 - yo_groupsize)
        return yo_fail ("a step has %lld units, which are too many for the GPU",
                        (long long)units);

    /* Pairs of a name and a value: 1 is the memory with the arguments, which
       HIP copies, 2 is its size, and 3 is the end.  */
    size_t size = (nptrs + nnums) * sizeof *args;
    void *extra[] = { (void *)1, args, (void *)2, &size, (void *)3 };
    unsigned groups = (unsigned)((units + yo_groupsize - 1) / yo_groupsize);
    unsigned items = units < yo_groupsize ? (unsigned)units : yo_groupsize;
    int old = enter (r);

    return leave (old,
                  check (hip.launch (code->steps[step], groups, 1, 1, items, 1,
                                     1, 0, r->stream, NULL, extra),
                         "launch a kernel"));
}

/* Errors have no meaning here: the GPU is lost then, and so is its memory. */
static void
rocmclose (yo_dev_t *d)
{
    struct rocm *r = (struct rocm *)d;
    int old = enter (r);

    if (r->stream)
        hip.syncstream (r->stream);

    closering (&r->up);
    closering (&r->down);

    if (r->stream)
        hip.freestream (r->stream);

    leave (old, 0);
    free (r);
}

static const yo_devops_t ops
    = { rocmclose, rocmalloc,  rocmfree, rocmwrite, rocmread,
        rocmcopy,  rocmfill,   rocmsync, rocmidle,  rocmqueue,
        rocmload,  rocmunload, rocmrun };

unsigned
yo_countrocm (void)
{
    return openhip () ? 0 : (unsigned)hip.count;
}

/* Find out what the compiler has to know.  */
static int
describe (struct rocm *r)
{
    /* The structure hipDeviceProp_tR0600 has 1472 bytes.  The product is at its
       start, and the name of the chip with its settings, such as
       "gfx90a:sramecc+:xnack-", at byte 1160.  A new layout would get a new
       name.  */
    _Alignas (16) char all[8192] = { 0 };
    int items = 0, l2 = 0, units = 0;
    yo_target_t *t = &r->d.target;
    yo_info_t *info = &r->d.info;
    const char *what = "read the properties of the GPU";

    if (check (hip.properties (all, r->i), what)
        || check (hip.attribute (&r->wave, hipwave, r->i), what)
        || check (hip.attribute (&items, hipmostitems, r->i), what)
        || check (hip.attribute (&l2, hipl2, r->i), what)
        || check (hip.attribute (&units, hipunits, r->i), what))
        return -1;

    snprintf (info->name, sizeof info->name, "%.255s", all);
    snprintf (info->chip, sizeof info->chip, "%.63s", all + 1160);

    if (strncmp (info->chip, "gfx", 3) || (r->wave != 32 && r->wave != 64)
        || items < yo_groupsize)
        return yo_fail ("Yo does not know the GPU \"%s\" with waves of %d work "
                        "items",
                        info->chip, r->wave);

    /* A setting like "xnack-" is the feature "-xnack"  */
    strcpy (r->triple, "amdgcn-amd-amdhsa");
    int n = snprintf (r->features, sizeof r->features, "+wavefrontsize%d",
                      r->wave);

    size_t end = strcspn (info->chip, ":");

    snprintf (r->cpu, sizeof r->cpu, "%.*s", (int)end, info->chip);

    for (const char *at = info->chip + end; *at; at += end)
    {
        end = strcspn (++at, ":");

        if (end)
            n += snprintf (r->features + n, sizeof r->features - (size_t)n,
                           ",%c%.*s", at[end - 1], (int)end - 1, at);
    }

    /* Each work item has registers of one number.  HIP does not tell the size
       of the first cache, and no chip has less than this.  */
    t->triple = r->triple;
    t->cpu = r->cpu;
    t->features = r->features;
    t->isgpu = true;
    t->vectorbits = 32;
    t->registers = 256;
    t->l1 = 16 << 10;
    t->l2 = l2 > 0 ? (size_t)l2 : 2 << 20;
    t->cores = units > 0 ? (unsigned)units : 1;
    info->isgpu = 1;
    info->cores = t->cores;
    info->vector = (unsigned)r->wave * 32;
    info->l2 = t->l2;

    if (hip.totalmem (&info->memory, r->i))
        info->memory = 0;

    return 0;
}

yo_dev_t *
yo_openrocm (int i)
{
    if (openhip ())
        return NULL;

    if (i >= hip.count)
        return yo_fail (
                   "there is no GPU number %d; this computer has %d, counted "
                   "from 0",
                   i, hip.count),
               NULL;

    struct rocm *r = calloc (1, sizeof *r);

    if (!r)
        return yo_fail ("there is no memory for a context"), NULL;

    r->i = i;
    r->d.ops = &ops;
    r->d.keepmost = SIZE_MAX;

    int old = enter (r);
    int bad = describe (r) || openring (&r->up) || openring (&r->down)
              || check (hip.newstream (&r->stream, 0), "create a stream");

    leave (old, 0);

    return bad ? rocmclose (&r->d), NULL : &r->d;
}
