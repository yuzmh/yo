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

/* clang-format off */
/* The functions of HIP that return 0, or the code of an error.  They are the
     same from HIP 6 on.  */
#define hipfuncs(x)                                                           \
    x (init, "hipInit", (unsigned flags))                                     \
    x (devicecount, "hipGetDeviceCount", (int *count))                        \
    x (getdevice, "hipGetDevice", (int *i))                                   \
    x (setdevice, "hipSetDevice", (int i))                                    \
    x (attribute, "hipDeviceGetAttribute", (int *value, int which, int i))    \
    x (properties, "hipGetDevicePropertiesR0600", (void *all, int i))         \
    x (totalmem, "hipDeviceTotalMem", (size_t *bytes, int i))                 \
    x (malloc, "hipMalloc", (void **ptr, size_t size))                        \
    x (free, "hipFree", (void *ptr))                                          \
    x (hostmalloc, "hipHostMalloc", (void **ptr, size_t size, unsigned flags))\
    x (hostfree, "hipHostFree", (void *ptr))                                  \
    x (upload, "hipMemcpyHtoDAsync",                                          \
       (void *restrict to, const void *restrict from, size_t size, void *stream))               \
    x (download, "hipMemcpyDtoHAsync",                                        \
       (void *restrict to, const void *restrict from, size_t size, void *stream))               \
    x (copy, "hipMemcpyDtoDAsync",                                            \
       (void *restrict to, const void *restrict from, size_t size, void *stream))               \
    x (fill, "hipMemsetAsync",                                                \
       (void *to, int byte, size_t size, void *stream))                       \
    x (newstream, "hipStreamCreateWithFlags", (void **stream, unsigned flags))\
    x (freestream, "hipStreamDestroy", (void *stream))                        \
    x (syncstream, "hipStreamSynchronize", (void *stream))                    \
    x (askstream, "hipStreamQuery", (void *stream))                           \
    x (newevent, "hipEventCreateWithFlags", (void **event, unsigned flags))   \
    x (freeevent, "hipEventDestroy", (void *event))                           \
    x (record, "hipEventRecord", (void *event, void *stream))                 \
    x (syncevent, "hipEventSynchronize", (void *event))                       \
    x (loadmodule, "hipModuleLoadData", (void **module, const void *bytes))   \
    x (freemodule, "hipModuleUnload", (void *module))                         \
    x (getfunction, "hipModuleGetFunction",                                   \
       (void **function, void *module, const char *name))                     \
    x (launch, "hipModuleLaunchKernel",                                       \
       (void *function, unsigned groupsx, unsigned groupsy, unsigned groupsz, \
        unsigned itemsx, unsigned itemsy, unsigned itemsz, unsigned shared,   \
        void *stream, void **args, void **extra))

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
    hipfuncs (x)
    const char *(*errortext) (int code);
    int count; /* The number of GPUs.  */
    char error[512];
} hip;

static struct
{
    comgrfuncs (x)
    void (*version) (size_t *major, size_t *minor);
    char error[512];
} comgr;

#undef x
/* clang-format on */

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

/* Set the function AT, or the error.  */
static void
find (void *library, const char *name, void *at, char error[512])
{
    void *found = dlsym (library, name);

    if (!found)
        snprintf (error, 512, "this version of ROCm has no %s", name);

    memcpy (at, &found, sizeof found);
}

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

#define x(name, symbol, args) find (library, symbol, &hip.name, hip.error);
    hipfuncs (x);
#undef x
    find (library, "hipGetErrorString", &hip.errortext, hip.error);

    if (*hip.error)
        return;

    int code = hip.init (0);

    if (!code)
        code = hip.devicecount (&hip.count);

    if (code)
        snprintf (hip.error, sizeof hip.error, "HIP does not start: %s%s",
                  hip.errortext (code),
                  code == hipnodevice
                      ? "; is there a GPU, and may this user open /dev/kfd?"
                      : "");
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

#define x(name, symbol, args) find (library, symbol, &comgr.name, comgr.error);
    comgrfuncs (x);
#undef x
    find (library, "amd_comgr_get_version", &comgr.version, comgr.error);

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

char *
yo_link (const char *chip, int count, const yo_block_t *files, size_t *size)
{
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    uint64_t input = 0, output = 0, action = 0;
    char name[128], *out = NULL;

    pthread_once (&once, startcomgr);

    if (*comgr.error)
        return yo_none ("cannot use amd_comgr, the linker of ROCm: %s",
                        comgr.error);

    snprintf (name, sizeof name, "amdgcn-amd-amdhsa--%s", chip);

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

/* Copies go through memory of the host that the system cannot move, since the
   GPU is slow with other memory.  It is a row of pieces that are used in
   turns: while the GPU copies some, the host works with another.  Such memory
   takes long to reserve, so each piece is made when it is first used.  */
#define npieces 4
#define piecesize ((size_t)2 << 20)

struct ring
{
    char *pieces[npieces];
    void *events[npieces];
    bool busy[npieces];
};

typedef struct ring ring_t;

struct rocm
{
    yo_dev_t d;
    int i, wave;
    void *stream;
    ring_t up, down;

    /* The piece of UP that is filled now, and how much of it is taken.  */
    size_t now, taken;

    char triple[24], cpu[64], features[128];
};

typedef struct rocm rocm_t;

/* Make the GPU the current one of this thread, as HIP needs for most calls.
   Return the old one for leave, since other parts of the process may use HIP
   too.  A single GPU always is the current one.  */
static int
enter (const rocm_t *r)
{
    int old = -1;

    if (hip.count == 1)
        return -1;

    if (hip.getdevice (&old) || old == r->i)
        old = -1;

    hip.setdevice (r->i);

    return old;
}

/* Make the GPU number OLD the current one again, and return RESULT.  */
static int
leave (int old, int result)
{
    if (old >= 0)
        hip.setdevice (old);

    return result;
}

/* Free all pieces of G.  */
static void
closering (ring_t *g)
{
    for (int i = 0; i < npieces; i++)
    {
        if (g->events[i])
            hip.freeevent (g->events[i]);

        if (g->pieces[i])
            hip.hostfree (g->pieces[i]);
    }
}

/* Note that the work so far uses piece I.  */
static int
mark (rocm_t *r, ring_t *g, size_t i)
{
    g->busy[i] = true;

    return check (hip.record (g->events[i], r->stream), "mark a copy");
}

/* Wait until the GPU does not use piece I any more.  */
static int
finish (ring_t *g, size_t i)
{
    if (!g->busy[i])
        return 0;

    g->busy[i] = false;

    return check (hip.syncevent (g->events[i]), "finish earlier work");
}

/* Return piece I of G when the GPU does not use it, or NULL.  */
static char *
piece (ring_t *g, size_t i)
{
    void *bytes = NULL;

    if (g->pieces[i])
        return finish (g, i) ? NULL : g->pieces[i];

    if ((!g->events[i]
         && check (hip.newevent (&g->events[i], hipplainevent),
                   "create an event"))
        || check (hip.hostmalloc (&bytes, piecesize, 0),
                  "reserve memory for copies"))
        return NULL;

    return g->pieces[i] = bytes;
}

/* Return SIZE bytes of the GPU, or NULL.  */
static void *
rocmnewmem (yo_dev_t *d, size_t size)
{
    void *ptr = NULL;
    int old = enter (d->driver);

    return leave (old, hip.malloc (&ptr, size)) ? NULL : ptr;
}

/* Free memory of rocmnewmem.  The GPU must not use it any more.  */
static void
rocmfreemem (yo_dev_t *d, void *ptr, size_t size)
{
    int old = enter (d->driver);

    leave (old, hip.free (ptr));
}

/* Send at most a piece, and set SIZE to what was sent.  */
static int
sendpiece (rocm_t *r, char *restrict to, const char *restrict from,
           size_t *restrict size)
{
    if (r->taken == piecesize)
    {
        if (mark (r, &r->up, r->now))
            return -1;

        r->now = (r->now + 1) % npieces;
        r->taken = 0;
    }

    char *room = piece (&r->up, r->now);

    if (!room)
        return -1;

    room += r->taken;

    if (*size > piecesize - r->taken)
        *size = piecesize - r->taken;

    r->taken += yo_roundup (*size, 64);
    memcpy (room, from, *size);

    return check (hip.upload (to, room, *size, r->stream), "copy to the GPU");
}

/* Copy SIZE bytes from the host to the GPU.  FROM can change after this.  */
static int
rocmwrite (yo_dev_t *d, void *restrict to, const void *restrict from,
           size_t size)
{
    rocm_t *r = d->driver;
    const char *source = from;
    char *target = to;
    int old = enter (r), bad = 0;

    for (size_t done = 0, part; done < size && !bad; done += part)
    {
        part = size - done;
        bad = sendpiece (r, target + done, source + done, &part);
    }

    return leave (old, bad);
}

/* Wait for all work, and fail if some of it failed.  */
static int
rocmsync (yo_dev_t *d)
{
    rocm_t *r = d->driver;
    int old = enter (r), now;
    const char *what = "finish a launch";

    /* The first function does not tell when a kernel has failed, but all
       others do.  */
    int bad = check (hip.syncstream (r->stream), what)
              || check (hip.getdevice (&now), what);

    return leave (old, bad ? -1 : 0);
}

/* Return the smaller one of A and B.  */
static size_t
least (size_t a, size_t b)
{
    return a < b ? a : b;
}

/* Copy SIZE bytes from the GPU to the host, and wait for them.  */
static int
rocmread (yo_dev_t *d, void *restrict to, const void *restrict from,
          size_t size)
{
    rocm_t *r = d->driver;
    ring_t *g = &r->down;
    const char *source = from;
    char *target = to;
    size_t sent = 0;
    int old = enter (r), bad = 0;

    for (size_t done = 0; done < size && !bad; done += piecesize)
    {
        /* Keep the GPU busy with all pieces.  */
        for (; sent < size && sent < done + npieces * piecesize && !bad;
             sent += piecesize)
        {
            size_t i = sent / piecesize % npieces;
            char *room = piece (g, i);

            bad = !room
                  || check (hip.download (room, source + sent,
                                          least (piecesize, size - sent),
                                          r->stream),
                            "copy from the GPU")
                  || mark (r, g, i);
        }

        size_t i = done / piecesize % npieces;

        bad = bad || finish (g, i);

        if (!bad)
            memcpy (target + done, g->pieces[i],
                    least (piecesize, size - done));
    }

    /* This tells whether a launch failed.  */
    return leave (old, bad) ? -1 : rocmsync (d);
}

/* Copy SIZE bytes on the GPU.  */
static int
rocmcopy (yo_dev_t *d, void *restrict to, const void *restrict from,
          size_t size)
{
    rocm_t *r = d->driver;
    int old = enter (r);

    return leave (
        old, check (hip.copy (to, from, size, r->stream), "copy on the GPU"));
}

/* Set SIZE bytes on the GPU to BYTE.  */
static int
rocmfill (yo_dev_t *d, void *to, uint8_t byte, size_t size)
{
    rocm_t *r = d->driver;
    int old = enter (r);

    return leave (old, check (hip.fill (to, byte, size, r->stream),
                              "fill memory of the GPU"));
}

/* Return 1 if the GPU has done all work, and 0 if not.  */
static int
rocmidle (yo_dev_t *d)
{
    rocm_t *r = d->driver;
    int old = enter (r);

    return leave (old, !hip.askstream (r->stream));
}

/* Return the stream of all work.  */
static void *
rocmqueue (yo_dev_t *d)
{
    rocm_t *r = d->driver;

    return r->stream;
}

/* Unload CODE, also if only a part of it was loaded.  */
static void
rocmfreecode (yo_dev_t *d, yo_code_t *code)
{
    rocm_t *r = d->driver;
    int old = enter (r);

    /* The GPU may still run a step.  */
    hip.syncstream (r->stream);

    if (code->library)
        hip.freemodule (code->library);

    leave (old, 0);
    free (code);
}

/* Load the code of IMAGE, and find its steps.  Return NULL after an error.  */
static yo_code_t *
rocmnewcode (yo_dev_t *d, const yo_image_t *image)
{
    yo_code_t *code
        = calloc (1, sizeof *code + image->nsteps * sizeof *code->steps);

    if (!code)
        return yo_none ("there is no memory for a kernel");

    int old = enter (d->driver);

    int bad
        = check (hip.loadmodule (&code->library, yo_get (image, yo_partcode)),
                 "load a kernel");

    for (uint32_t i = 0; i < image->nsteps && !bad; i++)
    {
        char name[16];

        snprintf (name, sizeof name, "step%u", i);
        bad = check (
            hip.getfunction (&code->steps[i].kernel, code->library, name),
            "find a step of a kernel");
    }

    if (!leave (old, bad))
        return code;

    rocmfreecode (d, code);

    return NULL;
}

/* Launch the step of C with ARGS, one work item for each unit.  */
static int
rocmrun (yo_dev_t *d, yo_code_t *code, const yo_cmd_t *c, yo_word_t *args)
{
    rocm_t *r = d->driver;
    void *kernel = code->steps[c->a].kernel;
    size_t size = (c->nslots + c->nnums) * sizeof *args;

    if (c->size < 1)
        return 0;

    if (c->size > UINT32_MAX - yo_groupsize)
        return yo_fail ("a step has %" PRId64 " units, which are too many for "
                        "the GPU",
                        c->size);

    unsigned groups = (c->size + yo_groupsize - 1) / yo_groupsize;
    unsigned items = least (c->size, yo_groupsize);

    /* Pairs of a name and a value: 1 is the memory with the arguments, which
       HIP copies, 2 is its size, and 3 is the end.  */
    void *extra[] = { (void *)1, args, (void *)2, &size, (void *)3 };
    int old = enter (r);

    return leave (old, check (hip.launch (kernel, groups, 1, 1, items, 1, 1, 0,
                                          r->stream, NULL, extra),
                              "launch a kernel"));
}

/* Errors have no meaning here: the GPU is lost then, and so is its memory.  */
static void
rocmclose (yo_dev_t *d)
{
    rocm_t *r = d->driver;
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

static const yo_devops_t ops = {
    .close = rocmclose,
    .newmem = rocmnewmem,
    .freemem = rocmfreemem,
    .write = rocmwrite,
    .read = rocmread,
    .copy = rocmcopy,
    .fill = rocmfill,
    .sync = rocmsync,
    .idle = rocmidle,
    .queue = rocmqueue,
    .newcode = rocmnewcode,
    .freecode = rocmfreecode,
    .run = rocmrun,
};

int
yo_countrocm (void)
{
    return openhip () ? 0 : hip.count;
}

/* Write the features of the CHIP, whose name may end with settings: one like
   ":xnack-" is the feature "-xnack".  */
static void
describechip (rocm_t *r, const char *chip)
{
    size_t end = strcspn (chip, ":");
    int n = snprintf (r->features, sizeof r->features, "+wavefrontsize%d",
                      r->wave);

    snprintf (r->cpu, sizeof r->cpu, "%.*s", (int)end, chip);

    for (chip += end; *chip; chip += end)
    {
        end = strcspn (++chip, ":");

        if (end)
            n += snprintf (r->features + n, sizeof r->features - n, ",%c%.*s",
                           chip[end - 1], (int)end - 1, chip);
    }
}

/* Find out what the compiler has to know.  */
static int
describe (rocm_t *r)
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
        return yo_fail ("Yo does not know the GPU \"%s\" with waves of %d "
                        "work items",
                        info->chip, r->wave);

    strcpy (r->triple, "amdgcn-amd-amdhsa");
    describechip (r, info->chip);

    /* Each work item has registers of one number.  HIP does not tell the size
       of the first cache, and no chip has less than this.  */
    t->triple = r->triple;
    t->cpu = r->cpu;
    t->features = r->features;
    t->isgpu = true;
    t->vectorbits = 32;
    t->registers = 256;
    t->l1 = 16 << 10;
    t->l2 = l2 > 0 ? l2 : 2 << 20;
    t->cores = units > 0 ? units : 1;

    info->isgpu = 1;
    info->cores = t->cores;
    info->vector = r->wave * 32;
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
        return yo_none ("there is no GPU number %d; this computer has %d, "
                        "counted from 0",
                        i, hip.count);

    rocm_t *r = calloc (1, sizeof *r);

    if (!r)
        return yo_none ("there is no memory for a context");

    r->i = i;
    r->d.ops = &ops;
    r->d.driver = r;
    r->d.keepmost = SIZE_MAX;

    int old = enter (r);
    int bad = describe (r)
              || check (hip.newstream (&r->stream, 0), "create a stream");

    leave (old, 0);

    if (!bad)
        return &r->d;

    rocmclose (&r->d);

    return NULL;
}
