/* cuda.c - A driver of NVIDIA without a GPU.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   This is a library with the name and the functions of the real one.  Its GPU
   has memory that is copied and filled, but its kernels do nothing.  Each call
   is checked: that the context is the current one, that memory was allocated,
   and that a launch fits what the PTX of the kernel declares.  A mistake ends
   the program.

   FAKE_CHIP is the version of the chip, such as 75, and FAKE_PTX a file to
   which all PTX is added.  */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define api __attribute__ ((visibility ("default")))
#define check(x) ((x) ? (void)0 : fault (__func__, #x))

enum
{
    invalidvalue = 1,
    notready = 600,
    mostblocks = 1 << 16,
    moststeps = 1 << 12
};

/* A kernel: its name, and the bytes of its parameters.  */
struct kernel
{
    char name[32];
    size_t size;
};

typedef struct kernel kernel_t;

/* A link or a module, with all kernels in it.  What a link gives is the same
   structure as bytes.  */
struct module
{
    char mark[8];
    unsigned count;
    kernel_t kernels[];
};

typedef struct module module_t;

struct block
{
    char *ptr;
    size_t size;
};

static struct block blocks[mostblocks];
static unsigned nblocks;
static char thecontext, thestream;
static unsigned contexts, streams, events, modules, links;
static _Thread_local void *current;

/* Report a mistake in the function FUNC, and end the program.  */
static void
fault (const char *func, const char *what)
{
    fprintf (stderr, "wrong use of the driver: %s: %s\n", func, what);
    abort ();
}

/* Return whether SIZE bytes at PTR are memory of the GPU.  */
static bool
isours (const void *ptr, size_t size)
{
    const char *p = ptr;

    for (unsigned i = 0; i < nblocks; i++)
        if (blocks[i].ptr && p >= blocks[i].ptr
            && p + size <= blocks[i].ptr + blocks[i].size)
            return true;

    return false;
}

/* Return the number at the environment variable NAME, or OTHER.  */
static int
setting (const char *name, int other)
{
    const char *text = getenv (name);

    return text ? atoi (text) : other;
}

/* The library and its GPU.  */

api int
cuInit (unsigned flags)
{
    check (!flags);

    return 0;
}

api int
cuGetErrorString (int code, const char **text)
{
    *text = code == invalidvalue ? "invalid argument" : "no such error";

    return 0;
}

api int
cuDeviceGetCount (int *count)
{
    *count = 1;

    return 0;
}

api int
cuDeviceGet (int *dev, int i)
{
    check (!i);
    *dev = 0;

    return 0;
}

api int
cuDeviceGetName (char *name, int size, int dev)
{
    check (!dev);
    snprintf (name, size, "GPU for tests");

    return 0;
}

api int
cuDeviceTotalMem_v2 (size_t *bytes, int dev)
{
    check (!dev);
    *bytes = (size_t)1 << 30;

    return 0;
}

api int
cuDeviceGetAttribute (int *value, int which, int dev)
{
    int chip = setting ("FAKE_CHIP", 75);

    check (!dev);

    switch (which)
    {
    case 1:
        *value = 1024;
        break;
    case 10:
        *value = 32;
        break;
    case 16:
        *value = 40;
        break;
    case 75:
        *value = chip / 10;
        break;
    case 76:
        *value = chip % 10;
        break;
    default:
        return invalidvalue;
    }

    return 0;
}

api int
cuDevicePrimaryCtxRetain (void **context, int dev)
{
    check (!dev);
    contexts++;
    *context = &thecontext;

    return 0;
}

api int
cuDevicePrimaryCtxRelease_v2 (int dev)
{
    check (!dev && contexts);
    contexts--;

    /* The last one frees everything, so nothing may be left.  */
    check (contexts || (!streams && !events && !modules && !links));

    return 0;
}

api int
cuCtxGetCurrent (void **context)
{
    *context = current;

    return 0;
}

api int
cuCtxSetCurrent (void *context)
{
    check (!context || context == &thecontext);
    current = context;

    return 0;
}

/* Memory.  */

api int
cuMemAlloc_v2 (void **ptr, size_t size)
{
    check (current && size && nblocks < mostblocks);

    /* The start of each block shows that it was never written.  */
    char *new = aligned_alloc (512, (size + 511) / 512 * 512);

    if (!new)
        return 2;

    memset (new, 0xaa, size);
    blocks[nblocks++] = (struct block){ new, size };
    *ptr = new;

    return 0;
}

api int
cuMemFree_v2 (void *ptr)
{
    check (current);

    for (unsigned i = 0; i < nblocks; i++)
        if (blocks[i].ptr == ptr)
        {
            free (ptr);
            blocks[i] = blocks[--nblocks];

            return 0;
        }

    fault (__func__, "this memory was not allocated");

    return invalidvalue;
}

api int
cuMemHostAlloc (void **ptr, size_t size, unsigned flags)
{
    check (current && size && !flags);
    *ptr = malloc (size);

    return *ptr ? 0 : 2;
}

api int
cuMemFreeHost (void *ptr)
{
    check (current && ptr);
    free (ptr);

    return 0;
}

api int
cuMemcpyHtoDAsync_v2 (void *to, const void *from, size_t size, void *stream)
{
    check (current && stream == &thestream && isours (to, size));
    memcpy (to, from, size);

    return 0;
}

api int
cuMemcpyDtoHAsync_v2 (void *to, const void *from, size_t size, void *stream)
{
    check (current && stream == &thestream && isours (from, size));
    memcpy (to, from, size);

    return 0;
}

api int
cuMemcpyDtoDAsync_v2 (void *to, const void *from, size_t size, void *stream)
{
    check (current && stream == &thestream);
    check (isours (to, size) && isours (from, size));
    memmove (to, from, size);

    return 0;
}

api int
cuMemsetD8Async (void *to, unsigned char byte, size_t size, void *stream)
{
    check (current && stream == &thestream && isours (to, size));
    memset (to, byte, size);

    return 0;
}

/* Streams and events.  */

api int
cuStreamCreate (void **stream, unsigned flags)
{
    check (current && !flags);
    streams++;
    *stream = &thestream;

    return 0;
}

api int
cuStreamDestroy_v2 (void *stream)
{
    check (current && stream == &thestream && streams);
    streams--;

    return 0;
}

api int
cuStreamSynchronize (void *stream)
{
    check (current && stream == &thestream);

    return 0;
}

api int
cuStreamQuery (void *stream)
{
    static bool wasasked;

    check (current && stream == &thestream);

    /* Every other time, there is still work.  */
    wasasked = !wasasked;

    return wasasked ? notready : 0;
}

api int
cuEventCreate (void **event, unsigned flags)
{
    check (current && flags == 2);
    events++;
    *event = malloc (1);

    return 0;
}

api int
cuEventDestroy_v2 (void *event)
{
    check (current && event && events);
    events--;
    free (event);

    return 0;
}

api int
cuEventRecord (void *event, void *stream)
{
    check (current && event && stream == &thestream);

    return 0;
}

api int
cuEventSynchronize (void *event)
{
    check (current && event);

    return 0;
}

/* Links and modules.  */

/* Return the bytes of the parameters in TEXT, which ends with a bracket.  All
   of them have 8 bytes.  */
static size_t
countparams (const char *text)
{
    const char *end = strchr (text, ')');
    size_t size = 0;

    for (; (text = strstr (text, ".param")) && text < end; text++)
    {
        check (!strncmp (text, ".param .u64 ", 12));
        size += 8;
    }

    return size;
}

/* Add the kernels in the PTX TEXT to M.  */
static void
readptx (module_t *m, const char *text)
{
    static const char start[] = ".visible .entry ";
    unsigned count = m->count;
    char wanted[32];

    snprintf (wanted, sizeof wanted, ".target sm_");
    check (strstr (text, wanted) && strstr (text, ".address_size 64"));

    /* These are functions that no driver has.  */
    check (!strstr (text, ".extern"));

    while ((text = strstr (text, start)))
    {
        kernel_t *k = &m->kernels[m->count++];

        check (m->count <= moststeps);
        text += sizeof start - 1;
        snprintf (k->name, sizeof k->name, "%.*s", (int)strcspn (text, "("),
                  text);

        k->size = countparams (text);
    }

    check (m->count > count);
}

api int
cuLinkCreate_v2 (unsigned count, int *options, void **values, void **state)
{
    module_t *m = calloc (1, sizeof *m + moststeps * sizeof *m->kernels);

    check (current && count == 2 && options[0] == 5 && options[1] == 6);
    check (values[0] && (size_t)values[1] >= 256);
    strcpy (m->mark, "cubin");
    links++;
    *state = m;

    return 0;
}

api int
cuLinkAddData_v2 (void *state, int kind, void *data, size_t size,
                  const char *name, unsigned count, int *options, void **values)
{
    const char *path = getenv ("FAKE_PTX");
    const char *text = data;

    (void)options;
    (void)values;
    check (current && kind == 1 && *name && !count);
    check (size > 1 && !text[size - 1] && strlen (text) == size - 1);

    if (path)
    {
        FILE *file = fopen (path, "a");

        check (file);
        fwrite (text, 1, size - 1, file);
        fclose (file);
    }

    readptx (state, text);

    return 0;
}

api int
cuLinkComplete (void *state, void **code, size_t *size)
{
    module_t *m = state;

    check (current && m->count);
    *code = m;
    *size = sizeof *m + m->count * sizeof *m->kernels;

    return 0;
}

api int
cuLinkDestroy (void *state)
{
    check (current && state && links);
    links--;
    free (state);

    return 0;
}

api int
cuModuleLoadData (void **module, const void *bytes)
{
    const module_t *m = bytes;

    check (current);

    if (strcmp (m->mark, "cubin"))
        return invalidvalue;

    size_t size = sizeof *m + m->count * sizeof *m->kernels;

    *module = malloc (size);
    memcpy (*module, m, size);
    modules++;

    return 0;
}

api int
cuModuleUnload (void *module)
{
    check (current && module && modules);
    modules--;
    free (module);

    return 0;
}

api int
cuModuleGetFunction (void **function, void *module, const char *name)
{
    module_t *m = module;

    check (current);

    for (unsigned i = 0; i < m->count; i++)
        if (!strcmp (m->kernels[i].name, name))
        {
            *function = &m->kernels[i];

            return 0;
        }

    return invalidvalue;
}

api int
cuLaunchKernel (void *function, unsigned groupsx, unsigned groupsy,
                unsigned groupsz, unsigned itemsx, unsigned itemsy,
                unsigned itemsz, unsigned shared, void *stream, void **args,
                void **extra)
{
    const kernel_t *k = function;

    check (current && stream == &thestream && !args && !shared);
    check (groupsx && groupsy == 1 && groupsz == 1);
    check (itemsx && itemsx <= 1024 && itemsy == 1 && itemsz == 1);
    check (extra[0] == (void *)1 && extra[2] == (void *)2 && !extra[4]);
    check (*(size_t *)extra[3] == k->size);

    return 0;
}
