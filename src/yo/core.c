/* core.c - Errors, types, the system and memory.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "core.h"
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Errors.  */

/* Longer texts are cut.  */
static _Thread_local char lasterror[1024];

int
yo_failv (const char *format, va_list args)
{
    /* The arguments may point into the old text.  */
    char next[sizeof lasterror];

    vsnprintf (next, sizeof next, format, args);
    memcpy (lasterror, next, sizeof next);

    return -1;
}

int
yo_fail (const char *format, ...)
{
    va_list args;

    va_start (args, format);
    yo_failv (format, args);
    va_end (args);

    return -1;
}

const char *
yo_lasterr (void)
{
    return lasterror;
}

unsigned
yo_version (void)
{
    return YO_VERSION;
}

bool
yo_flag (const char *name)
{
    const char *text = getenv (name);

    return text && *text && strcmp (text, "0");
}

/* Types.  */

static const struct
{
    char name[14];
    yo_type_t type;
} names[] = {

#define x(name) { #name, yo_##name }
    x (bool),       x (f16),        x (f32),           x (f64),
    x (f80),        x (f128),       x (bf16),          x (index),
    x (f8e5m2),     x (f8e4m3),     x (f8e3m4),        x (f8e4m3fn),
    x (f8e5m2fnuz), x (f8e4m3fnuz), x (f8e4m3b11fnuz), x (f8e8m0fnu),
    x (f6e3m2fn),   x (f6e2m3fn),   x (f4e2m1fn)
#undef x
};

#define numnames (sizeof names / sizeof *names)

unsigned
yo_typebits (yo_type_t type)
{
    unsigned width = yo_width (type), kind = type >> 24;
    bool good = (kind == 1 || kind == 2) && width >= 1 && width <= 128;

    for (size_t i = 0; i < numnames && !good; i++)
        good = names[i].type == type;

    if (!good)
        return 0;

    /* The next power of two.  */
    return width < 2 ? 1 : 1u << (32 - __builtin_clz (width - 1));
}

char *
yo_typename (yo_type_t type, char name[16])
{
    for (size_t i = 0; i < numnames; i++)
        if (names[i].type == type)
            return strcpy (name, names[i].name);

    if (!yo_typebits (type))
        return strcpy (name, "invalid");

    snprintf (name, 16, "%c%u", type >> 24 == 1 ? 'u' : 'i', yo_width (type));

    return name;
}

yo_type_t
yo_typeby (const char *name)
{
    char same[16];

    for (size_t i = 0; name && i < numnames; i++)
        if (!strcmp (names[i].name, name))
            return names[i].type;

    if (!name || (*name != 'u' && *name != 'i'))
        return 0;

    /* Only the names that yo_typename writes.  */
    unsigned long width = strtoul (name + 1, NULL, 10);
    yo_type_t type = *name == 'u' ? yo_uint (width) : yo_sint (width);

    if (!yo_typebits (type) || strcmp (yo_typename (type, same), name))
        return 0;

    return type;
}

/* The most bytes of a tensor, so that sums of sizes never overflow.  */
#define mostbytes (UINT64_C (1) << 46)

size_t
yo_shapesize (yo_type_t type, int rank, const int64_t *shape)
{
    uint64_t bits = yo_typebits (type);

    for (int i = 0; i < rank; i++)
    {
        if (yo_isdyn (shape[i]))
            continue;

        uint64_t n = shape[i];

        /* Negative lengths are too large, too.  */
        if (!bits || !n || n > 8 * mostbytes / bits)
            return 0;

        bits *= n;
    }

    return (bits + 7) / 8;
}

size_t
yo_typesize (yo_type_t type, int64_t count)
{
    return yo_shapesize (type, 1, &count);
}

int
yo_isdyn (int64_t n)
{
    return n < yo_dynbase / 2;
}

/* The system.  */

/* Return the number of cores that this process may use, where threads that
   share a core count once, or 0.  */
static int
physicalcores (void)
{
    int count = 0;

    cpu_set_t mine, seen;

    CPU_ZERO (&seen);

    if (sched_getaffinity (0, sizeof mine, &mine))
        return 0;

    for (int i = 0; i < CPU_SETSIZE; i++)
    {
        char path[96];
        int first = i;

        if (!CPU_ISSET (i, &mine))
            continue;

        snprintf (path, sizeof path,
                  "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
                  i);

        FILE *file = fopen (path, "r");

        if (file)
        {
            if (fscanf (file, "%d", &first) != 1)
                first = i;

            fclose (file);
        }

        if (first < 0 || first >= CPU_SETSIZE || CPU_ISSET (first, &seen))
            continue;

        CPU_SET (first, &seen);
        count++;
    }

    return count;
}

unsigned
yo_numcores (void)
{
    const char *want = getenv ("YO_THREADS");
    long count = want ? atol (want) : 0;

    if (count < 1)
        count = physicalcores ();

    if (count < 1)
        count = sysconf (_SC_NPROCESSORS_ONLN);

    return count < 1 ? 1 : count > 256 ? 256 : count;
}

size_t
yo_cachesize (int level)
{
    long size = 0;

#ifdef _SC_LEVEL1_DCACHE_SIZE
    static const int which[] = { _SC_LEVEL1_DCACHE_SIZE, _SC_LEVEL2_CACHE_SIZE,
                                 _SC_LEVEL3_CACHE_SIZE };

    size = sysconf (which[level - 1]);
#endif

    return size > 0 ? size : 0;
}

size_t
yo_ramsize (void)
{
    size_t pages = sysconf (_SC_PHYS_PAGES);

    return pages * sysconf (_SC_PAGESIZE);
}

/* Memory of devices.  */

/* Return the size of a block for SIZE bytes, or 0 if it is too large.  There
   are eight sizes from one power of two to the next, so that a block fits
   buffers of similar sizes, and little is wasted.  */
static size_t
blocksize (const yo_dev_t *d, size_t size)
{
    size_t step = d->target.isgpu ? 256 : yo_align;

    if (size > SIZE_MAX / 2)
        return 0;

    if (!size)
        size = 1;

    if (size >= d->keepfrom && size >= 8 * step)
        step = (SIZE_MAX / 16 + 1) >> __builtin_clzl (size);

    return yo_roundup (size, step);
}

void *
yo_devnew (yo_dev_t *d, size_t size)
{
    void *ptr = NULL;

    size = blocksize (d, size);

    if (!size)
        return NULL;

    /* The block that was used last may still be in a cache.  */
    for (uint32_t i = d->nspare; i-- > 0 && !ptr;)
        if (d->spare[i].size == size)
        {
            ptr = d->spare[i].ptr;
            d->kept -= size;
            d->nspare--;
            memmove (d->spare + i, d->spare + i + 1,
                     (d->nspare - i) * sizeof *d->spare);
        }

    if (!ptr)
        ptr = d->ops->newmem (d, size);

    if (!ptr && d->kept)
    {
        yo_devshrink (d, 0);
        ptr = d->ops->newmem (d, size);
    }

    if (ptr)
        d->used += size;

    return ptr;
}

/* Keep a block for later, and return whether this was possible.  */
static bool
keep (yo_dev_t *d, void *ptr, size_t size)
{
    if (size < d->keepfrom || size > d->keepmost)
        return false;

    yo_devshrink (d, d->keepmost - size);

    if (d->nspare == d->capspare)
    {
        uint32_t cap = d->capspare * 2 + 8;
        yo_block_t *more = realloc (d->spare, cap * sizeof *more);

        if (!more)
            return false;

        d->spare = more;
        d->capspare = cap;
    }

    d->spare[d->nspare++] = (yo_block_t){ ptr, size };
    d->kept += size;

    return true;
}

void
yo_devfree (yo_dev_t *d, void *ptr, size_t size)
{
    if (!ptr)
        return;

    size = blocksize (d, size);
    d->used -= size;

    if (keep (d, ptr, size))
        return;

    /* A GPU may still work with it.  */
    d->ops->sync (d);
    d->ops->freemem (d, ptr, size);
}

void
yo_devshrink (yo_dev_t *d, size_t size)
{
    uint32_t n = 0;

    if (d->kept <= size)
        return;

    d->ops->sync (d);

    for (; d->kept > size; n++)
    {
        d->ops->freemem (d, d->spare[n].ptr, d->spare[n].size);
        d->kept -= d->spare[n].size;
    }

    d->nspare -= n;
    memmove (d->spare, d->spare + n, d->nspare * sizeof *d->spare);
}
