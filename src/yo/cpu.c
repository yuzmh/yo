/* cpu.c - The processor as a device.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "core.h"
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

/* Blocks from yo_large on are kept, and have large pages.  The C library is
   fast enough for smaller ones.  */
#define hugepage (2 << 20)
#define smallpage (4 << 10)

/* The bytes that a thread copies at once.  */
#define piece (256 << 10)

/* Return SIZE bytes that are aligned for kernels, or NULL.  */
static void *
cpunewmem (yo_dev_t *d, size_t size)
{
    static atomic_uint count;
    char *ptr = NULL;

    if (size < yo_large)
        return aligned_alloc (yo_align, yo_roundup (size, yo_align));

    if (posix_memalign ((void **)&ptr, hugepage, size + smallpage))
        return NULL;

#ifdef MADV_HUGEPAGE
    madvise (ptr, size, MADV_HUGEPAGE);
#endif

    return ptr + atomic_fetch_add (&count, 1) * yo_apart % smallpage;
}

/* Free the SIZE bytes at PTR, which are from cpunewmem.  */
static void
cpufreemem (yo_dev_t *d, void *ptr, size_t size)
{
    free (size < yo_large ? ptr : (char *)ptr - (uintptr_t)ptr % smallpage);
}

/* Copy the first number of bytes as a step, from the second pointer to the
   first.  */
static void
copypieces (void *const *slots, const int64_t *nums, int64_t first,
            int64_t last)
{
    const char *from = slots[1];
    char *to = slots[0];
    int64_t begin = first * piece, end = last * piece;

    end = end < nums[0] ? end : nums[0];
    memcpy (to + begin, from + begin, end - begin);
}

/* Set the bytes of the first pointer to the second number.  */
static void
fillpieces (void *const *slots, const int64_t *nums, int64_t first,
            int64_t last)
{
    char *to = slots[0];
    int64_t begin = first * piece, end = last * piece;

    end = end < nums[0] ? end : nums[0];
    memset (to + begin, nums[1], end - begin);
}

/* Copy SIZE bytes, on all threads if they are many.  */
static int
cpucopy (yo_dev_t *d, void *restrict to, const void *restrict from, size_t size)
{
    /* One thread cannot use all of the memory's speed.  */
    if (size < 4 * piece)
    {
        memcpy (to, from, size);

        return 0;
    }

    void *slots[] = { to, (void *)from };
    int64_t nums[] = { size };

    yo_parallel (copypieces, slots, nums, (size + piece - 1) / piece, size / 10,
                 d->target.cores);

    return 0;
}

/* Set SIZE bytes to BYTE.  */
static int
cpufill (yo_dev_t *d, void *to, uint8_t byte, size_t size)
{
    int64_t nums[] = { size, byte };

    yo_parallel (fillpieces, &to, nums, (size + piece - 1) / piece, size / 20,
                 d->target.cores);

    return 0;
}

/* Launches have finished when they return, so there is nothing to wait for.  */
static int
cpusync (yo_dev_t *d)
{
    return 0;
}

/* Return 1, as no launch goes on.  */
static int
cpuidle (yo_dev_t *d)
{
    return 1;
}

/* Return NULL, as there is no queue.  */
static void *
cpuqueue (yo_dev_t *d)
{
    return NULL;
}

/* Load the code of IMAGE, or return NULL.  */
static yo_code_t *
cpunewcode (yo_dev_t *d, const yo_image_t *image)
{
    return yo_jitcode (&d->driver, image);
}

/* Unload CODE.  */
static void
cpufreecode (yo_dev_t *d, yo_code_t *code)
{
    yo_jitcodefree (d->driver, code);
}

/* Run the step of C with ARGS, on some threads if it pays.  */
static int
cpurun (yo_dev_t *d, yo_code_t *code, const yo_cmd_t *c, yo_word_t *args)
{
    yo_parallel (code->steps[c->a].run, &args->ptr, &args[c->nslots].num,
                 c->size, c->work, d->target.cores);

    return 0;
}

/* Free the device.  */
static void
cpuclose (yo_dev_t *d)
{
    yo_jitfree (d->driver);
    free (d);
}

static const yo_devops_t ops = {
    .close = cpuclose,
    .newmem = cpunewmem,
    .freemem = cpufreemem,
    .write = cpucopy,
    .read = cpucopy,
    .copy = cpucopy,
    .fill = cpufill,
    .sync = cpusync,
    .idle = cpuidle,
    .queue = cpuqueue,
    .newcode = cpunewcode,
    .freecode = cpufreecode,
    .run = cpurun,
};

/* Load the functions of the C library for vectors, so that kernels find them.
   Return whether there are all that LLVM may call: this one belongs to the
   last that were added.  */
static bool
loadvectormath (void)
{
#ifdef __GLIBC__
    void *library = dlopen ("libmvec.so.1", RTLD_NOW | RTLD_GLOBAL);
#ifdef __aarch64__
    const char *name = "_ZGVnN4vv_powf";
#else
    const char *name = "_ZGVbN4v_tanf";
#endif

    return dlopen ("libm.so.6", RTLD_NOW | RTLD_GLOBAL) && library
           && dlsym (library, name);
#else
    return false;
#endif
}

yo_dev_t *
yo_opencpu (unsigned threads)
{
    yo_dev_t *d = calloc (1, sizeof *d);

    if (!d)
        return yo_none ("there is no memory for a context");

    yo_target_t *t = &d->target;
    yo_info_t *info = &d->info;

    d->ops = &ops;
    d->keepfrom = yo_large;
    d->keepmost = 512 << 20;

    yo_describecpu (t);

    bool wide = strstr (t->features, "+avx512f");

    t->vectorbits = wide ? 512 : strstr (t->features, "+avx2") ? 256 : 128;
    t->registers = 32;

#ifdef __x86_64__
    if (!wide)
        t->registers = 16;
#endif

    t->vectormath = loadvectormath ();
    t->cores = yo_numcores ();

    if (threads && threads < t->cores)
        t->cores = threads;

    t->l1 = yo_cachesize (1);
    t->l2 = yo_cachesize (2);
    t->l3 = yo_cachesize (3);

    if (!t->l1)
        t->l1 = 32 << 10;

    if (!t->l2)
        t->l2 = 512 << 10;

    snprintf (info->name, sizeof info->name, "%s", t->cpu);
    snprintf (info->chip, sizeof info->chip, "%s", t->cpu);
    info->l1 = t->l1;
    info->l2 = t->l2;
    info->l3 = t->l3;
    info->memory = yo_ramsize ();
    info->cores = t->cores;
    info->vector = t->vectorbits;

    return d;
}
