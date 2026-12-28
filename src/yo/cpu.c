/* cpu.c - The processor as a device.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "core.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

struct cpu
{
    yo_dev_t d;
    void *jit;
};

/* A loaded kernel begins with its steps.  */
struct yo_code
{
    yo_step_t *steps;
    void *library;
};

/* Blocks from this size on are kept, and have large pages.  The C library is
   fast enough for smaller ones.  */
#define large ((size_t)1 << 20)
#define hugepage ((size_t)2 << 20)

/* The bytes that a thread copies at once.  */
#define piece ((int64_t)256 << 10)

static void *
cpualloc (yo_dev_t *d, size_t size)
{
    (void)d;
    void *ptr = NULL;

    if (posix_memalign (&ptr, size < large ? yo_align : hugepage, size))
        return NULL;
#ifdef MADV_HUGEPAGE
    if (size >= large)
        madvise (ptr, size, MADV_HUGEPAGE);
#endif
    return ptr;
}

static void
cpufree (yo_dev_t *d, void *ptr)
{
    (void)d;
    free (ptr);
}

/* Copy as a step does, from the second pointer to the first.  */
static void
copypieces (void *const *slots, const int64_t *size, int64_t first,
            int64_t last)
{
    int64_t begin = first * piece, end = last * piece;

    end = end < *size ? end : *size;
    memcpy ((char *)slots[0] + begin, (const char *)slots[1] + begin,
            (size_t)(end - begin));
}

/* Set the bytes of the first pointer to the second number.  */
static void
fillpieces (void *const *slots, const int64_t *nums, int64_t first,
            int64_t last)
{
    int64_t begin = first * piece, end = last * piece;

    end = end < *nums ? end : *nums;
    memset ((char *)slots[0] + begin, (int)nums[1], (size_t)(end - begin));
}

static int
cpucopy (yo_dev_t *d, void *to, const void *from, size_t size)
{
    /* One thread cannot use all of the memory's speed.  */
    if (size < (size_t)(4 * piece))
        return memcpy (to, from, size), 0;

    void *slots[] = { to, (void *)from };
    int64_t bytes = (int64_t)size;

    yo_parallel (copypieces, slots, &bytes, (bytes + piece - 1) / piece,
                 bytes / 10, d->target.cores);

    return 0;
}

static int
cpufill (yo_dev_t *d, void *to, uint8_t byte, size_t size)
{
    int64_t nums[] = { (int64_t)size, byte };

    yo_parallel (fillpieces, &to, nums, (nums[0] + piece - 1) / piece,
                 nums[0] / 20, d->target.cores);

    return 0;
}

static int
cpusync (yo_dev_t *d)
{
    (void)d;

    return 0;
}

static int
cpuidle (yo_dev_t *d)
{
    (void)d;

    return 1;
}

static void *
cpuqueue (yo_dev_t *d)
{
    (void)d;

    return NULL;
}

static yo_code_t *
cpuload (yo_dev_t *d, const yo_image_t *image)
{
    return yo_jitload (&((struct cpu *)d)->jit, image);
}

static void
cpuunload (yo_dev_t *d, yo_code_t *code)
{
    yo_jitunload (((struct cpu *)d)->jit, code);
}

static int
cpurun (yo_dev_t *d, yo_code_t *code, unsigned step, uint64_t *args,
        unsigned nptrs, unsigned nnums, int64_t units, int64_t work)
{
    (void)nnums;
    yo_parallel (code->steps[step], (void *const *)args,
                 (const int64_t *)args + nptrs, units, work, d->target.cores);

    return 0;
}

static void
cpuclose (yo_dev_t *d)
{
    yo_jitfree (((struct cpu *)d)->jit);
    free ((void *)d->target.triple);
    free ((void *)d->target.cpu);
    free ((void *)d->target.features);
    free (d);
}

static const yo_devops_t ops
    = { cpuclose, cpualloc, cpufree,  cpucopy, cpucopy,   cpucopy, cpufill,
        cpusync,  cpuidle,  cpuqueue, cpuload, cpuunload, cpurun };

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
    struct cpu *cpu = calloc (1, sizeof *cpu);

    if (!cpu)
        return yo_fail ("there is no memory for a context"), NULL;

    yo_dev_t *d = &cpu->d;
    yo_target_t *t = &d->target;

    d->ops = &ops;
    d->keepfrom = large;
    d->keepmost = (size_t)512 << 20;

    t->triple = yo_hosttriple ();
    t->cpu = yo_hostcpu ();
    t->features = yo_hostfeatures ();
    bool wide = strstr (t->features, "+avx512f");

    t->vectorbits = wide ? 512 : strstr (t->features, "+avx2") ? 256 : 128;
#ifdef __x86_64__
    t->registers = wide ? 32 : 16;
#else
    t->registers = 32;
#endif
    t->vectormath = loadvectormath ();
    t->cores = yo_numcores ();

    if (threads && threads < t->cores)
        t->cores = threads;

    t->l1 = yo_cachesize (1);
    t->l2 = yo_cachesize (2);
    t->l3 = yo_cachesize (3);

    yo_info_t *info = &d->info;

    snprintf (info->name, sizeof info->name, "%s", t->cpu);
    snprintf (info->chip, sizeof info->chip, "%s", t->cpu);
    info->l1 = t->l1 = t->l1 ? t->l1 : 32 << 10;
    info->l2 = t->l2 = t->l2 ? t->l2 : 512 << 10;
    info->l3 = t->l3;
    info->memory = yo_ramsize ();
    info->cores = t->cores;
    info->vector = t->vectorbits;

    return d;
}
