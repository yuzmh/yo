/* core.h - What the parts of the library share.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The parts in C know nothing of the compiler:

     core.c   errors, types, what the system tells, and memory
     pool.c   threads that share a step
     buf.c    contexts and buffers
     run.c    launches
     disk.c   the cache of compiled kernels
     cpu.c    the processor as a device
     rocm.c   GPUs of AMD

   These need LLVM or MLIR:

     fn.cc    builds kernels
     comp.cc  runs the passes of the compiler
     jit.cc   loads code for the processor

   A compiled kernel is one block of bytes, the image.  It has all that a
   launch needs, without pointers.  So to save a kernel is to write its image,
   and to load it is to read or map it.  */

#ifndef YO_CORE_H
#define YO_CORE_H

#include "yo.h"
#include <stdarg.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct yo_arginfo yo_arginfo_t;
typedef struct yo_slot yo_slot_t;
typedef struct yo_cmd yo_cmd_t;
typedef struct yo_range yo_range_t;
typedef struct yo_derived yo_derived_t;
typedef struct yo_limit yo_limit_t;
typedef struct yo_image yo_image_t;
typedef struct yo_target yo_target_t;
typedef struct yo_code yo_code_t;
typedef struct yo_ir yo_ir_t;
typedef struct yo_dev yo_dev_t;
typedef struct yo_devops yo_devops_t;
typedef struct yo_block yo_block_t;
typedef struct yo_prog yo_prog_t;
typedef struct yo_plan yo_plan_t;
typedef struct yo_body yo_body_t;

#define yo_cold __attribute__ ((cold, noinline))

/* The alignment of memory, which kernels rely on.  */
#define yo_align 64

static inline size_t
yo_roundup (size_t n, size_t to)
{
    return (n + to - 1) / to * to;
}

/* Errors.  */

/* Set the text of yo_error, and return -1.  */
int yo_fail (const char *format, ...) yo_cold
    __attribute__ ((format (printf, 1, 2)));
int yo_failv (const char *format, va_list args) yo_cold;

/* Return whether an environment variable is set to anything but "0"  */
bool yo_flag (const char *name);

/* Types and lengths.  */

/* Return the bits that an element takes in memory, or 0 for a wrong type. */
unsigned yo_typebits (yo_type_t type);

/* Return the bytes of a tensor with known lengths, or 0 if there are too many.
   Dynamic lengths count as 1.  */
size_t yo_shapesize (yo_type_t type, int rank, const int64_t *shape);

/* A length that only the launch knows is below all others: a multiple of a
   large step for its number, plus a small constant.  So constants can be added
   to all lengths.  */
#define yo_dynstep ((int64_t)1 << 40)
#define yo_dynbase (-((int64_t)1 << 62))
#define yo_maxdyn 65536

static inline int64_t
yo_dynsize (unsigned i)
{
    return yo_dynbase + (int64_t)i * yo_dynstep;
}

/* Return the number of the dynamic length in N, and the constant.  */
static inline unsigned
yo_dynindex (int64_t n)
{
    return (unsigned)((n - yo_dynbase + yo_dynstep / 2) / yo_dynstep);
}

static inline int64_t
yo_dynrest (int64_t n)
{
    return n - yo_dynsize (yo_dynindex (n));
}

/* Return what N is if the dynamic lengths are KNOWN.  */
static inline int64_t
yo_actual (int64_t n, const int64_t *known)
{
    return yo_isdyn (n) ? known[yo_dynindex (n)] + yo_dynrest (n) : n;
}

/* The system.  */

unsigned yo_numcores (void);     /* Those of this process, or YO_THREADS.  */
size_t yo_cachesize (int level); /* Or 0 if it is not known.  */
size_t yo_ramsize (void);

/* Threads.  */

/* A compiled step for the processor.  SLOTS are pointers, and then numbers.
   It does the units of work from FIRST to before LAST.  */
typedef void (*yo_step_t) (void *const *slots, const int64_t *nums,
                           int64_t first, int64_t last);

/* Run all units, which take about WORK nanoseconds on one thread, on at most
   MOST threads if it pays.  */
void yo_parallel (yo_step_t step, void *const *slots, const int64_t *nums,
                  int64_t units, int64_t work, unsigned most);

/* Images.  */

/* An argument, as the program sees it.  */
struct yo_arginfo
{
    yo_type_t type;
    uint16_t rank, isout;
    int64_t dims[yo_maxrank];
};

/* A launch has a table of pointers, the slots.  Commands name memory by the
   number of its slot, so that a loop can exchange two without a copy.  */
enum yo_origin
{
    yo_fromarg,   /* Argument VALUE.  */
    yo_fromarena, /* VALUE bytes behind the start of the arena, or, before the
                     lengths are known, live range VALUE.  */
    yo_fromdata   /* VALUE bytes behind the start of the constants.  */
};

struct yo_slot
{
    uint64_t origin : 2, value : 62;
};

/* The most loops around a command.  */
#define yo_maxdepth 64

enum yo_cmdkind
{
    yo_cmdstep, /* Run step A.  */
    yo_cmdcopy, /* Copy SIZE bytes, or only the pieces, from slot A to slot B,
                   unless they are the same memory.  */
    yo_cmdloop, /* Repeat the commands up to the end SIZE times, or not at all
                   if there is a flag A and it is 0.  B commands lie between. */
    yo_cmdend,  /* Leave the loop if there is a flag A and it is 0.  */
    yo_cmdswap, /* Exchange slots A and B.  */
    yo_cmdtest, /* Set flag B to the bit in slot A.  */
    yo_cmdif,   /* Pass over the next SIZE commands if flag A is 0.  */
    yo_cmdelse  /* Pass over the next SIZE commands.  */
};

#define yo_noflag UINT32_MAX

/* Where a number for a step comes from.  */
enum yo_numkind
{
    yo_numloop, /* The iteration of the loop with this depth.  */
    yo_numlen,  /* This length.  */
    yo_numunits /* How many units run as one, or how many a GPU has.  */
};

/* The lists of a command follow one another in the words of the image, in the
   order of their numbers here.  */
struct yo_cmd
{
    uint32_t kind, a, b;
    uint32_t words;   /* Where the lists begin.  */
    uint32_t nslots;  /* Slots for a step.  */
    uint32_t nnums;   /* Pairs of a kind and a value.  */
    uint32_t nwork;   /* Words that say how much work lengths add: a factor in
                         parts of 32, the number of lengths, and these.  */
    uint32_t nunits;  /* Pairs of a length and what a unit has of it.  */
    uint32_t nlens;   /* The lengths of a copy.  SIZE is in bits then.  */
    uint32_t npieces; /* Parts of a copy, as an offset, a size, a stride and a
                         count.  */
    int64_t size;     /* The units, for steps.  */
    int64_t work;     /* Nanoseconds of a step on one thread.  */
    int64_t most;     /* The most units that are worth it.  */
};

/* Memory of the arena, and the commands between which it is in use.  SIZE is
   in bits if there are dynamic lengths.  */
struct yo_range
{
    uint64_t size, at;
    uint32_t first, last;
    uint32_t words, nlens;
};

/* A length that the launch computes, as N / DIVISOR * FACTOR + N * KEEP.  */
struct yo_derived
{
    int64_t n, divisor, factor, keep;
};

/* A position that has to stay below a length.  */
struct yo_limit
{
    int64_t last, size;
};

enum yo_part
{
    yo_partargs,
    yo_partlimits,
    yo_partderived,
    yo_partranges,
    yo_partslots,
    yo_partcmds,
    yo_partwords,
    yo_partdata, /* Constants.  */
    yo_partcode, /* Files for the device, one after another.  */
    yo_partends, /* Where each file ends.  */
    yo_numparts
};

struct yo_image
{
    char stamp[40];
    uint64_t sum;    /* The hash of all that follows.  */
    uint64_t size;   /* The bytes of the image.  */
    uint64_t target; /* The hash of what the code needs to run.  */
    uint64_t tmp;    /* The bytes of the arena, with known lengths.  */
    uint32_t ndyn, nflags, nsteps, isopen;

    struct
    {
        uint32_t count, at; /* The bytes from the start, in units of 8.  */
    } parts[yo_numparts];
};

#define yo_get(image, type, part)                                              \
    ((type *)((char *)(image) + (size_t)(image)->parts[part].at * 8))
#define yo_numof(image, part) ((image)->parts[part].count)

/* Return the image in SIZE bytes, or NULL if it is damaged or for others.  */
const yo_image_t *yo_check (yo_ctx_t *c, const void *bytes, size_t size);

/* Give each range a place, and return the bytes of all.  */
uint64_t yo_place (yo_range_t *ranges, uint32_t count);

/* Devices.  */

/* What the compiler has to know.  */
struct yo_target
{
    const char *triple, *cpu, *features;
    bool isgpu;
    bool vectormath;     /* Kernels may call libmvec.  */
    unsigned vectorbits; /* The width of a register, and their number.  */
    unsigned registers;
    unsigned cores;
    size_t l1, l2, l3; /* Only the last one may be 0.  */
    uint64_t hash;     /* Of what code needs to run.  */
};

/* The work items of a group on a GPU.  Only the last group has less.  */
#define yo_groupsize 256

struct yo_devops
{
    void (*close) (yo_dev_t *d);

    /* Memory of the system or the driver.  */
    void *(*alloc) (yo_dev_t *d, size_t size);
    void (*free) (yo_dev_t *d, void *ptr);

    /* Copies and launches take effect in their order.  */
    int (*write) (yo_dev_t *d, void *to, const void *from, size_t size);
    int (*read) (yo_dev_t *d, void *to, const void *from, size_t size);
    int (*copy) (yo_dev_t *d, void *to, const void *from, size_t size);
    int (*fill) (yo_dev_t *d, void *to, uint8_t byte, size_t size);
    int (*sync) (yo_dev_t *d);
    int (*idle) (yo_dev_t *d);
    void *(*queue) (yo_dev_t *d);

    yo_code_t *(*load) (yo_dev_t *d, const yo_image_t *image);
    void (*unload) (yo_dev_t *d, yo_code_t *code);

    /* Run a step.  ARGS are its pointers and then its numbers.  */
    int (*run) (yo_dev_t *d, yo_code_t *code, unsigned step, uint64_t *args,
                unsigned nptrs, unsigned nnums, int64_t units, int64_t work);
};

/* A block of memory that nobody uses.  */
struct yo_block
{
    void *ptr;
    size_t size;
};

struct yo_dev
{
    const yo_devops_t *ops;
    yo_target_t target;
    yo_info_t info;

    /* Drivers and the system take long to give memory, and clear it.  So this
       keeps what is freed, the oldest first.  Blocks below KEEPFROM are not
       kept, and at most KEEPMOST bytes.  */
    yo_block_t *spare;
    uint32_t nspare, capspare;
    size_t keepfrom, keepmost;
    size_t kept, used;
};

yo_dev_t *yo_opencpu (unsigned threads);
yo_dev_t *yo_openrocm (int i);
unsigned yo_countrocm (void);

/* Return SIZE bytes for a buffer, or NULL.  Free them with the same size. */
void *yo_devalloc (yo_dev_t *d, size_t size);
void yo_devfree (yo_dev_t *d, void *ptr, size_t size);

/* Give blocks back until at most SIZE bytes are kept.  */
void yo_devshrink (yo_dev_t *d, size_t size);

/* Link files for a GPU to one, which the caller frees.  */
char *yo_link (const char *chip, unsigned count, const yo_block_t *files,
               size_t *size);

/* Objects.  */

struct yo_buf
{
    yo_ctx_t *c;
    yo_buf_t *prev, *next;
    void *ptr;
    size_t size;
    yo_type_t type;
    int16_t rank;
    bool isown; /* The memory is freed with the buffer.  */
    int64_t dims[];
};

/* A compiled kernel.  Equal kernels share it.  */
struct yo_prog
{
    yo_prog_t *next;
    const yo_image_t *image;
    yo_code_t *code;
    char *data; /* The constants on the device.  */
    uint64_t key[2];
    uint32_t refs;
    bool ismapped; /* The image is a file of the cache.  */
};

/* The commands for one set of lengths.  */
struct yo_plan
{
    uint64_t tmp;
    const yo_cmd_t *cmds;
    const yo_slot_t *slots;
    const int64_t *words;
};

struct yo_fn
{
    yo_ctx_t *c;
    yo_fn_t *prev, *next;
    char *name;
    yo_body_t *body; /* NULL for kernels that were loaded.  */
    yo_prog_t *prog;
    yo_arginfo_t *args; /* In the image, if there is no body.  */
    uint32_t nargs, ndyn;

    /* The last launch: its buffers, the memory of the slots, and the epoch of
       the context.  With dynamic lengths, also what these were, and the plan in
       the same block of memory.  */
    uint64_t epoch;
    yo_buf_t **bufs;
    void **slots;
    int64_t *known;
    yo_plan_t plan;
};

struct yo_ctx
{
    yo_dev_t *dev;
    yo_buf_t *bufs;
    yo_fn_t *fns;
    yo_prog_t *progs;
    yo_ir_t *ir; /* What fn.cc knows, from the first kernel on.  */

    /* Memory for the temporary values of launches, which all kernels share. */
    char *arena;
    size_t arenasize;

    /* This grows when memory goes away that a kernel may have used.  */
    uint64_t epoch;
    bool nocache;
};

/* Free the program of a kernel if nobody else uses it.  */
void yo_progfree (yo_ctx_t *c, yo_prog_t *p);

/* Bring an image to the device, and own it, also after errors.  */
yo_prog_t *yo_proginit (yo_ctx_t *c, const yo_image_t *image, bool ismapped);

/* Return a new function without a body.  */
yo_fn_t *yo_fnnew (yo_ctx_t *c, const char *name);

/* The cache on disk.  A key has 128 bits.  */
const yo_image_t *yo_diskload (yo_ctx_t *c, const uint64_t key[2]);
void yo_disksave (const uint64_t key[2], const yo_image_t *image);

/* Parts in C++.  */

uint64_t yo_hash (const void *bytes, size_t size);
void yo_prune (const char *folder);
bool yo_typeok (yo_ctx_t *c, yo_type_t type);
void yo_bodyfree (yo_fn_t *f);
void yo_irfree (yo_ctx_t *c);

/* Load the files of an image for the processor.  The first load makes JIT. */
yo_code_t *yo_jitload (void **jit, const yo_image_t *image);
void yo_jitunload (void *jit, yo_code_t *code);
void yo_jitfree (void *jit);
char *yo_hostcpu (void);
char *yo_hostfeatures (void);
char *yo_hosttriple (void);

#ifdef __cplusplus
}
#endif

#endif /* YO_CORE_H */
