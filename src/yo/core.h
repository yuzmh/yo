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
     gpu.c    GPUs, with the functions of a driver
     rocm.c   what is special for those of AMD
     cuda.c   what is special for those of NVIDIA

   These need LLVM or MLIR:

     kern.cc    builds kernels
     comp.cc  runs the passes of the compiler
     jit.cc   loads code for the processor

   A compiled kernel is one block of bytes, the image.  It has all that a
   launch needs, without pointers.  So to save a kernel is to write its image,
   and to load it is to read or map it.  */

#ifndef YO_CORE_H
#define YO_CORE_H

#include "yo.h"
#include <inttypes.h>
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
typedef union yo_word yo_word_t;
typedef struct yo_target yo_target_t;
typedef struct yo_code yo_code_t;
typedef struct yo_ir yo_ir_t;
typedef struct yo_dev yo_dev_t;
typedef struct yo_devops yo_devops_t;
typedef struct yo_block yo_block_t;
typedef struct yo_prog yo_prog_t;
typedef struct yo_body yo_body_t;

#define yo_cold __attribute__ ((cold, noinline))

/* The alignment of memory, which kernels rely on.  */
#define yo_align 64

/* Loads wait for stores at the same place of another page.  So blocks from the
   first size on, which would all begin with a page, are moved apart by the
   second.  */
#define yo_large (1 << 20)
#define yo_apart 576

/* Return the smallest multiple of TO that is not below N.  */
static inline size_t
yo_roundup (size_t n, size_t to)
{
    return (n + to - 1) / to * to;
}

/* Errors.  */

/* Set the text of yo_lasterr, and return -1.  */
int yo_fail (const char *format, ...) yo_cold
    __attribute__ ((format (printf, 1, 2)));
/* The same with a list of arguments.  */
int yo_failv (const char *format, va_list args) yo_cold;

/* The same as a pointer.  */
#define yo_none(...) (yo_fail (__VA_ARGS__), NULL)

/* Return whether an environment variable is set to anything but "0".  */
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
#define yo_dynstep (INT64_C (1) << 40)
#define yo_dynbase (-(INT64_C (1) << 62))
#define yo_maxdyn 1024

/* Return dynamic length number I.  */
static inline int64_t
yo_dynsize (int i)
{
    return yo_dynbase + i * yo_dynstep;
}

/* Return the number of the dynamic length in N.  */
static inline int
yo_dynindex (int64_t n)
{
    return (n - yo_dynbase + yo_dynstep / 2) / yo_dynstep;
}

/* Return the constant that N adds to its dynamic length.  */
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

/* Return the number of cores that this process may use, or what YO_THREADS
   says.  */
unsigned yo_numcores (void);

/* Return the bytes of the cache LEVEL, from 1 to 3, or 0 if this is not
   known.  */
size_t yo_cachesize (int level);

/* Return the bytes of the memory of this computer.  */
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
    int16_t rank, isout;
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

typedef enum yo_part yo_part_t;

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

#define yo_numof(image, part) ((image)->parts[part].count)

/* Return where a part begins.  */
const void *yo_get (const yo_image_t *image, yo_part_t part);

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

/* Loaded code, and its steps: a function, or what a GPU has instead.  */
struct yo_code
{
    void *library;

    union
    {
        yo_step_t run;
        void *kernel;
    } steps[];
};

/* What a step gets: pointers, and then numbers.  */
union yo_word
{
    void *ptr;
    int64_t num;
};

struct yo_devops
{
    void (*close) (yo_dev_t *d);

    /* Memory of the system or the driver.  */
    void *(*newmem) (yo_dev_t *d, size_t size);
    void (*freemem) (yo_dev_t *d, void *ptr, size_t size);

    /* Copies and launches take effect in their order.  */
    int (*write) (yo_dev_t *d, void *to, const void *from, size_t size);
    int (*read) (yo_dev_t *d, void *to, const void *from, size_t size);
    int (*copy) (yo_dev_t *d, void *to, const void *from, size_t size);
    int (*fill) (yo_dev_t *d, void *to, uint8_t byte, size_t size);
    int (*sync) (yo_dev_t *d);

    /* These are NULL if launches have finished when they return.  */
    int (*idle) (yo_dev_t *d);
    void *(*queue) (yo_dev_t *d);

    yo_code_t *(*newcode) (yo_dev_t *d, const yo_image_t *image);
    void (*freecode) (yo_dev_t *d, yo_code_t *code);

    /* Run the step of C, whose pointers and numbers are ARGS.  */
    int (*run) (yo_dev_t *d, yo_code_t *code, const yo_cmd_t *c,
                yo_word_t *args);

    /* Make one file for newcode of the COUNT files of the compiler, each with a
       zero behind it.  Return its SIZE bytes, which the caller frees, or NULL
       after an error.  Processors take them as they are, so this is NULL.  */
    char *(*link) (yo_dev_t *d, int count, const yo_block_t *files,
                   size_t *size);
};

/* A block of memory, or a file in memory.  */
struct yo_block
{
    void *ptr;
    size_t size;
};

struct yo_dev
{
    const yo_devops_t *ops;
    void *driver; /* What only the functions in OPS know.  */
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

/* Open the processor for at most THREADS threads, or for one on each core if it
   is 0.  Return NULL after an error.  */
yo_dev_t *yo_opencpu (unsigned threads);

/* Open GPU number I of AMD or NVIDIA, or return NULL after an error.  */
yo_dev_t *yo_openrocm (int i);
yo_dev_t *yo_opencuda (int i);

/* Return the number of these GPUs, or 0 if the driver does not work.  */
int yo_countrocm (void);
int yo_countcuda (void);

/* Return SIZE bytes of D, or NULL.  */
void *yo_devnew (yo_dev_t *d, size_t size);

/* Free PTR, which yo_devnew returned for the same SIZE, or keep it for
   later.  */
void yo_devfree (yo_dev_t *d, void *ptr, size_t size);

/* Give blocks of D back until it keeps at most SIZE bytes.  */
void yo_devshrink (yo_dev_t *d, size_t size);

/* Objects.  */

struct yo_buf
{
    yo_ctx_t *c;
    yo_buf_t *prev, *next;
    char *ptr;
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
    yo_image_t *image;
    yo_code_t *code;
    char *data; /* The constants on the device.  */
    uint64_t key[2];
    uint32_t refs;
    bool ismapped; /* The image is a file of the cache.  */
};

struct yo_kern
{
    yo_ctx_t *c;
    yo_kern_t *prev, *next;
    yo_body_t *body; /* NULL for kernels that were loaded.  */
    yo_prog_t *prog;
    const yo_arginfo_t *args; /* In the image, or in the body.  */
    int nargs, ndyn;

    /* The last launch: its buffers, the memory of the slots, the dynamic
       lengths, and the epoch of the context.  All lists are in the block of
       memory BUFS, but the commands are in the image if all lengths are
       known.  */
    uint64_t epoch;
    yo_buf_t **bufs;
    void **ptrs;
    int64_t *known;
    const yo_cmd_t *cmds;
    const yo_slot_t *slots;
    const int64_t *words;
    size_t tmp;

    char name[];
};

struct yo_ctx
{
    yo_dev_t *dev;
    yo_buf_t *bufs;
    yo_kern_t *kerns;
    yo_prog_t *progs;
    yo_ir_t *ir; /* What kern.cc knows, from the first kernel on.  */

    /* Memory for the temporary values of launches, which all kernels share.  */
    char *arena;
    size_t arenasize;

    /* This grows when memory goes away that a kernel may have used.  */
    uint64_t epoch;
    bool nocache;
    bool istimed; /* Print how long each step takes.  */
};

/* Bring IMAGE to the device of C.  It belongs to the new program then, also if
   this fails and returns NULL.  ISMAPPED tells that it is a file in memory.  */
yo_prog_t *yo_prognew (yo_ctx_t *c, yo_image_t *image, bool ismapped);

/* Free the program P of a kernel if no other kernel uses it.  */
void yo_progfree (yo_ctx_t *c, yo_prog_t *p);

/* Return a new function without a body, or NULL.  NAME may be NULL.  */
yo_kern_t *yo_knew (yo_ctx_t *c, const char *name);

/* Return the image for KEY from the cache on disk, or NULL if there is none
   that C can use.  A key has 128 bits.  */
yo_image_t *yo_diskload (yo_ctx_t *c, const uint64_t key[2]);

/* Write IMAGE to the cache on disk, if this is possible.  */
void yo_disksave (const uint64_t key[2], const yo_image_t *image);

/* Parts in C++.  */

/* Return a hash of SIZE bytes.  */
uint64_t yo_hash (const void *bytes, size_t size);

/* Remove old files from the cache in FOLDER.  */
void yo_prune (const char *folder);

/* Return whether kernels can compute with TYPE.  */
bool yo_typeok (yo_ctx_t *c, yo_type_t type);

/* Free the body of F.  */
void yo_bodyfree (yo_kern_t *f);

/* Free the state of MLIR of C, after all bodies.  */
void yo_irfree (yo_ctx_t *c);

/* Tell T what LLVM knows about this processor.  */
void yo_describecpu (yo_target_t *t);

/* Start the parts of LLVM that all devices need.  Any thread may call this, and
   only the first call does something.  */
void yo_startllvm (void);

/* Load the code of IMAGE for the processor D, or return NULL after an error.
   The first call makes the loader, which is the driver of D.  */
yo_code_t *yo_jitcode (yo_dev_t *d, const yo_image_t *image);

/* Unload CODE.  */
void yo_jitcodefree (yo_dev_t *d, yo_code_t *code);

/* Free the processor D and its loader.  */
void yo_jitclose (yo_dev_t *d);

#ifdef __cplusplus
}
#endif

#endif /* YO_CORE_H */
