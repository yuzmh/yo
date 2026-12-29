/* bench.h - Helpers for measurements.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A program is a list of cases.  Usage:

     bench-matrix [DEVICE [NAME]]

   With NAME, only cases with this text in their name run.  On the processor,
   all cases run in a process with one thread, and then in one with a thread
   for each core.  Each case prints one line with these columns:

     case, size  what is measured
     T           the number of threads, or "gpu"
     yo, gcc, clang, blas
                 the microseconds of one launch, or of one call of a competitor
     limit       the time that the memory and the arithmetic units of the GPU
                 need at least, if they do nothing else
     ratio       the best competitor, or else the limit, divided by Yo: above 1,
                 Yo is faster
     rate        billions of operations or of bytes in a second

   The competitors are the loops of loops.c, which both compilers translate
   with OpenMP, and OpenBLAS.  All get the same input memory.  Times are the
   best of many, after a first run that warms the memory.

   Variables: BENCH_MS is the time for each competitor and round (12).
   BENCH_FLOPS and BENCH_BYTES are the limits of the GPU in a second, by
   default those of an RX 6600.  */

#ifndef BENCH_H
#define BENCH_H

#include "yo.h"
#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* Who computes.  */
enum who
{
    ours,
    bygcc,
    byclang,
    byblas,
    nwho
};

/* The best time of each in seconds.  */
struct best
{
    double best[nwho];
};

typedef struct best best_t;

/* An argument of a kernel.  */
struct param
{
    yo_type_t type;
    int64_t count;
    size_t size;
    bool written;
    yo_buf_t *buf, *spare;

    /* The memory of the competitors.  */
    void *theirs;
};

typedef struct param param_t;

/* What is measured: a kernel, and the loops that do the same.  */
struct bench
{
    const char *name, *loop;
    char sizes[48];
    yo_kern_t *f;

    /* The sizes for the loops, at first those of the line.  */
    int64_t n[8];

    /* Operations of one launch, and bytes that it has to move.  Without
       operations, the rate is that of the bytes.  */
    double ops, bytes;

    /* The largest error, as a part of the largest result.  */
    double tol;

    /* Leave out the plain loops, which take too long.  */
    bool onlyblas;

    param_t args[9];
    int nargs;
};

typedef struct bench bench_t;

/* A loop of loops.c, with the sizes N and the arguments P.  */
typedef void loop_t (const int64_t *n, void *const *p);

/* The device, its context, the text that names must have, the threads, and
   the libraries with the loops.  */
static const char *device = "cpu", *filter = "";
static yo_ctx_t *ctx;
static int threads, failures;
static void *libs[nwho];

/* Return whether the device is a GPU.  */
static inline bool
isgpu (void)
{
    return strcmp (device, "cpu");
}

/* Print WHAT with the last error, and end the program.  */
static inline void
die (const char *what)
{
    fprintf (stderr, "%s: %s\n", what, yo_lasterr ());
    exit (1);
}

/* Return the time in seconds.  */
static inline double
now (void)
{
    struct timespec t;

    clock_gettime (CLOCK_MONOTONIC, &t);

    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* Return the number in the variable NAME, or ELSE.  */
static inline double
setting (const char *name, double other)
{
    const char *text = getenv (name);

    return text && *text ? atof (text) : other;
}

/* Return random numbers, which are the same in each run.  */
static inline uint64_t
rnd (void)
{
    static uint64_t state = 1;
    uint64_t z = state += 0x9e3779b97f4a7c15u;

    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9u;
    z = (z ^ z >> 27) * 0x94d049bb133111ebu;

    return z ^ z >> 31;
}

/* Return times that nothing has reached yet.  */
static inline best_t
notimes (void)
{
    best_t t;

    for (int who = 0; who < nwho; who++)
        t.best[who] = HUGE_VAL;

    return t;
}

/* Fill the memory of the competitors for A with random numbers.  */
static inline void
fill (const param_t *a)
{
    float *f = a->theirs;
    double *d = a->theirs;
    uint64_t *u = a->theirs;

    if (a->type == yo_f32)
    {
        for (int64_t i = 0; i < a->count; i++)
            f[i] = (rnd () >> 40) / 8388608.0f - 1;
    }
    else if (a->type == yo_f64)
    {
        for (int64_t i = 0; i < a->count; i++)
            d[i] = (rnd () >> 11) / 4503599627370496.0 - 1;
    }
    else
    {
        for (size_t i = 0; i < a->size / 8; i++)
            u[i] = rnd ();
    }
}

/* Return whether what Yo wrote into A is the result of a competitor, with an
   error of at most TOL times the largest number.  */
static inline bool
isright (const param_t *a, double tol)
{
    void *have = malloc (a->size);

    if (!have || yo_bufread (a->buf, 0, have, a->size))
        die ("cannot read");

    bool single = a->type == yo_f32;
    bool good = true;

    if (!single && a->type != yo_f64)
    {
        good = !memcmp (have, a->theirs, a->size);
    }
    else
    {
        const float *f = have, *g = a->theirs;
        const double *d = have, *e = a->theirs;
        double most = 0, error = 0;

        for (int64_t i = 0; i < a->count; i++)
        {
            double x = single ? f[i] : d[i], y = single ? g[i] : e[i];

            most = fmax (most, fabs (y));

            if (x != y)
                error = isnan (x - y) ? HUGE_VAL : fmax (error, fabs (x - y));
        }

        good = error <= tol * most;
    }

    free (have);

    return good;
}

/* Begin the case NAME with the loops LOOP and the sizes DIMS.  Return whether
   the user wants it.  */
static inline bool
beginv (bench_t *c, const char *name, const char *loop, int rank,
        const int64_t *dims)
{
    int at = 0;

    *c = (bench_t){ .name = name, .loop = loop, .tol = 1e-5 };

    if (!strstr (name, filter))
        return false;

    for (int i = 0; i < rank; i++)
    {
        c->n[i] = dims[i];
        at += snprintf (c->sizes + at, sizeof c->sizes - at, "%s%lld",
                        i ? "x" : "", (long long)dims[i]);
    }

    c->f = yo_kernel (ctx, name);

    return true;
}

#define begin(c, name, loop, ...) beginv (c, name, loop, yo_dims (__VA_ARGS__))

/* Add to the case C an argument of TYPE, which the kernel writes if WRITTEN
   is true, and return it.  */
static inline yo_val_t
addv (bench_t *c, yo_type_t type, bool written, int rank, const int64_t *shape)
{
    param_t *a = &c->args[c->nargs++];
    bool needsspare = written || isgpu ();

    *a = (param_t){ .type = type, .count = 1, .written = written };

    for (int i = 0; i < rank; i++)
        a->count *= shape[i];

    a->buf = yo_bufnewv (ctx, type, rank, shape);

    if (needsspare)
        a->spare = yo_bufnewv (ctx, type, rank, shape);

    if (!a->buf || (needsspare && !a->spare))
        die ("no memory");

    a->size = yo_bufsize (a->buf);

    /* On the processor, all read the same memory.  */
    if (isgpu ())
        a->theirs = aligned_alloc (64, (a->size + 63) / 64 * 64);
    else
        a->theirs = yo_bufdata (written ? a->spare : a->buf);

    if (!a->theirs)
        die ("no memory");

    fill (a);

    if (needsspare && yo_bufwrite (a->buf, 0, a->theirs, a->size))
        die ("cannot write");

    return yo_argv (c->f, type, rank, shape);
}

/* Add an argument that the kernel reads, or one that it writes, too.  */
#define in(c, type, ...) addv (c, type, false, yo_dims (__VA_ARGS__))
#define out(c, type, ...) addv (c, type, true, yo_dims (__VA_ARGS__))

/* Return the loops of the case C that WHO computes with, or NULL.  */
static inline loop_t *
findloop (const bench_t *c, int who)
{
    char symbol[64];

    if (!*c->loop || !libs[who] || (c->onlyblas && who != byblas))
        return NULL;

    snprintf (symbol, sizeof symbol, "%s%s", c->loop,
              who == byblas ? "blas" : "");

    return dlsym (libs[who], symbol);
}

/* Let WHO compute the case C COUNT times, and return the seconds.  */
static inline double
spend (const bench_t *c, int who, int64_t count)
{
    loop_t *loop = who == ours ? NULL : findloop (c, who);
    yo_buf_t *bufs[9];
    void *memory[9];

    for (int i = 0; i < c->nargs; i++)
    {
        bufs[i] = c->args[i].buf;
        memory[i] = c->args[i].theirs;
    }

    double start = now ();

    for (int64_t i = 0; i < count; i++)
    {
        if (loop)
            loop (c->n, memory);
        else if (yo_launchv (c->f, c->nargs, bufs))
            die (c->name);
    }

    if (!loop && yo_sync (ctx))
        die (c->name);

    return now () - start;
}

/* Return the best time of WHO, but not more than BEST.  */
static inline double
measure (const bench_t *c, int who, double best)
{
    double total = 0, limit = setting ("BENCH_MS", 12) * 1e-3;
    int64_t count = 1;

    /* The threads of the last competitor may still wait actively.  */
    nanosleep (&(struct timespec){ .tv_nsec = 4000000 }, NULL);

    for (int runs = 0; runs < 3 || total < limit; runs++)
    {
        double seconds = spend (c, who, count);

        total += seconds;

        if (runs)
            best = fmin (best, seconds / count);

        /* A sample is much longer than it takes to read the clock.  */
        if (seconds < 2e-5)
        {
            count *= 2;
            runs = 0;
        }

        if (total > 40 * limit && runs)
            break;
    }

    return best;
}

/* Run once with Yo and once with a competitor, and compare.  */
static inline void
verify (const bench_t *c)
{
    int who = findloop (c, bygcc) ? bygcc : byblas;

    spend (c, ours, 1);

    if (!findloop (c, who))
        return;

    spend (c, who, 1);

    for (int i = 0; i < c->nargs; i++)
    {
        if (!c->args[i].written || isright (&c->args[i], c->tol))
            continue;

        printf ("# WRONG: %s %s, argument %d\n", c->name, c->sizes, i);
        failures++;
    }
}

/* Print the line of the case C with the times T.  */
static inline void
report (const bench_t *c, best_t t)
{
    double limit = HUGE_VAL;
    char count[16] = "gpu";

    if (isgpu ())
        limit = fmax (c->ops / setting ("BENCH_FLOPS", 8.9e12),
                      c->bytes / setting ("BENCH_BYTES", 224e9));
    else
        snprintf (count, sizeof count, "%d", threads);

    double other = isgpu () ? limit
                            : fmin (t.best[bygcc],
                                    fmin (t.best[byclang], t.best[byblas]));

    printf ("%-14s %-13s %3s", c->name, c->sizes, count);

    for (int who = 0; who <= nwho; who++)
    {
        double seconds = who < nwho ? t.best[who] : limit;

        if (seconds < HUGE_VAL)
            printf (" %11.3f", seconds * 1e6);
        else
            printf (" %11s", "-");
    }

    if (other < HUGE_VAL)
        printf (" %6.2f", other / t.best[ours]);
    else
        printf (" %6s", "-");

    double work = c->ops > 0 ? c->ops : c->bytes;

    if (work > 0)
        printf (" %8.2f %s\n", work / t.best[ours] * 1e-9,
                c->ops > 0 ? "Gop/s" : "GB/s");
    else
        printf (" %8s\n", "-");

    fflush (stdout);
}

/* Check and measure the case C, print its line, and free it.  */
static inline void
finish (bench_t *c)
{
    best_t t = notimes ();

    if (yo_compile (c->f))
    {
        printf ("# FAILED: %s %s: %s\n", c->name, c->sizes, yo_lasterr ());
        failures++;
    }
    else
    {
        verify (c);

        /* Rounds, so that a short disturbance does not hit only one of
           them.  */
        for (int round = 0; round < 2; round++)
        {
            for (int who = ours; who < nwho; who++)
            {
                if (who == ours || (!isgpu () && findloop (c, who)))
                    t.best[who] = measure (c, who, t.best[who]);
            }
        }

        report (c, t);
    }

    for (int i = 0; i < c->nargs; i++)
    {
        if (isgpu ())
            free (c->args[i].theirs);

        yo_buffree (c->args[i].buf);
        yo_buffree (c->args[i].spare);
    }

    yo_kfree (c->f);
}

/* Load the libraries with the loops that fit the threads.  */
static inline void
openlibs (void)
{
    libs[bygcc] = dlopen (GCCLOOPS, RTLD_NOW | RTLD_LOCAL);

    if (!libs[bygcc])
        printf ("# no loops of gcc\n");

    if (isgpu ())
        return;

    if (threads == 1 || CLANGTHREADS)
        libs[byclang] = dlopen (CLANGLOOPS, RTLD_NOW | RTLD_LOCAL);

    bool *found = libs[bygcc] ? dlsym (libs[bygcc], "hasblas") : NULL;

    libs[byblas] = found && *found ? libs[bygcc] : NULL;
}

/* Run ALL with COUNT threads in a process of its own, as the libraries read
   their settings only once.  Return whether it worked.  */
static inline bool
runchild (void (*all) (void), int count)
{
    char text[16];

    fflush (stdout);

    pid_t child = fork ();

    if (child > 0)
    {
        int status = 1;

        return waitpid (child, &status, 0) == child && !status;
    }

    snprintf (text, sizeof text, "%d", count);
    setenv ("YO_THREADS", text, 1);
    setenv ("OPENBLAS_NUM_THREADS", text, 1);
    setenv ("OMP_NUM_THREADS", text, 1);

    /* Threads that wait actively for long would disturb the next one.  */
    setenv ("KMP_BLOCKTIME", "1", 1);

    threads = count;
    ctx = yo_open (device);

    if (!ctx)
        die (device);

    openlibs ();
    all ();
    yo_close (ctx);
    fflush (stdout);
    _exit (failures != 0);
}

/* The main function of a program with the cases ALL.  */
static inline int
runbench (int argc, char **argv, void (*all) (void))
{
    if (argc > 1)
        device = argv[1];

    if (argc > 2)
        filter = argv[2];

    printf ("%-14s %-13s %3s %11s %11s %11s %11s %11s %6s %8s\n", "# case",
            "size", "T", "yo", "gcc", "clang", "blas", "limit", "ratio",
            "rate");

    if (isgpu ())
        return !runchild (all, CORES);

    bool good = runchild (all, 1);

    return !((CORES == 1 || runchild (all, CORES)) && good);
}

#endif /* BENCH_H */
