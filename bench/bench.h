/* Helpers for measurements.
   SPDX-License-Identifier: MIT

   A program is a list of cases.  Usage:

     bench-mat [DEVICE [NAME]]

   With NAME, only cases with this text in their name run.  On the processor,
   all cases run in a process with one thread, and then in one with a thread for
   each core.  Each case prints one line with the columns of HEAD below:

     case, size  what is measured
     T           the number of threads, or "gpu"
     yopi, gcc, clang, blas
                 the microseconds of one launch, or of one call of a competitor.
                 It is "-" if there is none.
     limit       the time that the memory and the arithmetic units of the GPU
                 need at least, if they do nothing else
     ratio       the best competitor, or else the limit, divided by YoPi:
                 above 1, YoPi is faster
     rate        billions of operations or of bytes in a second

   The competitors are the loops of ref/loops.c, which both compilers translate
   with OpenMP, and OpenBLAS.  All get the same input memory.  Times are the best
   of many, after a first run that warms the memory.

   Variables: BENCH_MS is the time for each competitor and round (12).
   BENCH_FLOPS and BENCH_BYTES are the limits of the GPU in a second, by default
   those of an RX 6600.  */

#ifndef BENCH_H
#define BENCH_H

/* POSIX, which -std=c17 leaves out.  */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "yopi.h"

#define COUNT(a) (sizeof(a) / sizeof *(a))

/* A loop of ref/loops.c, with the sizes N and the memory P.  */
typedef void refcode(const int64_t *n, void *const *p);

/* Who computes.  */
enum who { YOPI, GCC, CLANG, BLAS, WHO };

/* An argument of a kernel.  THEIRS is the memory of the competitors.  */
struct mem {
    yo_dtype type;
    int64_t count;
    size_t size;
    bool written;
    yo_buf *ours, *spare;
    void *theirs;
};

/* A case.  */
struct job {
    char name[32], size[32];
    yo_kern *kern;
    int count;
    struct mem mem[12];

    /* The name of the loops of the competitors, and their sizes.  */
    const char *ref;
    int64_t n[8];

    /* Operations of one launch, and bytes that it has to move.  Without
       operations, the rate is that of the bytes.  */
    double ops, bytes;

    /* The largest error, as a part of the largest result.  */
    double tol;

    /* Leave out the plain loops, which take too long.  */
    bool noloops;
};

/* The device, its context, the text that names must have, and the threads.  */
static const char *device = "cpu";
static yo_ctx *ctx;
static const char *filter = "";
static int threads;
static int failures;

/* The libraries with the loops, by enum who.  */
static void *libs[WHO];

#define HEAD                                                                   \
    "# case         size            T        yopi         gcc       clang"     \
    "        blas       limit  ratio     rate\n"

static inline bool isgpu(void)
{
    return strcmp(device, "cpu") != 0;
}

static inline void die(const char *what)
{
    fprintf(stderr, "%s: %s\n", what, yo_error());
    exit(1);
}

/* Return the time in seconds.  */
static inline double now(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);

    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static inline void rest(int ms)
{
    nanosleep(&(struct timespec){0, ms * 1000000L}, NULL);
}

static inline double setting(const char *name, double other)
{
    const char *text = getenv(name);

    return text && *text ? atof(text) : other;
}

/* Random numbers, which are the same in each run.  */
static inline uint64_t rnd(void)
{
    static uint64_t state = 1;
    uint64_t z = state += 0x9e3779b97f4a7c15u;

    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9u;
    z = (z ^ z >> 27) * 0x94d049bb133111ebu;

    return z ^ z >> 31;
}

/* Fill the memory P of M.  Floats lie between -1 and 1, and integers take all
   values.  */
static inline void fill(const struct mem *m, void *p)
{
    float *f = p;
    double *d = p;
    uint64_t *u = p;

    if (m->type == YO_F32)
        for (int64_t i = 0; i < m->count; i++)
            f[i] = (float)(rnd() >> 40) / 8388608.0f - 1;
    else if (m->type == YO_F64)
        for (int64_t i = 0; i < m->count; i++)
            d[i] = (double)(rnd() >> 11) / 4503599627370496.0 - 1;
    else
        for (size_t i = 0; i < m->size / 8; i++)
            u[i] = rnd();
}

/* Begin a case.  The name of its size has a format like printf.  Return false
   if the user does not want it.  */
YO_PRINTF(4, 5)
static inline bool begin(struct job *j, const char *name, const char *ref,
                         const char *size, ...)
{
    va_list args;

    if (!strstr(name, filter))
        return false;

    *j = (struct job){.ref = ref, .kern = yo_newkern(ctx), .tol = 1e-5};
    snprintf(j->name, sizeof j->name, "%s", name);
    va_start(args, size);
    vsnprintf(j->size, sizeof j->size, size, args);
    va_end(args);

    return true;
}

/* Add an argument to the kernel of J, with memory for it.  */
static inline yo_ten *add(struct job *j, bool written, yo_dtype t, int rank,
                          const int64_t *shape)
{
    struct mem *m = &j->mem[j->count++];

    m->type = t;
    m->count = 1;
    m->written = written;
    for (int i = 0; i < rank; i++)
        m->count *= shape[i];

    m->ours = yo_newbuf(ctx, t, rank, shape);
    m->spare = written || isgpu() ? yo_newbuf(ctx, t, rank, shape) : NULL;
    if (!m->ours || ((written || isgpu()) && !m->spare))
        die("no memory");
    m->size = yo_size(m->ours);

    /* On the processor, all read the same memory.  */
    if (isgpu())
        m->theirs = aligned_alloc(64, (m->size + 63) / 64 * 64);
    else
        m->theirs = yo_ptr(written ? m->spare : m->ours);
    if (!m->theirs)
        die("no memory");

    fill(m, m->theirs);
    if ((written || isgpu()) && yo_write(m->ours, m->theirs))
        die("cannot write");

    return yo_arg(j->kern, t, rank, shape);
}

/* Add an argument that the kernel reads, or one that it writes, too.  */
#define IN(j, t, ...) add(j, false, t, YO_SHAPE(__VA_ARGS__))
#define OUT(j, t, ...) add(j, true, t, YO_SHAPE(__VA_ARGS__))

/* Return the loops of J that WHO computes with, or NULL.  */
static inline refcode *codeof(const struct job *j, enum who who)
{
    char name[64];

    if (!j->ref || !libs[who] || (j->noloops && who != BLAS))
        return NULL;
    snprintf(name, sizeof name, "%s%s", j->ref, who == BLAS ? "_blas" : "");

    void *p = dlsym(libs[who], name);
    refcode *f;
    memcpy(&f, &p, sizeof f);

    return f;
}

/* Let WHO compute J for TIMES times, and return the seconds.  */
static inline double spend(struct job *j, enum who who, int64_t times)
{
    refcode *f = who == YOPI ? NULL : codeof(j, who);
    yo_buf *bufs[COUNT(j->mem)];
    void *p[COUNT(j->mem)];

    for (int i = 0; i < j->count; i++) {
        bufs[i] = j->mem[i].ours;
        p[i] = j->mem[i].theirs;
    }

    double start = now();

    for (int64_t i = 0; i < times; i++) {
        if (f)
            f(j->n, p);
        else if (yo_launchn(j->kern, j->count, bufs))
            die(j->name);
    }
    if (!f && yo_wait(ctx))
        die(j->name);

    return now() - start;
}

/* Return the best time of WHO for J, but not more than BEST.  */
static inline double measure(struct job *j, enum who who, double best)
{
    double total = 0, limit = setting("BENCH_MS", 12) * 1e-3;
    int64_t times = 1;

    /* The threads of the last competitor may still wait actively.  */
    rest(4);

    for (int runs = 0; runs < 3 || total < limit; runs++) {
        double t = spend(j, who, times);

        total += t;
        if (runs)
            best = fmin(best, t / (double)times);

        /* A sample is much longer than it takes to read the clock.  */
        if (t < 2e-5)
            times *= 2, runs = 0;
        if (total > 40 * limit && runs)
            break;
    }

    return best;
}

static inline double element(yo_dtype t, const void *p, int64_t i)
{
    return t == YO_F32 ? (double)((const float *)p)[i] : ((const double *)p)[i];
}

/* Compare what YoPi wrote into M with the result of a competitor.  */
static inline bool isright(const struct mem *m, double tol)
{
    void *have = malloc(m->size);
    double most = 0, error = 0;

    if (!have || yo_read(m->ours, have))
        die("cannot read");

    if (m->type != YO_F32 && m->type != YO_F64) {
        error = memcmp(have, m->theirs, m->size) != 0;
    } else {
        for (int64_t i = 0; i < m->count; i++) {
            double x = element(m->type, have, i);
            double y = element(m->type, m->theirs, i);

            most = fmax(most, fabs(y));
            if (x != y)
                error = isnan(x - y) ? HUGE_VAL : fmax(error, fabs(x - y));
        }
        error = error > tol * most;
    }
    free(have);

    return error == 0;
}

/* Run J once with YoPi and once with a competitor, and compare.  */
static inline void verify(struct job *j)
{
    enum who who = codeof(j, GCC) ? GCC : BLAS;

    spend(j, YOPI, 1);
    if (!codeof(j, who))
        return;
    spend(j, who, 1);

    for (int i = 0; i < j->count; i++) {
        if (!j->mem[i].written || isright(&j->mem[i], j->tol))
            continue;
        printf("# WRONG: %s %s, argument %d\n", j->name, j->size, i);
        failures++;
    }
}

static inline void column(double seconds)
{
    if (seconds < HUGE_VAL)
        printf(" %11.3f", seconds * 1e6);
    else
        printf(" %11s", "-");
}

/* Print the line of J with the times T.  */
static inline void show(const struct job *j, const double *t)
{
    double limit = HUGE_VAL, best = HUGE_VAL;
    double most = j->ops > 0 ? j->ops : j->bytes;

    if (isgpu())
        limit = fmax(j->ops / setting("BENCH_FLOPS", 8.9e12),
                     j->bytes / setting("BENCH_BYTES", 224e9));
    for (int who = GCC; who < WHO; who++)
        best = fmin(best, t[who]);
    if (isgpu())
        best = limit;

    char name[8] = "gpu";
    if (!isgpu())
        snprintf(name, sizeof name, "%d", threads);
    printf("%-14s %-13s %3s", j->name, j->size, name);
    for (int who = YOPI; who < WHO; who++)
        column(t[who]);
    column(limit);
    if (best < HUGE_VAL)
        printf(" %6.2f", best / t[YOPI]);
    else
        printf(" %6s", "-");
    if (most > 0)
        printf(" %8.2f %s\n", most / t[YOPI] * 1e-9,
               j->ops > 0 ? "Gop/s" : "GB/s");
    else
        printf(" %8s\n", "-");
    fflush(stdout);
}

static inline void drop(struct job *j)
{
    for (int i = 0; i < j->count; i++) {
        if (isgpu())
            free(j->mem[i].theirs);
        yo_freebuf(j->mem[i].ours);
        yo_freebuf(j->mem[i].spare);
    }
}

/* Check and measure J, and print its line.  */
static inline void finish(struct job *j)
{
    double t[WHO] = {HUGE_VAL, HUGE_VAL, HUGE_VAL, HUGE_VAL};

    if (yo_compile(j->kern)) {
        printf("# FAILED: %s %s: %s\n", j->name, j->size, yo_error());
        failures++;
        drop(j);
        return;
    }
    verify(j);

    /* Rounds, so that a short disturbance does not hit only one of them.  */
    for (int round = 0; round < 2; round++) {
        for (int who = YOPI; who < WHO; who++) {
            if (who == YOPI || (!isgpu() && codeof(j, (enum who)who)))
                t[who] = measure(j, (enum who)who, t[who]);
        }
    }

    show(j, t);
    drop(j);
}

/* Build the loops of ref/loops.c with the compiler CC and the flags MORE, unless
   they are there already.  Return the library, or NULL.  */
static inline void *mklib(const char *cc, const char *more)
{
    char here[512] = "", src[600], lib[600], cmd[2600];
    struct stat s, l;
    void *p = NULL;

    snprintf(src, sizeof src, "%.*sref/loops.c",
             (int)(strrchr(__FILE__, '/') + 1 - __FILE__), __FILE__);
    if (readlink("/proc/self/exe", here, sizeof here - 1) < 0)
        return NULL;
    *strrchr(here, '/') = 0;
    snprintf(lib, sizeof lib, "%s/ref-%s.so", here, cc);

    if (stat(lib, &l) || (!stat(src, &s) && s.st_mtime > l.st_mtime)) {
        snprintf(cmd, sizeof cmd,
                 "%s -std=gnu17 -O3 -march=native -ffast-math -shared -fPIC %s "
                 "-o '%s.%d' %s -lm -ldl && mv '%s.%d' '%s'",
                 cc, src, lib, (int)getpid(), more, lib, (int)getpid(), lib);
        if (system(cmd))
            return NULL;
    }

    if (!(p = dlopen(lib, RTLD_NOW | RTLD_LOCAL)))
        printf("# no loops of %s: %s\n", cc, dlerror());

    return p;
}

/* Clang needs an OpenMP library of its own.  Without one, its loops only use
   one thread, and so are left out for more.  */
static inline void *mkclang(void)
{
    static const char *const more[] = {
        "-fveclib=libmvec -fopenmp -lmvec 2>/dev/null",
        "-fveclib=libmvec -fopenmp=libiomp5 -lmvec "
        "$(for d in /opt/intel/oneapi/compiler/*/lib; do "
        "echo -L$d -Wl,-rpath,$d; done) 2>/dev/null",
        "-fveclib=libmvec -fopenmp-simd -lmvec 2>/dev/null"};

    for (size_t i = 0; i < COUNT(more) - (threads > 1); i++) {
        void *p = mklib("clang", more[i]);
        if (p)
            return p;
    }

    return NULL;
}

static inline void openlibs(void)
{
    libs[GCC] = mklib("gcc", "-fopenmp");
    if (!libs[GCC])
        printf("# no loops of gcc; run this in the folder above bench\n");
    if (isgpu())
        return;
    libs[CLANG] = mkclang();

    int *ready = libs[GCC] ? dlsym(libs[GCC], "blasready") : NULL;
    libs[BLAS] = ready && *ready ? libs[GCC] : NULL;
}

/* Return the number of cores, without those that are only a second thread.  */
static inline int cores(void)
{
    int n = 0;

    for (int i = 0; i < (int)sysconf(_SC_NPROCESSORS_ONLN); i++) {
        char name[128];
        int first = i;

        snprintf(name, sizeof name,
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
                 i);
        FILE *f = fopen(name, "r");
        if (f) {
            if (fscanf(f, "%d", &first) != 1)
                first = i;
            fclose(f);
        }
        n += first == i;
    }

    return n;
}

/* Run ALL with N threads in a process of its own, as the libraries read their
   settings only once.  */
static inline int child(void (*all)(void), int n)
{
    int status = 1;

    fflush(stdout);
    pid_t pid = fork();
    if (pid > 0)
        return waitpid(pid, &status, 0) == pid && !status ? 0 : 1;

    char text[16];
    snprintf(text, sizeof text, "%d", n);
    setenv("YOPI_THREADS", text, 1);
    setenv("OPENBLAS_NUM_THREADS", text, 1);
    setenv("OMP_NUM_THREADS", text, 1);

    /* Threads that wait actively for long would disturb the next one.  */
    setenv("KMP_BLOCKTIME", "1", 1);

    threads = n;
    if (!(ctx = yo_open(device)))
        die(device);
    openlibs();
    all();
    yo_close(ctx);
    fflush(stdout);
    _exit(failures != 0);
}

/* The main function of a program with the cases ALL.  */
static inline int bench(int argc, char **argv, void (*all)(void))
{
    if (argc > 1)
        device = argv[1];
    if (argc > 2)
        filter = argv[2];

    printf(HEAD);
    if (isgpu())
        return child(all, cores());

    int one = child(all, 1);

    return cores() > 1 ? child(all, cores()) | one : one;
}

#endif /* BENCH_H */
