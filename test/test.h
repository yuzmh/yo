/* test.h - Helpers for the tests.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A test program is a list of functions.  Each runs in a process and a
   context of its own, so that a crash only ends one of them.  Usage:

     test-op [DEVICE [NAME]]

   With NAME, only the function with this name runs, and in the same process,
   for a debugger.  */

#ifndef TEST_H
#define TEST_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <sys/wait.h>
#include <unistd.h>

#include "num.h"
#include "ops.h"

/* A function of a test program.  TEST names it once.  */
struct test
{
    const char *name;

    void (*run) ();
};

typedef struct test test_t;

/* Name the function F for MAIN.  */
#define TEST(f) { #f, f }

/* The most seconds of one function, before it counts as endless.  */
static constexpr unsigned mostseconds = 300;

/* The device, its context, and the number of failed checks.  */
static const char *device = "cpu";
static yo_ctx_t *ctx;
static int failures;

/* Memory of the function that runs.  */
static void *blocks[4096];
static size_t nblocks;

/* Count and print a failure unless GOOD.  Return GOOD.  */
#define CHECK(x) check (bool (x), #x, __FILE__, __LINE__)

/* The same, for GOOD, with the text WHAT of the condition at LINE of FILE.  */
static inline bool
check (bool good, const char *what, const char *file, int line)
{
    if (!good)
    {
        printf ("%s:%d: failed: %s\n", file, line, what);
        failures++;
    }

    return good;
}

/* Print that this device cannot do WHAT.  */
static inline void
skip (const char *what)
{
    printf ("skipped on %s: %s\n", device, what);
}

/* Return whether the device is a GPU.  */
static inline bool
isgpu ()
{
    return strcmp (device, "cpu");
}

/* Memory that becomes a pointer to any type.  */
struct mem
{
    void *data;

    /* Return the memory as a pointer to T.  */
    template <typename T>
    operator T *() const
    {
        return static_cast<T *> (data);
    }
};

typedef struct mem mem_t;

/* Return SIZE bytes of zeros, which are freed after the function.  */
static inline mem_t
allocate (size_t size)
{
    void *p = calloc (1, size ? size : 1);

    if (!p || nblocks == std::size (blocks))
    {
        printf ("no memory for a test\n");
        exit (1);
    }

    blocks[nblocks++] = p;

    return { p };
}

/* Free the memory that the function took.  */
static inline void
release ()
{
    while (nblocks)
        free (blocks[--nblocks]);
}

/* Random numbers, which are the same in each run.  */
static uint64_t state = 1;

/* Return the next random number.  */
static inline uint64_t
rnd ()
{
    uint64_t z = state += 0x9e3779b97f4a7c15u;

    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9u;
    z = (z ^ z >> 27) * 0x94d049bb133111ebu;

    return z ^ z >> 31;
}

/* Return a number from LOW to HIGH.  */
static inline int64_t
between (int64_t low, int64_t high)
{
    uint64_t n = high - low + 1;

    return low + rnd () % n;
}

/* Return N elements of type T, with small numbers that floats can add and
   multiply without rounding.  */
static inline mem_t
some (yo_type_t t, int64_t n)
{
    mem_t p = allocate (bytes (t, n));

    for (int64_t i = 0; i < n; i++)
    {
        long double x = between (-8, 8);

        save (p, t, i, { wrap (t, rnd ()), x });
    }

    return p;
}

/* Return the number of elements of a tensor with SHAPE.  */
static inline int64_t
product (const dims_t &shape)
{
    int64_t n = 1;

    for (int64_t x : shape)
        n *= x;

    return n;
}

/* Return a new buffer with the elements FROM, or without values for
   nullptr.  */
static inline yo_buf_t *
newbuf (yo_type_t t, const dims_t &shape, const void *from = nullptr)
{
    yo_buf_t *b = bufnew (ctx, t, shape);

    if (!b || (from && !bufput (b, from)))
    {
        printf ("no buffer: %s\n", yo_lasterr ());
        exit (1);
    }

    return b;
}

/* Run K with the buffers, and count a failure if this is not possible.  Return
   whether it worked.  */
#define RUN(k, ...) run (__FILE__, __LINE__, k, { __VA_ARGS__ })

/* The same, at LINE of FILE.  */
static inline bool
run (const char *file, int line, yo_kern_t *k, const bufs_t &all)
{
    if (launch (k, all))
        return true;

    printf ("%s:%d: cannot run: %s\n", file, line, yo_lasterr ());
    failures++;

    return false;
}

/* Compare the N elements HAVE and WANT of type T.  Numbers may differ by
   TOL times their size, or times 1 for smaller ones.  Zero is an exact
   comparison.  */
static inline bool
compare (const char *file, int line, yo_type_t t, int64_t n, const void *have,
         const void *want, double tol)
{
    long long wrong = 0, count = n;

    for (long long i = 0; i < count; i++)
    {
        num_t a = load (have, t, i), b = load (want, t, i);

        if (same (t, a, b, tol))
            continue;

        if (!wrong++)
        {
            printf ("%s:%d: element %lld is ", file, line, i);
            show (t, a);
            printf (", not ");
            show (t, b);
        }
    }

    if (wrong)
    {
        printf ("; %lld of %lld are wrong\n", wrong, count);
        failures++;
    }

    return !wrong;
}

/* Check that the buffer B holds the N elements WANT of type T, exactly or
   with the tolerance TOL.  Return whether it does.  */
#define EXPECT(b, t, n, want) expect (__FILE__, __LINE__, b, t, n, want, 0)
#define NEAR(b, t, n, want, tol) expect (__FILE__, __LINE__, b, t, n, want, tol)

/* The same, at LINE of FILE.  */
static inline bool
expect (const char *file, int line, yo_buf_t *b, yo_type_t t, int64_t n,
        const void *want, double tol)
{
    void *have = malloc (bufsize (b));
    bool good = have && bufsize (b) == bytes (t, n) && bufget (b, have);

    if (good)
    {
        good = compare (file, line, t, n, have, want, tol);
    }
    else
    {
        printf ("%s:%d: cannot read: %s\n", file, line, yo_lasterr ());
        failures++;
    }

    free (have);

    return good;
}

/* Run T in this process, and return whether it failed.  */
static inline bool
runhere (const test_t &t)
{
    failures = 0;
    ctx = yo_open (device);

    if (!ctx)
    {
        printf ("cannot open %s: %s\n", device, yo_lasterr ());

        return true;
    }

    t.run ();
    yo_close (ctx);
    release ();

    return failures;
}

/* Run T in a new process where the system can copy this one, and return
   whether it failed.  */
static inline bool
runalone (const test_t &t)
{
    int status = 0;
    pid_t child = fork ();

    if (!child)
    {
        alarm (mostseconds);
        exit (runhere (t));
    }

    if (child < 0 || waitpid (child, &status, 0) != child)
    {
        perror ("cannot run a test");

        return true;
    }

    if (WIFSIGNALED (status))
        printf ("%s: ended by signal %d\n", t.name, WTERMSIG (status));
    else if (status)
        printf ("%s: failed\n", t.name);

    return status;
}

/* Run the N tests ALL as the arguments ARGV of the program say, and
   return its exit code.  */
static inline int
runall (int argc, char **argv, const test_t *all, size_t n)
{
    const char *only = argc > 2 ? argv[2] : nullptr;
    int wrong = 0, count = 0;

    if (argc > 1)
        device = argv[1];

    /* Nothing is lost in a crash.  */
    setvbuf (stdout, nullptr, _IONBF, 0);

    for (size_t i = 0; i < n; i++)
    {
        if (only && strcmp (only, all[i].name))
            continue;

        wrong += only ? runhere (all[i]) : runalone (all[i]);
        count++;
    }

    if (!count)
        printf ("there is no test %s\n", only);

    if (wrong)
        printf ("%d of %d tests failed\n", wrong, count);

    return wrong || !count;
}

/* The main function of a program with the tests in the arguments.  */
#define MAIN(...)                                                              \
    int main (int argc, char **argv)                                           \
    {                                                                          \
        static const test_t tests[] = { __VA_ARGS__ };                         \
                                                                               \
        return runall (argc, argv, tests, std::size (tests));                  \
    }

#endif /* TEST_H */
