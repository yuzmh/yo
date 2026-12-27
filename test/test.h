/* Helpers for tests.
   SPDX-License-Identifier: MIT

   A test program is a list of functions.  Each runs in a process and a context
   of its own, so that a crash only ends one of them.  Usage:

     test-op [DEVICE [NAME]]

   With NAME, only the function with this name runs, and in the same process,
   for a debugger.  */

#ifndef TEST_H
#define TEST_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sys/wait.h>
#include <unistd.h>

#include "num.h"
#include "yopi/Yopi.h"

/* A function of a test program.  TEST names it once.  */
struct test {
    const char *name;
    void (*run)(void);
};

#define TEST(f) {#f, f}

/* The most seconds of one function, before it counts as endless.  */
#define MOSTTIME 300

/* The device, its context, and the number of failed checks.  */
static const char *device = "cpu";
static std::unique_ptr<Context> ctx;
static int failures;

/* Memory of the function that runs.  */
static void *blocks[4096];
static size_t blockcount;

/* Count and print a failure unless GOOD.  Return GOOD.  */
#define CHECK(x) check(bool(x), #x, __FILE__, __LINE__)

static inline bool check(bool good, const char *what, const char *file,
                         int line)
{
    if (!good) {
        printf("%s:%d: failed: %s\n", file, line, what);
        failures++;
    }

    return good;
}

/* Print that this device cannot do WHAT.  */
static inline void skip(const char *what)
{
    printf("skipped on %s: %s\n", device, what);
}

static inline bool isgpu(void)
{
    return strcmp(device, "cpu") != 0;
}

/* Memory that becomes a pointer to any type.  */
struct memory {
    void *data;

    template <typename T> operator T *() const
    {
        return static_cast<T *>(data);
    }
};

/* Return SIZE bytes of zeros, which are freed after the function.  */
static inline memory mem(size_t size)
{
    void *p = calloc(1, size ? size : 1);

    if (!p || blockcount == std::size(blocks)) {
        printf("no memory for a test\n");
        exit(1);
    }

    blocks[blockcount++] = p;
    return {p};
}

/* Random numbers, which are the same in each run.  */
static uint64_t state = 1;

static inline uint64_t rnd(void)
{
    uint64_t z = state += 0x9e3779b97f4a7c15u;

    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9u;
    z = (z ^ z >> 27) * 0x94d049bb133111ebu;

    return z ^ z >> 31;
}

/* Return a number from LO to HI.  */
static inline int64_t between(int64_t lo, int64_t hi)
{
    return lo + (int64_t)(rnd() % (uint64_t)(hi - lo + 1));
}

/* Return N elements of type T, with small numbers that floats can add and
   multiply without rounding.  */
static inline memory some(ElementType t, int64_t n)
{
    memory p = mem(bytes(t, n));

    for (int64_t i = 0; i < n; i++) {
        int64_t x = between(-8, 8);
        num v = {wrap(t, rnd()), (long double)x};

        save(p, t, i, v);
    }

    return p;
}

static inline int64_t product(ListRef<int64_t> shape)
{
    int64_t n = 1;

    for (int64_t x : shape)
        n *= x;

    return n;
}

/* Return a new buffer with the elements DATA, or without values for nullptr.  */
static inline Buffer mkbuf(ElementType t, ListRef<int64_t> shape,
                           const void *data)
{
    Buffer b = ctx->createBuffer(t, shape);

    if (!b || (data && !b.write(data))) {
        printf("no buffer: %s\n", getLastError());
        exit(1);
    }

    return b;
}

/* Run K, and count a failure if this is not possible.  */
#define RUN(k, ...) run(__FILE__, __LINE__, k, {__VA_ARGS__})

static inline bool run(const char *file, int line, Kernel k,
                       ListRef<Buffer> b)
{
    if (k.launch(b))
        return true;

    printf("%s:%d: cannot run: %s\n", file, line, getLastError());
    failures++;

    return false;
}

/* Compare the N elements HAVE and WANT of type T.  Numbers may differ by TOL
   times their size, or times 1 for smaller ones.  Zero is an exact
   comparison.  */
static inline bool compare(const char *file, int line, ElementType t, int64_t n,
                           const void *have, const void *want, double tol)
{
    int64_t wrong = 0;

    for (int64_t i = 0; i < n; i++) {
        num a = load(have, t, i), b = load(want, t, i);

        if (same(t, a, b, tol))
            continue;
        if (!wrong++) {
            printf("%s:%d: element %lld is ", file, line, (long long)i);
            show(t, a);
            printf(", not ");
            show(t, b);
        }
    }

    if (wrong) {
        printf("; %lld of %lld are wrong\n", (long long)wrong, (long long)n);
        failures++;
    }

    return !wrong;
}

/* Check that the buffer B contains WANT, exactly or with the tolerance TOL.  */
#define EXPECT(b, t, n, want) expect(__FILE__, __LINE__, b, t, n, want, 0)
#define NEAR(b, t, n, want, tol) expect(__FILE__, __LINE__, b, t, n, want, tol)

static inline bool expect(const char *file, int line, Buffer b, ElementType t,
                          int64_t n, const void *want, double tol)
{
    void *have = malloc(b.getSize());
    bool good;

    if (!have || b.getSize() != bytes(t, n) || !b.read(have)) {
        printf("%s:%d: cannot read: %s\n", file, line, getLastError());
        failures++;
        free(have);
        return false;
    }

    good = compare(file, line, t, n, have, want, tol);
    free(have);

    return good;
}

/* Run T in this process, and return whether it failed.  */
static inline bool runhere(const struct test *t)
{
    failures = 0;
    ctx = Context::create(device);

    if (!ctx) {
        printf("cannot open %s: %s\n", device, getLastError());
        return true;
    }

    t->run();
    ctx.reset();

    while (blockcount)
        free(blocks[--blockcount]);

    return failures;
}

/* Run T in a new process, and return whether it failed.  */
static inline bool runaway(const struct test *t)
{
    int status = 0;
    pid_t child = fork();

    if (!child) {
        alarm(MOSTTIME);
        exit(runhere(t));
    }

    if (child < 0 || waitpid(child, &status, 0) != child) {
        perror("cannot run a test");
        return true;
    }

    if (WIFSIGNALED(status))
        printf("%s: ended by signal %d\n", t->name, WTERMSIG(status));
    else if (status)
        printf("%s: failed\n", t->name);

    return status;
}

static inline int runall(int argc, char **argv, const struct test *all,
                         size_t n)
{
    const char *only = argc > 2 ? argv[2] : nullptr;
    int wrong = 0, count = 0;

    if (argc > 1)
        device = argv[1];

    /* Nothing is lost in a crash.  */
    setvbuf(stdout, nullptr, _IONBF, 0);

    for (size_t i = 0; i < n; i++) {
        if (only && strcmp(only, all[i].name))
            continue;
        wrong += only ? runhere(&all[i]) : runaway(&all[i]);
        count++;
    }

    if (!count)
        printf("there is no test %s\n", only);
    if (wrong)
        printf("%d of %d tests failed\n", wrong, count);

    return wrong || !count;
}

/* The main function of a program with the tests in the arguments.  */
#define MAIN(...)                                                              \
    int main(int argc, char **argv)                                            \
    {                                                                          \
        static const struct test all[] = {__VA_ARGS__};                        \
                                                                               \
        return runall(argc, argv, all, std::size(all));                            \
    }

#endif /* TEST_H */
