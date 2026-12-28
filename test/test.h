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
#include <memory>
#include <sys/wait.h>
#include <unistd.h>

#include "num.h"
#include "ops.h"

/* A function of a test program.  TEST names it once.  */
struct TestCase
{
    const char *Name;
    void (*Run) ();
};

#define TEST(f) { #f, f }

/* The most seconds of one function, before it counts as endless.  */
static constexpr unsigned MostSeconds = 300;

/* The device, its context, and the number of failed checks.  */
static const char *Device = "cpu";
static std::unique_ptr<ctx> Ctx;
static int Failures;

/* Memory of the function that runs.  */
static void *Blocks[4096];
static size_t NumBlocks;

/* Count and print a failure unless GOOD.  Return GOOD.  */
#define CHECK(x) check (bool (x), #x, __FILE__, __LINE__)

static inline bool
check (bool Good, const char *What, const char *File, int Line)
{
    if (!Good)
    {
        printf ("%s:%d: failed: %s\n", File, Line, What);
        Failures++;
    }

    return Good;
}

/* Print that this device cannot do WHAT.  */
static inline void
skip (const char *What)
{
    printf ("skipped on %s: %s\n", Device, What);
}

static inline bool
isGPU ()
{
    return strcmp (Device, "cpu") != 0;
}

/* Memory that becomes a pointer to any type.  */
struct Memory
{
    void *Data;

    template <typename SizeT>
    operator SizeT *() const
    {
        return static_cast<SizeT *> (Data);
    }
};

/* Return SIZE bytes of zeros, which are freed after the function.  */
static inline Memory
allocate (size_t Size)
{
    void *P = calloc (1, Size ? Size : 1);

    if (!P || NumBlocks == std::size (Blocks))
    {
        printf ("no memory for a test\n");
        exit (1);
    }

    Blocks[NumBlocks++] = P;

    return { P };
}

/* Random numbers, which are the same in each run.  */
static uint64_t State = 1;

static inline uint64_t
getRandom ()
{
    uint64_t Z = State += 0x9e3779b97f4a7c15u;

    Z = (Z ^ Z >> 30) * 0xbf58476d1ce4e5b9u;
    Z = (Z ^ Z >> 27) * 0x94d049bb133111ebu;

    return Z ^ Z >> 31;
}

/* Return a number from LO to HI.  */
static inline int64_t
between (int64_t Lo, int64_t Hi)
{
    return Lo + (int64_t)(getRandom () % (uint64_t)(Hi - Lo + 1));
}

/* Return N elements of type T, with small numbers that floats can add and
   multiply without rounding.  */
static inline Memory
some (yo_type_t T, int64_t N)
{
    Memory P = allocate (bytes (T, N));

    for (int64_t I = 0; I < N; I++)
    {
        int64_t X = between (-8, 8);
        Num V = { wrap (T, getRandom ()), (long double)X };

        save (P, T, I, V);
    }

    return P;
}

static inline int64_t
product (const dims &Shape)
{
    int64_t N = 1;

    for (int64_t X : Shape)
        N *= X;

    return N;
}

/* Return a new buffer with the elements DATA, or without values for
   nullptr.  */
static inline buf
makeBuffer (yo_type_t T, const dims &Shape, const void *Data)
{
    buf B = Ctx->bufnew (T, Shape);

    if (!B || (Data && !B.write (Data)))
    {
        printf ("no buffer: %s\n", yo_error ());
        exit (1);
    }

    return B;
}

/* Run K, and count a failure if this is not possible.  */
#define RUN(k, ...) run (__FILE__, __LINE__, k, { __VA_ARGS__ })

static inline bool
run (const char *File, int Line, fn K, const listof<buf> &B)
{
    if (K.launch (B))
        return true;

    printf ("%s:%d: cannot run: %s\n", File, Line, yo_error ());
    Failures++;

    return false;
}

/* Compare the N elements HAVE and WANT of type T.  Numbers may differ by
   TOL times their size, or times 1 for smaller ones.  Zero is an exact
   comparison.  */
static inline bool
compare (const char *File, int Line, yo_type_t T, int64_t N, const void *Have,
         const void *Want, double Tol)
{
    int64_t Wrong = 0;

    for (int64_t I = 0; I < N; I++)
    {
        Num A = load (Have, T, I), B = load (Want, T, I);

        if (same (T, A, B, Tol))
            continue;

        if (!Wrong++)
        {
            printf ("%s:%d: element %lld is ", File, Line, (long long)I);
            show (T, A);
            printf (", not ");
            show (T, B);
        }
    }

    if (Wrong)
    {
        printf ("; %lld of %lld are wrong\n", (long long)Wrong, (long long)N);
        Failures++;
    }

    return !Wrong;
}

/* Check that the buffer B contains WANT, exactly or with the tolerance
   TOL.  */
#define EXPECT(b, t, n, want) expect (__FILE__, __LINE__, b, t, n, want, 0)
#define NEAR(b, t, n, want, tol) expect (__FILE__, __LINE__, b, t, n, want, tol)

static inline bool
expect (const char *File, int Line, buf B, yo_type_t T, int64_t N,
        const void *Want, double Tol)
{
    void *Have = malloc (B.size ());
    bool Good;

    if (!Have || B.size () != bytes (T, N) || !B.read (Have))
    {
        printf ("%s:%d: cannot read: %s\n", File, Line, yo_error ());
        Failures++;
        free (Have);

        return false;
    }

    Good = compare (File, Line, T, N, Have, Want, Tol);
    free (Have);

    return Good;
}

/* Run T in this process, and return whether it failed.  */
static inline bool
runHere (const TestCase *T)
{
    Failures = 0;
    Ctx = ctx::open (Device);

    if (!Ctx)
    {
        printf ("cannot open %s: %s\n", Device, yo_error ());

        return true;
    }

    T->Run ();
    Ctx.reset ();

    while (NumBlocks)
        free (Blocks[--NumBlocks]);

    return Failures;
}

/* Run T in a new process where the system can copy this one, and return
   whether it failed.  */
static inline bool
runAlone (const TestCase *T)
{
    int Status = 0;
    pid_t Child = fork ();

    if (!Child)
    {
        alarm (MostSeconds);
        exit (runHere (T));
    }

    if (Child < 0 || waitpid (Child, &Status, 0) != Child)
    {
        perror ("cannot run a test");

        return true;
    }

    if (WIFSIGNALED (Status))
        printf ("%s: ended by signal %d\n", T->Name, WTERMSIG (Status));
    else if (Status)
        printf ("%s: failed\n", T->Name);

    return Status;
}

static inline int
runAll (int Argc, char **Argv, const TestCase *All, size_t N)
{
    const char *Only = Argc > 2 ? Argv[2] : nullptr;
    int Wrong = 0, Count = 0;

    if (Argc > 1)
        Device = Argv[1];

    /* Nothing is lost in a crash.  */
    setvbuf (stdout, nullptr, _IONBF, 0);

    for (size_t I = 0; I < N; I++)
    {
        if (Only && strcmp (Only, All[I].Name))
            continue;

        Wrong += Only ? runHere (&All[I]) : runAlone (&All[I]);
        Count++;
    }

    if (!Count)
        printf ("there is no test %s\n", Only);

    if (Wrong)
        printf ("%d of %d tests failed\n", Wrong, Count);

    return Wrong || !Count;
}

/* The main function of a program with the tests in the arguments.  */
#define MAIN(...)                                                              \
    int main (int Argc, char **Argv)                                           \
    {                                                                          \
        static const TestCase Tests[] = { __VA_ARGS__ };                       \
                                                                               \
        return runAll (Argc, Argv, Tests, std::size (Tests));                  \
    }

#endif /* TEST_H */
