/* bench.h - Helpers for measurements.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   A program is a list of cases.  Usage:

     bench-Matrix [DEVICE [NAME]]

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

   The competitors are the loops of Loops.cpp, which both compilers translate
   with OpenMP, and OpenBLAS.  All get the same input memory.  Times are the
   best of many, after a first run that warms the memory.

   Variables: BENCH_MS is the time for each competitor and round (12).
   BENCH_FLOPS and BENCH_BYTES are the limits of the GPU in a second, by
   default those of an RX 6600.  */

#ifndef YO_BENCH_BENCH_H
#define YO_BENCH_BENCH_H

#include "Memory.h"
#include "yo/Yo.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace yo;

/* Who computes.  */
enum Competitor
{
    Yo,
    GCC,
    Clang,
    BLAS,
    NumCompetitors
};

/* The device, its context, the text that names must have, and the threads.  */
inline std::string DeviceName = "cpu";
inline std::unique_ptr<Context> Ctx;
inline std::string Filter;
inline int NumThreads;
inline int Failures;

/* The libraries with the loops.  */
inline void *Libraries[NumCompetitors];

inline bool
isGPU ()
{
    return DeviceName != "cpu";
}

[[noreturn]] inline void
die (const std::string &What)
{
    fprintf (stderr, "%s: %s\n", What.c_str (), getLastError ());
    exit (1);
}

/* Return the time in seconds.  */
inline double
now ()
{
    return std::chrono::duration<double> (
               std::chrono::steady_clock::now ().time_since_epoch ())
        .count ();
}

inline double
getSetting (const char *Name, double Default)
{
    const char *Text = getenv (Name);

    return Text && *Text ? atof (Text) : Default;
}

/* Random numbers, which are the same in each run.  */
inline uint64_t
getRandom ()
{
    static uint64_t State = 1;
    uint64_t Z = State += 0x9e3779b97f4a7c15u;
    Z = (Z ^ Z >> 30) * 0xbf58476d1ce4e5b9u;
    Z = (Z ^ Z >> 27) * 0x94d049bb133111ebu;

    return Z ^ Z >> 31;
}

/* Join sizes, such as "16x32"  */
inline std::string
sizes (std::initializer_list<int64_t> Dims)
{
    std::string Text;

    for (int64_t Dim : Dims)
        Text += (Text.empty () ? "" : "x") + std::to_string (Dim);

    return Text;
}

/* The best time of each competitor.  */
struct Times
{
    double Best[NumCompetitors] = { HUGE_VAL, HUGE_VAL, HUGE_VAL, HUGE_VAL };

    double &
    operator[] (int Who)
    {
        return Best[Who];
    }
};

/* An argument of a kernel.  */
struct Argument
{
    ElementType Ty;
    int64_t Count = 1;
    size_t Size = 0;
    bool Written;
    Buffer Ours, Spare;

    /* The memory of the competitors.  */
    void *Theirs = nullptr;

    void
    fill ()
    {
        if (Ty == F32)
        {
            for (int64_t I = 0; I < Count; ++I)
                static_cast<float *> (Theirs)[I]
                    = float (getRandom () >> 40) / 8388608.0f - 1;
        }
        else if (Ty == F64)
        {
            for (int64_t I = 0; I < Count; ++I)
                static_cast<double *> (Theirs)[I]
                    = double (getRandom () >> 11) / 4503599627370496.0 - 1;
        }
        else
        {
            for (size_t I = 0; I < Size / 8; ++I)
                static_cast<uint64_t *> (Theirs)[I] = getRandom ();
        }
    }

    double
    getElement (const void *Memory, int64_t I) const
    {
        return Ty == F32 ? double (static_cast<const float *> (Memory)[I])
                         : static_cast<const double *> (Memory)[I];
    }

    /* Compare what Yo wrote with the result of a competitor.  */
    bool
    isRight (double Tolerance)
    {
        std::vector<char> Have (Size);

        if (!Ours.read (Have.data ()))
            die ("cannot read");

        if (Ty != F32 && Ty != F64)
            return !memcmp (Have.data (), Theirs, Size);

        double Most = 0, Error = 0;

        for (int64_t I = 0; I < Count; ++I)
        {
            double X = getElement (Have.data (), I), Y = getElement (Theirs, I);
            Most = std::fmax (Most, std::fabs (Y));

            if (X != Y)
                Error = std::isnan (X - Y)
                            ? HUGE_VAL
                            : std::fmax (Error, std::fabs (X - Y));
        }

        return Error <= Tolerance * Most;
    }
};

/* What is measured: a kernel, and the loops that do the same.  */
class Case
{
  public:
    Kernel K;

    /* The sizes for the loops.  */
    int64_t N[8] = {};

    /* Operations of one launch, and bytes that it has to move.  Without
       operations, the rate is that of the bytes.  */
    double NumOps = 0, NumBytes = 0;

    /* The largest error, as a part of the largest result.  */
    double Tolerance = 1e-5;

    /* Leave out the plain loops, which take too long.  */
    bool OnlyBLAS = false;

    Case (std::string CaseName, std::string Loop, std::string SizeText)
        : Name (std::move (CaseName)), Loop (std::move (Loop)),
          SizeText (std::move (SizeText))
    {
        if (isWanted ())
            K = Ctx->createKernel ();
    }

    ~Case ()
    {
        for (Argument &A : Args)
        {
            if (isGPU ())
                free (A.Theirs);

            A.Ours.release ();
            A.Spare.release ();
        }
    }

    Case (const Case &) = delete;
    Case &operator= (const Case &) = delete;

    /* Return whether the user wants this case.  */
    bool
    isWanted () const
    {
        return Name.find (Filter) != std::string::npos;
    }

    /* Add an argument that the kernel reads, or one that it writes, too.  */
    Tensor
    in (ElementType Ty, ListRef<int64_t> Dims)
    {
        return addArgument (Ty, Dims, false);
    }

    Tensor
    out (ElementType Ty, ListRef<int64_t> Dims)
    {
        return addArgument (Ty, Dims, true);
    }

    /* Check and measure the kernel, and print its line.  */
    void
    finish ()
    {
        if (!K.compile ())
        {
            printf ("# FAILED: %s %s: %s\n", Name.c_str (), SizeText.c_str (),
                    getLastError ());

            ++Failures;

            return;
        }

        verify ();

        /* Rounds, so that a short disturbance does not hit only one of them. */
        Times Best;

        for (int Round = 0; Round < 2; ++Round)
        {
            for (int Who = Yo; Who < NumCompetitors; ++Who)
            {
                if (Who == Yo || (!isGPU () && getLoop (Who)))
                    Best[Who] = measure (Who, Best[Who]);
            }
        }

        print (Best);
    }

    /* Print the line with the times BEST.  */
    void
    print (Times Best) const
    {
        auto Column = [] (double Seconds)
        {
            if (Seconds < HUGE_VAL)
                printf (" %11.3f", Seconds * 1e6);
            else
                printf (" %11s", "-");
        };

        double Limit = HUGE_VAL;

        if (isGPU ())
            Limit = std::fmax (NumOps / getSetting ("BENCH_FLOPS", 8.9e12),
                               NumBytes / getSetting ("BENCH_BYTES", 224e9));

        double Other = isGPU ()
                           ? Limit
                           : std::min ({ Best[GCC], Best[Clang], Best[BLAS] });

        printf ("%-14s %-13s %3s", Name.c_str (), SizeText.c_str (),
                isGPU () ? "gpu" : std::to_string (NumThreads).c_str ());

        for (double Seconds : Best.Best)
            Column (Seconds);

        Column (Limit);

        if (Other < HUGE_VAL)
            printf (" %6.2f", Other / Best[Yo]);
        else
            printf (" %6s", "-");

        if (NumOps > 0 || NumBytes > 0)
            printf (" %8.2f %s\n",
                    (NumOps > 0 ? NumOps : NumBytes) / Best[Yo] * 1e-9,
                    NumOps > 0 ? "Gop/s" : "GB/s");
        else
            printf (" %8s\n", "-");

        fflush (stdout);
    }

  private:
    std::string Name, Loop, SizeText;
    std::vector<Argument> Args;

    Tensor
    addArgument (ElementType Ty, ListRef<int64_t> Dims, bool Written)
    {
        bool NeedsSpare = Written || isGPU ();
        Argument A;
        A.Ty = Ty;
        A.Written = Written;

        for (int64_t Dim : Dims)
            A.Count *= Dim;

        A.Ours = Ctx->createBuffer (Ty, Dims);

        if (NeedsSpare)
            A.Spare = Ctx->createBuffer (Ty, Dims);

        if (!A.Ours || (NeedsSpare && !A.Spare))
            die ("no memory");

        A.Size = A.Ours.getSize ();

        /* On the processor, all read the same memory.  */
        if (isGPU ())
            A.Theirs = aligned_alloc (64, (A.Size + 63) / 64 * 64);
        else
            A.Theirs = (Written ? A.Spare : A.Ours).getData ();

        if (!A.Theirs)
            die ("no memory");

        A.fill ();

        if (NeedsSpare && !A.Ours.write (A.Theirs))
            die ("cannot write");

        Args.push_back (A);

        return K.addArgument (Ty, Dims);
    }

    /* Return the loops that WHO computes with, or null.  */
    LoopFn *
    getLoop (int Who) const
    {
        if (Loop.empty () || !Libraries[Who] || (OnlyBLAS && Who != BLAS))
            return nullptr;

        std::string Symbol = Loop + (Who == BLAS ? "BLAS" : "");

        return reinterpret_cast<LoopFn *> (
            dlsym (Libraries[Who], Symbol.c_str ()));
    }

    /* Let WHO compute COUNT times, and return the seconds.  */
    double
    spend (int Who, int64_t Count)
    {
        LoopFn *F = Who == Yo ? nullptr : getLoop (Who);
        std::vector<Buffer> Buffers;
        std::vector<AnyPointer> Pointers;

        for (Argument &A : Args)
        {
            Buffers.push_back (A.Ours);
            Pointers.push_back ({ A.Theirs });
        }

        double Start = now ();

        for (int64_t I = 0; I < Count; ++I)
        {
            if (F)
                F (N, Pointers.data ());
            else if (!K.launch ({ Buffers.data (), Buffers.size () }))
                die (Name);
        }

        if (!F && !Ctx->wait ())
            die (Name);

        return now () - Start;
    }

    /* Return the best time of WHO, but not more than BEST.  */
    double
    measure (int Who, double Best)
    {
        double Total = 0, Limit = getSetting ("BENCH_MS", 12) * 1e-3;
        int64_t Count = 1;

        /* The threads of the last competitor may still wait actively.  */
        std::this_thread::sleep_for (std::chrono::milliseconds (4));

        for (int Runs = 0; Runs < 3 || Total < Limit; ++Runs)
        {
            double Seconds = spend (Who, Count);
            Total += Seconds;

            if (Runs)
                Best = std::fmin (Best, Seconds / double (Count));

            /* A sample is much longer than it takes to read the clock.  */
            if (Seconds < 2e-5)
            {
                Count *= 2;
                Runs = 0;
            }

            if (Total > 40 * Limit && Runs)
                break;
        }

        return Best;
    }

    /* Run once with Yo and once with a competitor, and compare.  */
    void
    verify ()
    {
        int Who = getLoop (GCC) ? GCC : BLAS;
        spend (Yo, 1);

        if (!getLoop (Who))
            return;

        spend (Who, 1);

        for (size_t I = 0; I < Args.size (); ++I)
        {
            if (!Args[I].Written || Args[I].isRight (Tolerance))
                continue;

            printf ("# WRONG: %s %s, argument %d\n", Name.c_str (),
                    SizeText.c_str (), int (I));

            ++Failures;
        }
    }
};

inline void
openLibraries ()
{
    Libraries[GCC] = dlopen (YO_BENCH_GCC, RTLD_NOW | RTLD_LOCAL);

    if (!Libraries[GCC])
        printf ("# no loops of GCC\n");

    if (isGPU ())
        return;

    if (NumThreads == 1 || YO_BENCH_CLANG_HAS_THREADS)
        Libraries[Clang] = dlopen (YO_BENCH_CLANG, RTLD_NOW | RTLD_LOCAL);

    auto *HasBLAS = static_cast<bool *> (
        Libraries[GCC] ? dlsym (Libraries[GCC], "HasBLAS") : nullptr);

    Libraries[BLAS] = HasBLAS && *HasBLAS ? Libraries[GCC] : nullptr;
}

/* Run ALL with COUNT threads in a process of its own, as the libraries
   read their settings only once.  Return whether it worked.  */
inline bool
runChild (void (*All) (), int Count)
{
    fflush (stdout);
    pid_t Child = fork ();

    if (Child > 0)
    {
        int Status = 1;

        return waitpid (Child, &Status, 0) == Child && !Status;
    }

    std::string Text = std::to_string (Count);
    setenv ("YO_THREADS", Text.c_str (), 1);
    setenv ("OPENBLAS_NUM_THREADS", Text.c_str (), 1);
    setenv ("OMP_NUM_THREADS", Text.c_str (), 1);

    /* Threads that wait actively for long would disturb the next one.  */
    setenv ("KMP_BLOCKTIME", "1", 1);

    NumThreads = Count;
    Ctx = Context::create (DeviceName.c_str ());

    if (!Ctx)
        die (DeviceName);

    openLibraries ();
    All ();
    Ctx.reset ();
    fflush (stdout);
    _exit (Failures != 0);
}

/* The main function of a program with the cases ALL.  */
inline int
runBenchmarks (int Argc, char **Argv, void (*All) ())
{
    if (Argc > 1)
        DeviceName = Argv[1];

    if (Argc > 2)
        Filter = Argv[2];

    printf ("%-14s %-13s %3s %11s %11s %11s %11s %11s %6s %8s\n", "# case",
            "size", "T", "yo", "gcc", "clang", "blas", "limit", "ratio",
            "rate");

    if (isGPU ())
        return !runChild (All, YO_BENCH_CORES);

    bool Good = runChild (All, 1);

    return !((YO_BENCH_CORES == 1 || runChild (All, YO_BENCH_CORES)) && Good);
}

#endif /* YO_BENCH_BENCH_H */
