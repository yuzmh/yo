/* launch.cc - The cost of a launch and of compilation.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "Bench.h"

/* The best of so many compilations.  */
enum
{
    TRIES = 5
};

/* A kernel, and the same in C.  */
struct Sample
{
    const char *Name;
    Kernel (*Build) (Context *C);
    const char *Code;
};

static Kernel
triad (Context *C)
{
    Kernel K = C->createKernel ();
    Tensor X = K.addArgument (F32, { 4096 });

    Tensor Y = K.addArgument (F32, { 4096 });

    Tensor Z = K.addArgument (F32, { 4096 });

    store (Z, add (X, mul (Y, Y.getFloat (3))));

    return K;
}

static const char TriadCode[]
    = "void f(const float *restrict x, const float *restrict y,\n"
      "       float *restrict z)\n"
      "{\n"
      "    #pragma omp parallel for\n"
      "    for (int i = 0; i < 4096; i++) z[i] = x[i] + 3 * y[i];\n"
      "}\n";

static Kernel
product (Context *C)
{
    Kernel K = C->createKernel ();
    Tensor A = K.addArgument (F32, { 256, 256 });

    Tensor B = K.addArgument (F32, { 256, 256 });

    Tensor R = K.addArgument (F32, { 256, 256 });

    Tensor X = K.createAxis (256), Y = K.createAxis (256),
           Z = K.createAxis (256);

    Tensor P = mul (A (X, Z), B (Z, Y));

    store (R (X, Y), reduce (BinaryOp::Add, P, { Z }));

    return K;
}

static const char ProductCode[]
    = "void f(const float *restrict a, const float *restrict b,\n"
      "       float *restrict c)\n"
      "{\n"
      "    #pragma omp parallel for\n"
      "    for (int i = 0; i < 256; i++) {\n"
      "        for (int j = 0; j < 256; j++) c[i * 256 + j] = 0;\n"
      "        for (int k = 0; k < 256; k++)\n"
      "            for (int j = 0; j < 256; j++)\n"
      "                c[i * 256 + j] += a[i * 256 + k] * b[k * 256 + j];\n"
      "    }\n"
      "}\n";

static const Sample Samples[]
    = { { "triad", triad, TriadCode }, { "product", product, ProductCode } };

static char Folder[256];

/* Open a context, compile S, and return the seconds without the closing.  */
static double
fresh (const Sample *S)
{
    double Start = now ();
    std::unique_ptr<Context> C = Context::create (DeviceName.c_str ());

    if (!C || !S->Build (C.get ()).compile ())
        die (S->Name);

    Start = now () - Start;

    return Start;
}

/* Compile the C code of S with CC, load it, and return the seconds.  */
static double
foreign (const char *Cc, const Sample *S, int Number)
{
    char Src[300], Lib[300], Cmd[900];

    snprintf (Src, sizeof Src, "%s/%s.c", Folder, S->Name);
    snprintf (Lib, sizeof Lib, "%s/%s-%s-%d.so", Folder, Cc, S->Name, Number);
    snprintf (Cmd, sizeof Cmd,
              "%s -O3 -march=native -ffast-math -shared -fPIC %s %s -o %s "
              "2>/dev/null",
              Cc, strcmp (Cc, "gcc") ? "" : "-fopenmp", Src, Lib);

    FILE *F = fopen (Src, "w");

    if (!F || fputs (S->Code, F) < 0 || fclose (F))
        return HUGE_VAL;

    double Start = now ();
    void *L = system (Cmd) ? nullptr : dlopen (Lib, RTLD_NOW);

    return L && dlsym (L, "f") ? now () - Start : HUGE_VAL;
}

/* Measure S without a cache, with files, and with a kernel that the
   context has already.  */
static void
compile (const Sample *S)
{
    Times Cold;
    Times Disk;
    Times Kept;

    if (std::string ("compile").find (Filter) == std::string::npos)
        return;

    setenv ("YO_CACHE", "0", 1);

    for (int I = 0; I < TRIES; I++)
    {
        Cold[Yo] = fmin (Cold[Yo], fresh (S));
        Cold[GCC] = fmin (Cold[GCC], foreign ("gcc", S, I));
        Cold[Clang] = fmin (Cold[Clang], foreign ("clang", S, I));
    }

    setenv ("YO_CACHE", "1", 1);
    fresh (S);

    for (int I = 0; I < 4 * TRIES; I++)
        Disk[Yo] = fmin (Disk[Yo], fresh (S));

    /* The time of building the kernel again is a part of this.  */
    if (!S->Build (Ctx.get ()).compile ())
        die (S->Name);

    for (int I = 0; I < 4 * TRIES; I++)
    {
        double Start = now ();

        if (!S->Build (Ctx.get ()).compile ())
            die (S->Name);

        Kept[Yo] = fmin (Kept[Yo], now () - Start);
    }

    Case ("compile", "", S->Name).print (Cold);
    Case ("compile-disk", "", S->Name).print (Disk);
    Case ("compile-memory", "", S->Name).print (Kept);
}

/* A kernel with so little work that the time is that of the launch.  */
static void
launch (int64_t N)
{
    Case J ("launch", "triad", sizes ({ N }));

    if (!J.isWanted ())
        return;

    Tensor X = J.in (F32, { N }), Y = J.in (F32, { N });

    Tensor Z = J.out (F32, { N });

    store (Z, add (X, mul (Y, Y.getFloat (3))));

    J.N[0] = N;
    J.NumOps = 1;
    J.finish ();
}

static void
all ()
{
    char Cmd[300];

    snprintf (Folder, sizeof Folder, "%s/yo-bench.XXXXXX",
              getenv ("TMPDIR") ? getenv ("TMPDIR") : "/tmp");

    if (!mkdtemp (Folder))
        return perror ("cannot make a folder");

    setenv ("YO_HOME", Folder, 1);

    launch (8);
    launch (32768);

    /* Compilation does not depend on the threads.  */
    for (size_t I = 0; I < std::size (Samples) && NumThreads > 1; I++)
        compile (&Samples[I]);

    snprintf (Cmd, sizeof Cmd, "rm -rf '%s'", Folder);

    if (system (Cmd))
        perror ("cannot remove a folder");
}

int
main (int argc, char **argv)
{
    return runBenchmarks (argc, argv, all);
}
