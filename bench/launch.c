/* launch.c - The cost of a launch and of compilation.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "bench.h"

/* The best of so many compilations.  */
enum
{
    tries = 5
};

/* A kernel that BUILD makes, and the same in the language C.  */
struct sample
{
    const char *name;

    yo_kern_t *(*build) (yo_ctx_t *c);
    const char *code;
};

typedef struct sample sample_t;

/* Return the kernel z = x + 3 y.  */
static yo_kern_t *
triad (yo_ctx_t *c)
{
    yo_kern_t *f = yo_kernel (c, "triad");
    yo_val_t x = yo_arg (f, yo_f32, 4096);
    yo_val_t y = yo_arg (f, yo_f32, 4096);
    yo_val_t z = yo_arg (f, yo_f32, 4096);

    yo_store (f, z, yo_add (f, x, yo_mul (f, y, yo_num (f, y, 3))));

    return f;
}

/* Return the kernel of a matrix product.  */
static yo_kern_t *
product (yo_ctx_t *c)
{
    yo_kern_t *f = yo_kernel (c, "product");
    yo_val_t a = yo_arg (f, yo_f32, 256, 256);
    yo_val_t b = yo_arg (f, yo_f32, 256, 256);
    yo_val_t r = yo_arg (f, yo_f32, 256, 256);
    yo_val_t i = yo_axis (f, 256), j = yo_axis (f, 256);
    yo_val_t k = yo_axis (f, 256);
    yo_val_t p = yo_mul (f, yo_load (f, a, i, k), yo_load (f, b, k, j));

    yo_store (f, r, yo_sum (f, p, k), i, j);

    return f;
}

static const sample_t samples[]
    = { { "triad", triad,
          "void f(const float *restrict x, const float *restrict y,\n"
          "       float *restrict z)\n"
          "{\n"
          "    #pragma omp parallel for\n"
          "    for (int i = 0; i < 4096; i++) z[i] = x[i] + 3 * y[i];\n"
          "}\n" },
        { "product", product,
          "void f(const float *restrict a, const float *restrict b,\n"
          "       float *restrict c)\n"
          "{\n"
          "    #pragma omp parallel for\n"
          "    for (int i = 0; i < 256; i++) {\n"
          "        for (int j = 0; j < 256; j++) c[i * 256 + j] = 0;\n"
          "        for (int k = 0; k < 256; k++)\n"
          "            for (int j = 0; j < 256; j++)\n"
          "                c[i * 256 + j] += a[i * 256 + k] * b[k * 256 + j];\n"
          "    }\n"
          "}\n" } };

/* The folder for the files of the compilers and of Yo.  */
static char folder[256];

/* Compile S in a new context, and return the seconds without those of opening
   and closing it.  */
static double
fresh (const sample_t *s)
{
    yo_ctx_t *c = yo_open (device);
    double start = now ();

    if (!c || yo_compile (s->build (c)))
        die (s->name);

    double seconds = now () - start;

    yo_close (c);

    return seconds;
}

/* Measure how long it takes to open a context.  The first one of a process
   takes longer, and is not measured.  */
static void
opening (void)
{
    bench_t c = { .name = "open", .loop = "" };
    best_t t = notimes ();

    if (!strstr ("open", filter))
        return;

    for (int i = 0; i < 4 * tries; i++)
    {
        double start = now ();
        yo_ctx_t *new = yo_open (device);

        if (!new)
            die ("open");

        t.best[ours] = fmin (t.best[ours], now () - start);
        yo_close (new);
    }

    report (&c, t);
}

/* Compile the C code of S with CC, load it, and return the seconds.  NUMBER
   makes the name of the library new.  */
static double
foreign (const char *cc, const sample_t *s, int number)
{
    char src[300], lib[300], command[900];

    snprintf (src, sizeof src, "%s/%s.c", folder, s->name);
    snprintf (lib, sizeof lib, "%s/%s-%s-%d.so", folder, cc, s->name, number);
    snprintf (command, sizeof command,
              "%s -O3 -march=native -ffast-math -shared -fPIC %s %s -o %s "
              "2>/dev/null",
              cc, strcmp (cc, "gcc") ? "" : "-fopenmp", src, lib);

    FILE *stream = fopen (src, "w");

    if (!stream || fputs (s->code, stream) < 0 || fclose (stream))
        return HUGE_VAL;

    double start = now ();
    void *l = system (command) ? NULL : dlopen (lib, RTLD_NOW);

    return l && dlsym (l, "f") ? now () - start : HUGE_VAL;
}

/* Print the line NAME of the sample S with the times T.  */
static void
line (const char *name, const sample_t *s, best_t t)
{
    bench_t c = { .name = name, .loop = "" };

    snprintf (c.sizes, sizeof c.sizes, "%s", s->name);
    report (&c, t);
}

/* Measure S without a cache, with files, and with a kernel that the context
   has already.  */
static void
compile (const sample_t *s)
{
    best_t cold = notimes (), disk = notimes (), kept = notimes ();

    if (!strstr ("compile", filter))
        return;

    setenv ("YO_CACHE", "0", 1);

    for (int i = 0; i < tries; i++)
    {
        cold.best[ours] = fmin (cold.best[ours], fresh (s));
        cold.best[bygcc] = fmin (cold.best[bygcc], foreign ("gcc", s, i));
        cold.best[byclang] = fmin (cold.best[byclang], foreign ("clang", s, i));
    }

    setenv ("YO_CACHE", "1", 1);
    fresh (s);

    for (int i = 0; i < 4 * tries; i++)
        disk.best[ours] = fmin (disk.best[ours], fresh (s));

    /* The time of building the kernel again is a part of this.  */
    if (yo_compile (s->build (ctx)))
        die (s->name);

    for (int i = 0; i < 4 * tries; i++)
    {
        double start = now ();

        if (yo_compile (s->build (ctx)))
            die (s->name);

        kept.best[ours] = fmin (kept.best[ours], now () - start);
    }

    line ("compile", s, cold);
    line ("compile-disk", s, disk);
    line ("compile-memory", s, kept);
}

/* A kernel with so little work that the time is that of the launch.  */
static void
launch (int64_t n)
{
    bench_t c;

    if (!begin (&c, "launch", "triad", n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, n), y = in (&c, yo_f32, n);
    yo_val_t z = out (&c, yo_f32, n);

    yo_store (f, z, yo_add (f, x, yo_mul (f, y, yo_num (f, y, 3))));
    c.ops = 1;
    finish (&c);
}

/* All cases of this program.  */
static void
all (void)
{
    char command[300];
    const char *tmp = getenv ("TMPDIR");

    snprintf (folder, sizeof folder, "%s/yo-bench.XXXXXX", tmp ? tmp : "/tmp");

    if (!mkdtemp (folder))
    {
        perror ("cannot make a folder");

        return;
    }

    setenv ("YO_HOME", folder, 1);

    launch (8);
    launch (32768);

    /* Compilation does not depend on the threads.  */
    if (threads > 1)
    {
        opening ();
        compile (&samples[0]);
        compile (&samples[1]);
    }

    snprintf (command, sizeof command, "rm -rf '%s'", folder);

    if (system (command))
        perror ("cannot remove a folder");
}

/* Run the cases as the arguments say.  */
int
main (int argc, char **argv)
{
    return runbench (argc, argv, all);
}
