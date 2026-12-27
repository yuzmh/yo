/* What a launch costs, and what compilation costs.
   SPDX-License-Identifier: MIT

   The competitors of the compilation are GCC and Clang, which translate the
   same loops into a library that is then loaded.  */

#include "bench.h"

/* The best of so many compilations.  */
enum { TRIES = 5 };

/* A kernel, and the same in C.  */
struct sample {
    const char *name;
    yo_kern *(*build)(yo_ctx *c);
    const char *code;
};

static yo_kern *triad(yo_ctx *c)
{
    yo_kern *k = yo_newkern(c);
    yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(4096));
    yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(4096));
    yo_ten *z = yo_arg(k, YO_F32, YO_SHAPE(4096));

    yo_store(z, yo_add(x, yo_mul(y, yo_float(y, 3))));

    return k;
}

static const char triadcode[] =
    "void f(const float *restrict x, const float *restrict y,\n"
    "       float *restrict z)\n"
    "{\n"
    "    #pragma omp parallel for\n"
    "    for (int i = 0; i < 4096; i++) z[i] = x[i] + 3 * y[i];\n"
    "}\n";

static yo_kern *product(yo_ctx *c)
{
    yo_kern *k = yo_newkern(c);
    yo_ten *a = yo_arg(k, YO_F32, YO_SHAPE(256, 256));
    yo_ten *b = yo_arg(k, YO_F32, YO_SHAPE(256, 256));
    yo_ten *r = yo_arg(k, YO_F32, YO_SHAPE(256, 256));
    yo_ten *x = yo_axis(k, 256), *y = yo_axis(k, 256), *z = yo_axis(k, 256);
    yo_ten *p = yo_mul(yo_at(a, x, z), yo_at(b, z, y));

    yo_store(yo_at(r, x, y), yo_reduce(YO_ADD, p, z));

    return k;
}

static const char productcode[] =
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
    "}\n";

static const struct sample samples[] = {{"triad", triad, triadcode},
                                        {"product", product, productcode}};

static char folder[256];

/* Open a context, compile S, and return the seconds without the closing.  */
static double fresh(const struct sample *s)
{
    double start = now();
    yo_ctx *c = yo_open(device);

    if (!c || yo_compile(s->build(c)))
        die(s->name);
    start = now() - start;
    yo_close(c);

    return start;
}

/* Compile the C code of S with CC, load it, and return the seconds.  */
static double foreign(const char *cc, const struct sample *s, int number)
{
    char src[300], lib[300], cmd[900];

    snprintf(src, sizeof src, "%s/%s.c", folder, s->name);
    snprintf(lib, sizeof lib, "%s/%s-%s-%d.so", folder, cc, s->name, number);
    snprintf(cmd, sizeof cmd,
             "%s -O3 -march=native -ffast-math -shared -fPIC %s %s -o %s "
             "2>/dev/null", cc, strcmp(cc, "gcc") ? "" : "-fopenmp", src, lib);

    FILE *f = fopen(src, "w");
    if (!f || fputs(s->code, f) < 0 || fclose(f))
        return HUGE_VAL;

    double start = now();
    void *l = system(cmd) ? NULL : dlopen(lib, RTLD_NOW);

    return l && dlsym(l, "f") ? now() - start : HUGE_VAL;
}

/* Measure S without a cache, with files, and with a kernel that the context has
   already.  */
static void compile(const struct sample *s)
{
    struct job j = {.ops = 0};
    double cold[WHO] = {HUGE_VAL, HUGE_VAL, HUGE_VAL, HUGE_VAL};
    double disk[WHO] = {HUGE_VAL, HUGE_VAL, HUGE_VAL, HUGE_VAL};
    double kept[WHO] = {HUGE_VAL, HUGE_VAL, HUGE_VAL, HUGE_VAL};

    if (!strstr("compile", filter))
        return;

    setenv("YOPI_CACHE", "0", 1);
    for (int i = 0; i < TRIES; i++) {
        cold[YOPI] = fmin(cold[YOPI], fresh(s));
        cold[GCC] = fmin(cold[GCC], foreign("gcc", s, i));
        cold[CLANG] = fmin(cold[CLANG], foreign("clang", s, i));
    }

    setenv("YOPI_CACHE", "1", 1);
    fresh(s);
    for (int i = 0; i < 4 * TRIES; i++)
        disk[YOPI] = fmin(disk[YOPI], fresh(s));

    /* The time of building the kernel again is a part of this.  */
    if (yo_compile(s->build(ctx)))
        die(s->name);
    for (int i = 0; i < 4 * TRIES; i++) {
        double start = now();
        if (yo_compile(s->build(ctx)))
            die(s->name);
        kept[YOPI] = fmin(kept[YOPI], now() - start);
    }

    snprintf(j.size, sizeof j.size, "%s", s->name);
    snprintf(j.name, sizeof j.name, "compile");
    show(&j, cold);
    snprintf(j.name, sizeof j.name, "compile-disk");
    show(&j, disk);
    snprintf(j.name, sizeof j.name, "compile-memory");
    show(&j, kept);
}

/* A kernel with so little work that the time is that of the launch.  */
static void launch(int64_t n)
{
    struct job j;

    if (!begin(&j, "launch", "triad", "%lld", (long long)n))
        return;

    yo_ten *x = IN(&j, YO_F32, n), *y = IN(&j, YO_F32, n);
    yo_ten *z = OUT(&j, YO_F32, n);

    yo_store(z, yo_add(x, yo_mul(y, yo_float(y, 3))));

    j.n[0] = n;
    j.ops = 1;
    finish(&j);
}

static void all(void)
{
    char cmd[300];

    snprintf(folder, sizeof folder, "%s/yopi-bench.XXXXXX",
             getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    if (!mkdtemp(folder))
        return perror("cannot make a folder");
    setenv("YOPI_HOME", folder, 1);

    launch(8);
    launch(32768);

    /* Compilation does not depend on the threads.  */
    for (size_t i = 0; i < COUNT(samples) && threads > 1; i++)
        compile(&samples[i]);

    snprintf(cmd, sizeof cmd, "rm -rf '%s'", folder);
    if (system(cmd))
        perror("cannot remove a folder");
}

int main(int argc, char **argv)
{
    return bench(argc, argv, all);
}
