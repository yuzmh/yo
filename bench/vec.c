/* Vectors: sums, chains of operations, and functions.
   SPDX-License-Identifier: MIT  */

#include "bench.h"

/* The product of two vectors, or the sum of one.  */
static void dot(bool two, int64_t n)
{
    struct job j;

    if (!begin(&j, two ? "dot" : "sum", two ? "dot" : "sum", "%lld",
               (long long)n))
        return;

    yo_ten *x = IN(&j, YO_F32, n), *y = two ? IN(&j, YO_F32, n) : NULL;
    yo_ten *r = add(&j, true, YO_F32, YO_SCALAR);
    yo_ten *i = yo_axis(j.kern, n), *v = yo_at(x, i);

    yo_store(r, yo_reduce(YO_ADD, two ? yo_mul(v, yo_at(y, i)) : v, i));

    /* The error grows with the elements, and not with the result.  */
    j.tol = 1e-3;
    j.n[0] = n;
    j.bytes = (two ? 8.0 : 4.0) * (double)n;
    finish(&j);
}

static void triad(int64_t n)
{
    struct job j;

    if (!begin(&j, "triad", "triad", "%lld", (long long)n))
        return;

    yo_ten *x = IN(&j, YO_F32, n), *y = IN(&j, YO_F32, n);
    yo_ten *z = OUT(&j, YO_F32, n);

    yo_store(z, yo_add(x, yo_mul(y, yo_float(y, 3))));

    j.n[0] = n;
    j.bytes = 12.0 * (double)n;
    finish(&j);
}

/* Six operations on whole tensors, which should become one loop.  */
static void chain(int64_t n)
{
    struct job j;

    if (!begin(&j, "chain", "chain", "%lld", (long long)n))
        return;

    yo_ten *x = IN(&j, YO_F32, n), *y = IN(&j, YO_F32, n);
    yo_ten *z = OUT(&j, YO_F32, n);
    yo_ten *v = yo_abs(yo_sub(yo_mul(yo_add(x, y), x), y));

    yo_store(z, yo_mul(yo_max(v, yo_float(v, 0.5)), yo_float(v, 2)));

    j.n[0] = n;
    j.bytes = 12.0 * (double)n;
    finish(&j);
}

/* The function OP of each element.  An operation is one element.  */
static void map(const char *name, const char *ref, enum yo_un op, int64_t n)
{
    struct job j;

    if (!begin(&j, name, ref, "%lld", (long long)n))
        return;

    yo_ten *x = IN(&j, YO_F32, n), *y = OUT(&j, YO_F32, n);
    yo_ten *v = op == YO_LOG ? yo_add(yo_abs(x), yo_float(x, 1)) : x;

    yo_store(y, yo_unary(op, v));

    j.n[0] = n;
    j.ops = (double)n;
    j.bytes = 8.0 * (double)n;
    finish(&j);
}

static void softmax(int64_t m, int64_t n)
{
    struct job j;

    if (!begin(&j, "softmax", "softmax", "%lldx%lld", (long long)m,
               (long long)n))
        return;

    yo_ten *x = IN(&j, YO_F32, m, n), *y = OUT(&j, YO_F32, m, n);
    yo_ten *a = yo_axis(j.kern, m), *b = yo_axis(j.kern, n);
    yo_ten *v = yo_at(x, a, b);
    yo_ten *e = yo_exp(yo_sub(v, yo_reduce(YO_MAX, v, b)));

    yo_store(yo_at(y, a, b), yo_div(e, yo_reduce(YO_ADD, e, b)));

    j.n[0] = m, j.n[1] = n;
    j.ops = (double)(m * n);
    j.bytes = 8.0 * (double)(m * n);
    finish(&j);
}

static void norm(int64_t m, int64_t n)
{
    struct job j;

    if (!begin(&j, "norm", "norm", "%lldx%lld", (long long)m, (long long)n))
        return;

    yo_ten *x = IN(&j, YO_F32, m, n), *y = OUT(&j, YO_F32, m, n);
    yo_ten *a = yo_axis(j.kern, m), *b = yo_axis(j.kern, n);
    yo_ten *v = yo_at(x, a, b), *count = yo_float(v, (double)n);
    yo_ten *d = yo_sub(v, yo_div(yo_reduce(YO_ADD, v, b), count));
    yo_ten *var = yo_div(yo_reduce(YO_ADD, yo_mul(d, d), b), count);

    yo_store(yo_at(y, a, b), yo_div(d, yo_sqrt(yo_add(var, yo_float(v, 1e-5)))));

    j.n[0] = m, j.n[1] = n;
    j.bytes = 8.0 * (double)(m * n);
    finish(&j);
}

static void all(void)
{
    /* For the first cache, for the last one, and for memory.  */
    static const int64_t sizes[] = {2048, 1 << 18, 1 << 24};

    for (size_t i = 0; i < COUNT(sizes); i++) {
        dot(true, sizes[i]);
        dot(false, sizes[i]);
        triad(sizes[i]);
        chain(sizes[i]);
    }

    map("exp", "vexp", YO_EXP, 1 << 16);
    map("log", "vlog", YO_LOG, 1 << 16);
    map("sin", "vsin", YO_SIN, 1 << 16);
    map("tanh", "vtanh", YO_TANH, 1 << 16);

    softmax(256, 1024);
    softmax(4096, 10);
    norm(256, 1024);
}

int main(int argc, char **argv)
{
    return bench(argc, argv, all);
}
