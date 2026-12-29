/* call.cc - Functions that kernels call.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

/* Return a definition of a b + c on scalars of type T.  */
static yo_kern_t *
makefma (yo_type_t t)
{
    yo_kern_t *d = yo_func (ctx, nullptr);
    val_t a = arg (d, t), b = arg (d, t);
    val_t c = arg (d, t);

    yo_return (d, (a * b + c).v);

    return d;
}

/* Return a definition of the product of an M x K and a K x N matrix.  */
static yo_kern_t *
makemul (int64_t m, int64_t k, int64_t n)
{
    yo_kern_t *d = yo_func (ctx, nullptr);
    val_t a = arg (d, yo_f32, { m, k });

    val_t b = arg (d, yo_f32, { k, n });

    val_t i = axis (d, m), j = axis (d, n), l = axis (d, k);
    val_t v = sum (a (i, l) * b (l, j), { l });

    yo_return (d, bind (v, { i, j }).v);

    return d;
}

/* Store in C the product of the M x K matrix A and the K x N matrix B.  */
static void
multiply (int m, int k, int n, const float *a, const float *b, float *c)
{
    for (int e = 0; e < m * n; e++)
    {
        c[e] = 0;

        for (int l = 0; l < k; l++)
            c[e] += a[e / n * k + l] * b[l * n + e % n];
    }
}

/* Scalars that depend on axes are arguments.  */
static void
scalars ()
{
    constexpr int n = 45;
    yo_kern_t *fma = makefma (yo_f32), *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, { n });

    val_t y = arg (f, yo_f32, { n });

    val_t i = axis (f, n), v = x (i);
    float *a = some (yo_f32, n), want[n];
    yo_buf_t *c = newbuf (yo_f32, { n });

    /* ((x + 2) x - 3) x + i.  */
    v = call (fma, { x.num (1), v, x.num (2) });

    v = call (fma, { v, x (i), x.num (-3) });

    v = call (fma, { v, x (i), cast (i, yo_f32) });

    store (y (i), v);

    for (int e = 0; e < n; e++)
    {
        float position = e;

        want[e] = ((a[e] + 2) * a[e] - 3) * a[e] + position;
    }

    if (RUN (f, newbuf (yo_f32, { n }, a), c))
        NEAR (c, yo_f32, n, want, 1e-300);
}

/* A definition with tensors, called several times with its own results.  */
static void
tensors ()
{
    constexpr int n = 21, size = n * n;
    yo_kern_t *mul = makemul (n, n, n), *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, { n, n });

    val_t y = arg (f, yo_f32, { n, n }), two = call (mul, { x, x });

    float *a = some (yo_f32, size), b[size], c[size];
    yo_buf_t *out = newbuf (yo_f32, { n, n });

    store (y, call (mul, { two, x }) + two);
    multiply (n, n, n, a, a, b);
    multiply (n, n, n, b, a, c);

    for (int e = 0; e < size; e++)
        c[e] += b[e];

    if (RUN (f, newbuf (yo_f32, { n, n }, a), out))
        NEAR (out, yo_f32, size, c, 1e-300);
}

/* Store in C the result max (A B / 2 + 1, 0) for an M x N matrix A and a
   square matrix B.  */
static void
relu (int m, int n, const float *a, const float *b, float *c)
{
    multiply (m, n, n, a, b, c);

    for (int e = 0; e < m * n; e++)
        c[e] = c[e] / 2 + 1 > 0 ? c[e] / 2 + 1 : 0;
}

/* A network: a definition that calls two others, in one kernel twice.  */
static void
nested ()
{
    constexpr int rows = 9, m = 24, n = 24;
    yo_kern_t *mul = makemul (rows, m, n), *fma = makefma (yo_f32);
    yo_kern_t *layer = yo_func (ctx, nullptr);
    val_t x = arg (layer, yo_f32, { rows, m });

    val_t w = arg (layer, yo_f32, { m, n });

    val_t i = axis (layer, rows), j = axis (layer, n);
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    float *a = some (yo_f32, rows * m), *b = some (yo_f32, m * n);
    float c[rows * n], d[rows * n];
    yo_buf_t *out = newbuf (yo_f32, { rows, n });

    val_t v = call (mul, { x, w }) (i, j);

    v = call (fma, { v, v.num (0.5), v.num (1) });

    yo_return (layer, bind (max (v, 0), { i, j }).v);

    val_t y = arg (f, yo_f32, { rows, m });

    val_t z = arg (f, yo_f32, { m, n });

    val_t o = arg (f, yo_f32, { rows, n });

    store (o, call (layer, { call (layer, { y, z }), z }));

    relu (rows, m, a, b, c);
    relu (rows, n, c, b, d);

    if (RUN (f, newbuf (yo_f32, { rows, m }, a), newbuf (yo_f32, { m, n }, b),
             out))
        NEAR (out, yo_f32, rows * n, d, 1e-300);
}

/* A definition without axes in its arguments, whose axes meet those of the
   caller: each call sums a table of its own.  */
static void
capture ()
{
    constexpr int n = 30, m = 8;
    yo_kern_t *d = yo_func (ctx, nullptr);
    val_t x = arg (d, yo_i32), l = axis (d, m);
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t y = arg (f, yo_i32, { n }), i = axis (f, n);
    val_t number = cast (i, yo_i32);
    int32_t want[n];
    yo_buf_t *b = newbuf (yo_i32, { n });

    /* The sum of x^2 + l is 8 x^2 + 28.  */
    yo_return (d, sum (x * x + cast (l, yo_i32), { l }).v);
    store (y (i), call (d, { call (d, { number }) + number }));

    for (int e = 0; e < n; e++)
    {
        int32_t v = 8 * e * e + 28 + e;

        want[e] = 8 * v * v + 28;
    }

    if (RUN (f, b))
        EXPECT (b, yo_i32, n, want);
}

/* A deep chain of definitions, each of which calls the one before twice.  */
static void
deep ()
{
    constexpr int n = 10;
    yo_kern_t *before = yo_func (ctx, nullptr);
    val_t x = arg (before, yo_u32, { n });

    yo_kern_t *f = yo_kernel (ctx, nullptr);
    uint32_t *a = some (yo_u32, n), want[n];

    yo_return (before, (x + x.num (1)).v);

    for (int s = 0; s < 6; s++)
    {
        yo_kern_t *d = yo_func (ctx, nullptr);

        x = arg (d, yo_u32, { n });

        yo_return (d, call (before, { call (before, { x }) }).v);
        before = d;
    }

    for (int e = 0; e < n; e++)
        want[e] = a[e] + 64;

    x = arg (f, yo_u32, { n });

    store (x, call (before, { x }));

    yo_buf_t *c = newbuf (yo_u32, { n }, a);

    if (RUN (f, c))
        EXPECT (c, yo_u32, n, want);
}

/* A definition in two kernels, in a loop, and with a constant inside.  */
static void
shared ()
{
    static const float table[4] = { 1, -2, 3, 4 };
    yo_kern_t *d = yo_func (ctx, nullptr);
    val_t x = arg (d, yo_f32, { 4 });

    yo_return (d, (x + data (d, yo_f32, { 4 }, table)).v);

    for (int s = 1; s < 3; s++)
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        float a[4] = { 5, 6, 7, 8 }, want[4];
        float times = s;
        yo_buf_t *c = newbuf (yo_f32, { 4 }, a);
        val_t y = arg (f, yo_f32, { 4 });

        CHECK (loop (f, 3 * s));
        store (y, call (d, { y }));
        yo_endloop (f);

        for (int e = 0; e < 4; e++)
            want[e] = a[e] + 3 * times * table[e];

        if (RUN (f, c))
            EXPECT (c, yo_f32, 4, want);
    }
}

/* A kernel that only stores into its last argument is a function too.  */
static void
kernels ()
{
    constexpr int n = 20;
    yo_kern_t *add = yo_kernel (ctx, "add"), *f = yo_kernel (ctx, nullptr);
    val_t a = arg (add, yo_f32, { n }), by = arg (add, yo_f32);
    val_t old = arg (add, yo_f32, { n });

    /* It has a variable, a loop and a single number in memory.  */
    val_t sum = var (add, yo_f32, { n });

    store (sum, a);
    CHECK (loop (add, 3));
    store (sum, sum + by);
    yo_endloop (add);
    store (old, sum);

    val_t x = arg (f, yo_f32, { n }), y = arg (f, yo_f32, { n });
    val_t two = x.num (2);

    store (y, call (add, { call (add, { x * two, two }), x.num (1) }) + x);

    float *in = some (yo_f32, n), want[n];

    for (int e = 0; e < n; e++)
        want[e] = in[e] * 2 + 6 + 3 + in[e];

    yo_buf_t *c = newbuf (yo_f32, { n });

    if (RUN (f, newbuf (yo_f32, { n }, in), c))
        EXPECT (c, yo_f32, n, want);

    /* Others are not.  */
    yo_kern_t *both = yo_kernel (ctx, nullptr), *g = yo_kernel (ctx, nullptr);
    val_t p = arg (both, yo_f32, { n }), q = arg (both, yo_f32, { n });

    store (p, q);
    store (q, p);

    val_t z = arg (g, yo_f32, { n });

    CHECK (!yo_callv (g, both, 1, &z.v).id);
    CHECK (yo_compile (g) < 0);
}

MAIN (TEST (scalars), TEST (tensors), TEST (nested), TEST (capture),
      TEST (deep), TEST (shared), TEST (kernels))
