/* vector.c - Vectors and rows.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "bench.h"

/* The product of two vectors, or the sum of one.  */
static void
dot (bool two, int64_t n)
{
    const char *name = two ? "dot" : "sum";
    bench_t c;

    if (!begin (&c, name, name, n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, n), y = { 0 };

    if (two)
        y = in (&c, yo_f32, n);

    yo_val_t r = out (&c, yo_f32);
    yo_val_t i = yo_axis (f, n), v = yo_load (f, x, i);

    if (two)
        v = yo_mul (f, v, yo_load (f, y, i));

    yo_store (f, r, yo_sum (f, v, i));

    /* The error grows with the elements, and not with the result.  */
    c.tol = 1e-3;
    c.bytes = (two ? 8.0 : 4.0) * n;
    finish (&c);
}

/* z = x + 3 y.  */
static void
triad (int64_t n)
{
    bench_t c;

    if (!begin (&c, "triad", "triad", n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, n), y = in (&c, yo_f32, n);
    yo_val_t z = out (&c, yo_f32, n);

    yo_store (f, z, yo_add (f, x, yo_mul (f, y, yo_num (f, y, 3))));
    c.bytes = 12.0 * n;
    finish (&c);
}

/* Six operations on whole tensors, which should become one loop.  */
static void
chain (int64_t n)
{
    bench_t c;

    if (!begin (&c, "chain", "chain", n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, n), y = in (&c, yo_f32, n);
    yo_val_t z = out (&c, yo_f32, n);
    yo_val_t v = yo_sub (f, yo_mul (f, yo_add (f, x, y), x), y);

    v = yo_max (f, yo_abs (f, v), yo_num (f, v, 0.5));
    yo_store (f, z, yo_mul (f, v, yo_num (f, v, 2)));
    c.bytes = 12.0 * n;
    finish (&c);
}

/* The function OP of each element.  An operation is one element.  */
static void
map (const char *name, const char *loop, yo_unop_t op, int64_t n)
{
    bench_t c;

    if (!begin (&c, name, loop, n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, n), y = out (&c, yo_f32, n);
    yo_val_t v = x;

    if (op == yo_op_log)
        v = yo_add (f, yo_abs (f, x), yo_num (f, x, 1));

    yo_store (f, y, yo_unary (f, op, v));
    c.ops = n;
    c.bytes = 8.0 * n;
    finish (&c);
}

/* The softmax of each row of an M x N matrix.  */
static void
softmax (int64_t m, int64_t n)
{
    bench_t c;

    if (!begin (&c, "softmax", "softmax", m, n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, m, n), y = out (&c, yo_f32, m, n);
    yo_val_t a = yo_axis (f, m), b = yo_axis (f, n);
    yo_val_t v = yo_load (f, x, a, b);
    yo_val_t e = yo_exp (f, yo_sub (f, v, yo_maxof (f, v, b)));

    yo_store (f, y, yo_div (f, e, yo_sum (f, e, b)), a, b);
    c.ops = 1.0 * m * n;
    c.bytes = 8.0 * m * n;
    finish (&c);
}

/* Each row of an M x N matrix less its mean, divided by its deviation.  */
static void
norm (int64_t m, int64_t n)
{
    bench_t c;

    if (!begin (&c, "norm", "norm", m, n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, m, n), y = out (&c, yo_f32, m, n);
    yo_val_t a = yo_axis (f, m), b = yo_axis (f, n);
    yo_val_t v = yo_load (f, x, a, b), count = yo_num (f, v, n);
    yo_val_t d = yo_sub (f, v, yo_div (f, yo_sum (f, v, b), count));
    yo_val_t var = yo_div (f, yo_sum (f, yo_mul (f, d, d), b), count);

    /* As the loops in C do: one division for each row.  */
    yo_val_t root = yo_sqrt (f, yo_add (f, var, yo_num (f, v, 1e-5)));
    yo_val_t scale = yo_div (f, yo_num (f, v, 1), root);

    yo_store (f, y, yo_mul (f, d, scale), a, b);
    c.bytes = 8.0 * m * n;
    finish (&c);
}

/* All cases of this program.  */
static void
all (void)
{
    /* For the first cache, for the last one, and for memory.  */
    static const int64_t sizes[] = { 2048, 1 << 18, 1 << 24 };

    for (int i = 0; i < 3; i++)
    {
        dot (true, sizes[i]);
        dot (false, sizes[i]);
        triad (sizes[i]);
        chain (sizes[i]);
    }

    map ("exp", "mapexp", yo_op_exp, 1 << 16);
    map ("log", "maplog", yo_op_log, 1 << 16);
    map ("sin", "mapsin", yo_op_sin, 1 << 16);
    map ("tanh", "maptanh", yo_op_tanh, 1 << 16);

    softmax (256, 1024);
    softmax (4096, 10);
    norm (256, 1024);
}

/* Run the cases as the arguments say.  */
int
main (int argc, char **argv)
{
    return runbench (argc, argv, all);
}
