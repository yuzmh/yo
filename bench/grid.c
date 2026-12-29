/* grid.c - Stencils, convolutions and tables.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "bench.h"

/* Return X + N.  */
static yo_val_t
plus (yo_kern_t *f, yo_val_t x, int64_t n)
{
    return yo_add (f, x, yo_num (f, x, n));
}

/* STEPS passes of a stencil with five points, in place.  */
static void
heat (int64_t n, int64_t steps)
{
    bench_t c;

    if (!begin (&c, "heat", "heat", n, n, steps))
        return;

    yo_kern_t *f = c.f;
    yo_val_t g = out (&c, yo_f32, n, n);

    yo_loop (f, steps);

    yo_val_t a = yo_axis (f, n - 2), b = yo_axis (f, n - 2);
    yo_val_t x = plus (f, a, 1), y = plus (f, b, 1);
    yo_val_t mid = yo_load (f, g, x, y);

    yo_val_t side
        = yo_add (f, yo_load (f, g, x, b), yo_load (f, g, x, plus (f, b, 2)));

    yo_val_t up
        = yo_add (f, yo_load (f, g, a, y), yo_load (f, g, plus (f, a, 2), y));

    yo_val_t half = yo_mul (f, mid, yo_num (f, mid, 0.5));
    yo_val_t rest = yo_mul (f, yo_add (f, side, up), yo_num (f, mid, 0.125));

    yo_store (f, g, yo_add (f, half, rest), x, y);
    yo_endloop (f);

    c.n[1] = steps;
    c.bytes = 8.0 * n * n * steps;
    finish (&c);
}

/* A convolution of N results with K weights.  */
static void
conv1d (int64_t n, int64_t k)
{
    bench_t c;

    if (!begin (&c, "conv-1d", "conv1d", n, k))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, n + k - 1), w = in (&c, yo_f32, k);
    yo_val_t y = out (&c, yo_f32, n);
    yo_val_t i = yo_axis (f, n), l = yo_axis (f, k);

    yo_val_t p
        = yo_mul (f, yo_load (f, x, yo_add (f, i, l)), yo_load (f, w, l));

    yo_store (f, y, yo_sum (f, p, l), i);
    c.ops = 2.0 * n * k;
    c.bytes = 8.0 * n;
    finish (&c);
}

/* A convolution of N x N results with K x K weights.  */
static void
conv2d (int64_t n, int64_t k)
{
    bench_t c;

    if (!begin (&c, "conv-2d", "conv2d", n, n, k, k))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, n + k - 1, n + k - 1);
    yo_val_t w = in (&c, yo_f32, k, k);
    yo_val_t y = out (&c, yo_f32, n, n);
    yo_val_t a = yo_axis (f, n), b = yo_axis (f, n);
    yo_val_t u = yo_axis (f, k), v = yo_axis (f, k);
    yo_val_t p = yo_mul (f, yo_load (f, x, yo_add (f, a, u), yo_add (f, b, v)),
                         yo_load (f, w, u, v));

    yo_store (f, y, yo_sum (f, p, u, v), a, b);
    c.n[1] = k;
    c.ops = 2.0 * n * n * k * k;
    c.bytes = 8.0 * n * n;
    finish (&c);
}

/* The same with CH channels of the image and D of the result.  */
static void
convchannels (int64_t n, int64_t k, int64_t ch, int64_t d)
{
    bench_t c;

    if (!begin (&c, "conv-channels", "convchannels", n, k, ch, d))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, n + k - 1, n + k - 1, ch);
    yo_val_t w = in (&c, yo_f32, k, k, ch, d);
    yo_val_t y = out (&c, yo_f32, n, n, d);
    yo_val_t a = yo_axis (f, n), b = yo_axis (f, n);
    yo_val_t u = yo_axis (f, k), v = yo_axis (f, k);
    yo_val_t e = yo_axis (f, ch), g = yo_axis (f, d);

    yo_val_t p
        = yo_mul (f, yo_load (f, x, yo_add (f, a, u), yo_add (f, b, v), e),
                  yo_load (f, w, u, v, e, g));

    yo_store (f, y, yo_sum (f, p, u, v, e), a, b, g);
    c.ops = 2.0 * n * n * k * k * ch * d;
    c.bytes = 4.0 * n * n * (ch + d);
    finish (&c);
}

/* The transposition of an M x N matrix of type T.  */
static void
turn (const char *name, const char *loop, yo_type_t t, int64_t m, int64_t n)
{
    bench_t c;

    if (!begin (&c, name, loop, m, n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, t, m, n), y = out (&c, t, n, m);
    yo_val_t a = yo_axis (f, m), b = yo_axis (f, n);

    yo_store (f, y, yo_load (f, x, a, b), b, a);
    c.bytes = 2.0 * m * n * yo_width (t) / 8;
    finish (&c);
}

/* A tensor of M x N x K with its dimensions in reverse order.  */
static void
turn3 (int64_t m, int64_t n, int64_t k)
{
    bench_t c;

    if (!begin (&c, "turn-3d", "turn3", m, n, k))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, m, n, k), y = out (&c, yo_f32, k, n, m);
    yo_val_t a = yo_axis (f, m), b = yo_axis (f, n);
    yo_val_t d = yo_axis (f, k);

    yo_store (f, y, yo_load (f, x, a, b, d), d, b, a);
    c.bytes = 8.0 * m * n * k;
    finish (&c);
}

/* The counts of N bytes.  */
static void
histogram (int64_t n)
{
    bench_t c;

    if (!begin (&c, "histogram", "hist", n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_u8, n), h = out (&c, yo_u32, 256);
    yo_val_t i = yo_axis (f, n);
    yo_val_t at = yo_cast (f, yo_load (f, x, i), yo_index);

    yo_store (f, h, yo_num (f, h, 0));
    yo_update (f, yo_op_add, h, yo_num (f, h, 1), at);
    c.bytes = n;
    finish (&c);
}

/* All cases of this program.  */
static void
all (void)
{
    heat (128, 200);
    heat (2048, 10);

    conv1d (1 << 18, 31);
    conv2d (1024, 5);
    convchannels (64, 3, 32, 64);

    turn ("turn-f32", "turn32", yo_f32, 64, 64);
    turn ("turn-f32", "turn32", yo_f32, 1000, 1200);
    turn ("turn-f32", "turn32", yo_f32, 4096, 4096);
    turn ("turn-u8", "turn8", yo_u8, 2048, 2048);
    turn3 (64, 128, 256);

    histogram (1 << 12);
    histogram (1 << 22);
}

/* Run the cases as the arguments say.  */
int
main (int argc, char **argv)
{
    return runbench (argc, argv, all);
}
