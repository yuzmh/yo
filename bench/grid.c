/* Grids: stencils, convolutions, transpositions and histograms.
   SPDX-License-Identifier: MIT  */

#include "bench.h"

/* Return X + N.  */
static yo_ten *plus(yo_ten *x, int64_t n)
{
    return yo_add(x, yo_int(x, n));
}

/* STEPS passes of a stencil with five points, in place.  */
static void heat(int64_t n, int64_t steps)
{
    struct job j;

    if (!begin(&j, "heat", "heat", "%lldx%lldx%lld", (long long)n,
               (long long)n, (long long)steps))
        return;

    yo_ten *g = OUT(&j, YO_F32, n, n);

    yo_for(j.kern, steps);
    yo_ten *a = yo_axis(j.kern, n - 2), *b = yo_axis(j.kern, n - 2);
    yo_ten *x = plus(a, 1), *y = plus(b, 1), *mid = yo_at(g, x, y);
    yo_ten *side = yo_add(yo_at(g, x, b), yo_at(g, x, plus(b, 2)));
    yo_ten *up = yo_add(yo_at(g, a, y), yo_at(g, plus(a, 2), y));

    yo_store(yo_at(g, x, y), yo_add(yo_mul(mid, yo_float(mid, 0.5)),
                                    yo_mul(yo_add(side, up), yo_float(mid, 0.125))));
    yo_end(j.kern);

    j.n[0] = n, j.n[1] = steps;
    j.bytes = 8.0 * (double)(n * n * steps);
    finish(&j);
}

static void conv1(int64_t n, int64_t k)
{
    struct job j;

    if (!begin(&j, "conv-1d", "conv1", "%lldx%lld", (long long)n, (long long)k))
        return;

    yo_ten *x = IN(&j, YO_F32, n + k - 1), *w = IN(&j, YO_F32, k);
    yo_ten *y = OUT(&j, YO_F32, n);
    yo_ten *i = yo_axis(j.kern, n), *l = yo_axis(j.kern, k);
    yo_ten *p = yo_mul(yo_at(x, yo_add(i, l)), yo_at(w, l));

    yo_store(yo_at(y, i), yo_reduce(YO_ADD, p, l));

    j.n[0] = n, j.n[1] = k;
    j.ops = 2.0 * (double)(n * k);
    j.bytes = 8.0 * (double)n;
    finish(&j);
}

static void conv2(int64_t n, int64_t k)
{
    struct job j;

    if (!begin(&j, "conv-2d", "conv2", "%lldx%lldx%lldx%lld", (long long)n,
               (long long)n, (long long)k, (long long)k))
        return;

    yo_ten *x = IN(&j, YO_F32, n + k - 1, n + k - 1), *w = IN(&j, YO_F32, k, k);
    yo_ten *y = OUT(&j, YO_F32, n, n);
    yo_ten *a = yo_axis(j.kern, n), *b = yo_axis(j.kern, n);
    yo_ten *u = yo_axis(j.kern, k), *v = yo_axis(j.kern, k);
    yo_ten *p = yo_mul(yo_at(x, yo_add(a, u), yo_add(b, v)), yo_at(w, u, v));

    yo_store(yo_at(y, a, b), yo_reduce(YO_ADD, p, u, v));

    j.n[0] = n, j.n[1] = k;
    j.ops = 2.0 * (double)(n * n * k * k);
    j.bytes = 8.0 * (double)(n * n);
    finish(&j);
}

/* The same with C channels of the image and D of the result.  */
static void convc(int64_t n, int64_t k, int64_t c, int64_t d)
{
    struct job j;

    if (!begin(&j, "conv-channels", "convc", "%lldx%lldx%lldx%lld",
               (long long)n, (long long)k, (long long)c, (long long)d))
        return;

    yo_ten *x = IN(&j, YO_F32, n + k - 1, n + k - 1, c);
    yo_ten *w = IN(&j, YO_F32, k, k, c, d), *y = OUT(&j, YO_F32, n, n, d);
    yo_ten *a = yo_axis(j.kern, n), *b = yo_axis(j.kern, n);
    yo_ten *u = yo_axis(j.kern, k), *v = yo_axis(j.kern, k);
    yo_ten *e = yo_axis(j.kern, c), *f = yo_axis(j.kern, d);
    yo_ten *p = yo_mul(yo_at(x, yo_add(a, u), yo_add(b, v), e),
                       yo_at(w, u, v, e, f));

    yo_store(yo_at(y, a, b, f), yo_reduce(YO_ADD, p, u, v, e));

    j.n[0] = n, j.n[1] = k, j.n[2] = c, j.n[3] = d;
    j.ops = 2.0 * (double)(n * n * k * k * c * d);
    j.bytes = 4.0 * (double)(n * n * (c + d));
    finish(&j);
}

static void turn(const char *name, const char *ref, yo_dtype t, int64_t m,
                 int64_t n)
{
    struct job j;

    if (!begin(&j, name, ref, "%lldx%lld", (long long)m, (long long)n))
        return;

    yo_ten *x = IN(&j, t, m, n), *y = OUT(&j, t, n, m);
    yo_ten *a = yo_axis(j.kern, m), *b = yo_axis(j.kern, n);

    yo_store(yo_at(y, b, a), yo_at(x, a, b));

    j.n[0] = m, j.n[1] = n;
    j.bytes = 2.0 * (double)(m * n) * YO_BITSOF(t) / 8;
    finish(&j);
}

static void turn3(int64_t m, int64_t n, int64_t k)
{
    struct job j;

    if (!begin(&j, "turn-3d", "turn3", "%lldx%lldx%lld", (long long)m,
               (long long)n, (long long)k))
        return;

    yo_ten *x = IN(&j, YO_F32, m, n, k), *y = OUT(&j, YO_F32, k, n, m);
    yo_ten *a = yo_axis(j.kern, m), *b = yo_axis(j.kern, n);
    yo_ten *c = yo_axis(j.kern, k);

    yo_store(yo_at(y, c, b, a), yo_at(x, a, b, c));

    j.n[0] = m, j.n[1] = n, j.n[2] = k;
    j.bytes = 8.0 * (double)(m * n * k);
    finish(&j);
}

static void hist(int64_t n)
{
    struct job j;

    if (!begin(&j, "histogram", "hist", "%lld", (long long)n))
        return;

    yo_ten *x = IN(&j, YO_U8, n), *h = OUT(&j, YO_U32, 256);
    yo_ten *place = yo_cast(yo_at(x, yo_axis(j.kern, n)), YO_INDEX);

    yo_store(h, yo_int(h, 0));
    yo_update(YO_ADD, yo_at(h, place), yo_int(h, 1));

    j.n[0] = n;
    j.bytes = (double)n;
    finish(&j);
}

static void all(void)
{
    heat(128, 200);
    heat(2048, 10);

    conv1(1 << 18, 31);
    conv2(1024, 5);
    convc(64, 3, 32, 64);

    turn("turn-f32", "turn32", YO_F32, 64, 64);
    turn("turn-f32", "turn32", YO_F32, 1000, 1200);
    turn("turn-f32", "turn32", YO_F32, 4096, 4096);
    turn("turn-u8", "turn8", YO_U8, 2048, 2048);
    turn3(64, 128, 256);

    hist(1 << 12);
    hist(1 << 22);
}

int main(int argc, char **argv)
{
    return bench(argc, argv, all);
}
