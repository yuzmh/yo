/* loop.cc - Loops and variables.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

/* Check a sum over neighbors, STEPS times.  With SWAP, the kernel copies
   the result back in each iteration, and otherwise it computes in place.  */
static void
stencil (long long steps, bool swap)
{
    constexpr int m = 30, n = 41, size = m * n;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { m, n });

    val_t y = swap ? arg (f, yo_i32, { m, n }) : x;
    val_t i = axis (f, m - 2) + 1, j = axis (f, n - 2) + 1;

    uint32_t (*a)[n] = some (yo_i32, size), (*b)[n] = allocate (4 * size);
    yo_buf_t *in = newbuf (yo_i32, { m, n }, a);
    yo_buf_t *out = newbuf (yo_i32, { m, n }, a);

    memcpy (b, a, 4 * size);
    CHECK (loop (f, steps));

    val_t v = x (i + -1, j) + x (i + 1, j);

    v = v + (x (i, j + -1) + x (i, j + 1));
    store (y (i, j), v);

    if (swap)
        store (x, y);

    yo_endloop (f);

    for (int64_t s = 0; s < steps; s++)
    {
        for (int p = 1; p < m - 1; p++)
        {
            for (int q = 1; q < n - 1; q++)
                b[p][q] = a[p - 1][q] + a[p + 1][q] + a[p][q - 1] + a[p][q + 1];
        }

        memcpy (a, b, 4 * size);
    }

    if (swap ? RUN (f, in, out) : RUN (f, in))
    {
        if (!EXPECT (in, yo_i32, size, a)
            || (swap && !EXPECT (out, yo_i32, size, a)))
            printf ("  %lld steps\n", steps);
    }
}

/* Check the stencil with several numbers of steps.  */
static void
stencils ()
{
    for (int64_t steps : { 0, 1, 2, 3, 10 })
    {
        stencil (steps, true);
        stencil (steps, false);
    }
}

/* A stencil that exchanges two variables, without a copy in the program.  */
static void
exchange ()
{
    constexpr int n = 100;

    for (long long steps = 0; steps < 6; steps++)
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, yo_f32, { n });

        val_t now = var (f, yo_f32, { n }), next = var (f, yo_f32, { n });

        val_t i = axis (f, n), last = i.num (n - 1);
        float *a = some (yo_f32, n), b[n] = {};
        yo_buf_t *c = newbuf (yo_f32, { n }, a);

        store (now, x);
        store (next, x.num (0));
        CHECK (loop (f, steps));

        val_t old = now + x.num (0);

        store (now (i), next (i) + old (last - i));
        store (next, old);
        yo_endloop (f);
        store (x, now - next);

        for (int64_t s = 0; s < steps; s++)
        {
            float sums[n];

            for (int e = 0; e < n; e++)
                sums[e] = b[e] + a[n - 1 - e];

            memcpy (b, a, sizeof b);
            memcpy (a, sums, sizeof sums);
        }

        for (int e = 0; e < n; e++)
            a[e] -= b[e];

        if (!RUN (f, c) || !NEAR (c, yo_f32, n, a, 1e-300))
            printf ("  %lld steps\n", steps);
    }
}

/* A loop without iterations changes nothing, and what follows it runs.  */
static void
never ()
{
    constexpr int n = 20;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n });

    val_t y = arg (f, yo_i32, { n });

    int32_t *a = some (yo_i32, n), b[n];
    yo_buf_t *c = newbuf (yo_i32, { n }, a), *d = newbuf (yo_i32, { n });

    val_t step = loop (f, 0);

    store (x, cast (step, yo_i32));
    yo_endloop (f);
    store (y, x + x.num (1));

    for (int e = 0; e < n; e++)
        b[e] = 1u + a[e];

    if (RUN (f, c, d))
    {
        EXPECT (c, yo_i32, n, a);
        EXPECT (d, yo_i32, n, b);
    }
}

/* The numbers of nested iterations as values and as positions.  */
static void
nested ()
{
    constexpr int m = 6, n = 9, l = 35, size = m * n * l;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { m, n, l });

    val_t y = arg (f, yo_i32, { l });

    val_t i = axis (f, l);
    int32_t a[size], b[l] = { 0 };
    yo_buf_t *c = newbuf (yo_i32, { m, n, l }), *d = newbuf (yo_i32, { l });

    store (y, y.num (0));

    val_t p = loop (f, m);
    val_t q = loop (f, n);
    val_t v = cast (p, yo_i32) * y.num (100) + cast (q, yo_i32);

    store (y, y + v);
    store (x (p, q, i), y (i));
    yo_endloop (f);
    store (y (i), y (i) - cast (i, yo_i32));
    yo_endloop (f);

    for (int e = 0; e < size; e++)
    {
        int s = e % l;

        b[s] += e / l / n * 100 + e / l % n;
        a[e] = b[s];

        if (e / l % n == n - 1)
            b[s] -= s;
    }

    if (RUN (f, c, d))
    {
        EXPECT (c, yo_i32, size, a);
        EXPECT (d, yo_i32, l, b);
    }
}

/* Places that a loop does not touch keep their values, also when others
   move between them.  */
static void
several ()
{
    constexpr int n = 44;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x[4];
    int32_t *a[4], old[n];
    bufs_t b;

    for (int i = 0; i < 4; i++)
    {
        x[i] = arg (f, yo_i32, { n });

        a[i] = some (yo_i32, n);
        b.push_back (newbuf (yo_i32, { n }, a[i]));
    }

    /* The first three rotate, and the last stays.  */
    CHECK (loop (f, 5));

    val_t first = x[0] ^ x[0].num (0);

    store (x[0], x[1]);
    store (x[1], x[2]);
    store (x[2], first + x[3]);
    yo_endloop (f);

    for (int s = 0; s < 5; s++)
    {
        memcpy (old, a[0], sizeof old);
        memcpy (a[0], a[1], sizeof old);
        memcpy (a[1], a[2], sizeof old);

        for (int e = 0; e < n; e++)
            a[2][e] = 0u + old[e] + a[3][e];
    }

    if (run (__FILE__, __LINE__, f, b))
    {
        for (int i = 0; i < 4; i++)
        {
            if (!EXPECT (b[i], yo_i32, n, a[i]))
                printf ("  argument %d\n", i);
        }
    }
}

/* What a loop computes in the same way each time, and what depends on the
   iteration before.  */
static void
power ()
{
    constexpr int n = 12, size = n * n;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_u64, { n, n });

    val_t y = arg (f, yo_u64, { n, n });

    val_t i = axis (f, n), j = axis (f, n), l = axis (f, n);

    uint64_t (*a)[n] = some (yo_u64, size), b[n][n], c[n][n];
    yo_buf_t *out = newbuf (yo_u64, { n, n });

    store (y, x);
    CHECK (loop (f, 7));
    store (y (i, j), sum (y (i, l) * x (l, j), { l }));
    yo_endloop (f);

    memcpy (b, a, sizeof b);

    for (int s = 0; s < 7; s++)
    {
        memset (c, 0, sizeof c);

        for (int e = 0; e < size * n; e++)
            c[e / size][e / n % n] += b[e / size][e % n] * a[e % n][e / n % n];

        memcpy (b, c, sizeof b);
    }

    if (RUN (f, newbuf (yo_u64, { n, n }, a), out))
        EXPECT (out, yo_u64, size, b);
}

/* Prefix sums: positions depend on the iteration.  */
static void
prefix ()
{
    constexpr int n = 60;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i64, { n });

    uint64_t *a = some (yo_i64, n);
    yo_buf_t *b = newbuf (yo_i64, { n }, a);
    val_t step = loop (f, n - 1);

    store (x (step + 1), x (step + 1) + x (step));
    yo_endloop (f);

    for (int e = 1; e < n; e++)
        a[e] += a[e - 1];

    if (RUN (f, b))
        EXPECT (b, yo_i64, n, a);
}

/* Two loops, with work between them, and constants inside.  */
static void
two ()
{
    constexpr int n = 50;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n });

    uint32_t *a = some (yo_i32, n);
    int32_t ones[n];
    yo_buf_t *b = newbuf (yo_i32, { n }, a);

    for (int e = 0; e < n; e++)
        ones[e] = e;

    val_t v = var (f, yo_i32, { n });

    store (v, v.num (1));
    CHECK (loop (f, 3));
    store (v, v + data (f, yo_i32, { n }, ones));
    yo_endloop (f);
    store (v, v * v.num (2));
    CHECK (loop (f, 4));
    store (x, x + v);
    yo_endloop (f);

    for (int e = 0; e < n; e++)
        a[e] += 4 * 2 * (1 + 3 * e);

    if (RUN (f, b))
        EXPECT (b, yo_i32, n, a);
}

MAIN (TEST (stencils), TEST (exchange), TEST (never), TEST (nested),
      TEST (several), TEST (power), TEST (prefix), TEST (two))
