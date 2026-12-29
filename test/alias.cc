/* alias.cc - Kernels whose arguments are the same memory.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

static constexpr int n = 5003;

/* x = f (x), which can work in place.  */
static void
inplace ()
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n });

    uint32_t *a = some (yo_i32, n);
    yo_buf_t *b = newbuf (yo_i32, { n }, a);

    store (x, x * x + x.num (1));

    for (int s = 0; s < 3; s++)
    {
        for (int e = 0; e < n; e++)
            a[e] = a[e] * a[e] + 1;

        if (RUN (f, b))
            EXPECT (b, yo_i32, n, a);
    }
}

/* Check x[i + TO] = x[i + FROM] for N - 9 indices, which overlap.  */
static void
shift (int from, int to)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n }), i = axis (f, n - 9);
    int32_t *a = some (yo_i32, n);
    yo_buf_t *b = newbuf (yo_i32, { n }, a);

    store (x (i + i.num (to)), x (i + i.num (from)));
    memmove (a + to, a + from, 4 * (n - 9));

    if (!RUN (f, b) || !EXPECT (b, yo_i32, n, a))
        printf ("  from %d to %d\n", from, to);
}

/* Check shifts in both directions, and one by nothing.  */
static void
shifts ()
{
    shift (1, 0);
    shift (0, 1);
    shift (9, 0);
    shift (0, 9);
    shift (4, 4);
}

/* A row in reverse order, and a square matrix turned in place.  */
static void
turn ()
{
    constexpr int m = 70, size = m * m;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n }), i = axis (f, n);
    val_t y = arg (f, yo_i32, { m, m });

    val_t p = axis (f, m), q = axis (f, m);
    int32_t *a = some (yo_i32, n), *b = some (yo_i32, size);
    int32_t *c = allocate (4 * n), *d = allocate (4 * size);
    yo_buf_t *e = newbuf (yo_i32, { n }, a);
    yo_buf_t *g = newbuf (yo_i32, { m, m }, b);

    store (x (i), x (i.num (n - 1) - i));
    store (y (p, q), y (q, p));

    for (int s = 0; s < n; s++)
        c[s] = a[n - 1 - s];

    for (int s = 0; s < size; s++)
        d[s] = b[s % m * m + s / m];

    if (RUN (f, e, g))
    {
        EXPECT (e, yo_i32, n, c);
        EXPECT (g, yo_i32, size, d);
    }
}

/* Two arguments change places: with whole tensors, and element by element.  */
static void
swap ()
{
    for (bool whole : { false, true })
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, yo_i32, { n });

        val_t y = arg (f, yo_i32, { n }), i = axis (f, n);
        val_t p = x (i), q = y (i);
        int32_t *a = some (yo_i32, n), *b = some (yo_i32, n);
        yo_buf_t *c = newbuf (yo_i32, { n }, a);
        yo_buf_t *d = newbuf (yo_i32, { n }, b);

        if (whole)
            store (x, bind (q, { i }));
        else
            store (x (i), q);

        store (y (i), p);

        if (RUN (f, c, d))
        {
            EXPECT (c, yo_i32, n, b);
            EXPECT (d, yo_i32, n, a);
        }
    }
}

/* Three arguments rotate, and each one changes.  */
static void
rotate ()
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x[3], v[3], i;
    int32_t *a[3];
    bufs_t b;

    for (int e = 0; e < 3; e++)
    {
        x[e] = arg (f, yo_i32, { n });

        i = i ? i : axis (f, n);
        v[e] = x[e](i);
        a[e] = some (yo_i32, n);
        b.push_back (newbuf (yo_i32, { n }, a[e]));
    }

    for (int e = 0; e < 3; e++)
        store (x[e](i), v[(e + 1) % 3] ^ v[0].num (e));

    if (!run (__FILE__, __LINE__, f, b))
        return;

    for (int e = 0; e < 3; e++)
    {
        int32_t *want = allocate (4 * n);

        for (int s = 0; s < n; s++)
            want[s] = a[(e + 1) % 3][s] ^ e;

        EXPECT (b[e], yo_i32, n, want);
    }
}

/* A copy of one argument, before the argument changes, and one after it.  */
static void
copies ()
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n });

    val_t y = arg (f, yo_i32, { n });

    val_t z = arg (f, yo_i32, { n });

    int32_t *a = some (yo_i32, n), *b = allocate (4 * n);
    yo_buf_t *c = newbuf (yo_i32, { n }, a), *d = newbuf (yo_i32, { n });

    yo_buf_t *e = newbuf (yo_i32, { n });

    store (y, x);
    store (x, ~x);
    store (z, x);

    for (int s = 0; s < n; s++)
        b[s] = ~a[s];

    if (RUN (f, c, d, e))
    {
        EXPECT (c, yo_i32, n, b);
        EXPECT (d, yo_i32, n, a);
        EXPECT (e, yo_i32, n, b);
    }
}

/* Elements that are stored one after another into the same argument.  */
static void
sequence ()
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { 4 }), i = axis (f, 4);
    val_t p[4];
    int32_t a[4] = { 10, 20, 30, 40 }, want[4] = { 40, 40, 33, 33 };
    yo_buf_t *c = newbuf (yo_i32, { 4 }, a);

    for (int e = 0; e < 4; e++)
        p[e] = i.num (e);

    val_t old = x (p[3]);

    store (x (p[3]), x.num (33));
    store (x (p[2]), x (p[3]));
    store (x (p[0]), old);
    store (x (p[1]), x (p[0]));

    if (RUN (f, c))
        EXPECT (c, yo_i32, 4, want);
}

/* A buffer that is written must not be another argument too, but two
   inputs may share one.  */
static void
twice ()
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n });

    val_t y = arg (f, yo_i32, { n });

    val_t z = arg (f, yo_i32, { n });

    uint32_t *a = some (yo_i32, n), *b = allocate (4 * n);
    yo_buf_t *c = newbuf (yo_i32, { n }, a), *d = newbuf (yo_i32, { n }, a);

    store (z, x + y);

    for (int s = 0; s < n; s++)
        b[s] = 2 * a[s];

    CHECK (!launch (f, { c, d, c }));
    CHECK (strstr (yo_lasterr (), "stores into buffer 2"));
    CHECK (!launch (f, { c, d, d }));

    if (EXPECT (d, yo_i32, n, a) && RUN (f, c, c, d))
        EXPECT (d, yo_i32, n, b);
}

MAIN (TEST (inplace), TEST (shifts), TEST (turn), TEST (swap), TEST (rotate),
      TEST (copies), TEST (sequence), TEST (twice))
