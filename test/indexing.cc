/* indexing.cc - Positions, broadcasts and views.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

/* Check the transposition of an M x N matrix of type T.  */
static void
transpose (yo_type_t t, long long m, long long n)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, t, { m, n }), y = arg (f, t, { n, m });

    val_t i = axis (f, m), j = axis (f, n);
    void *a = some (t, m * n), *want = allocate (bytes (t, m * n));
    yo_buf_t *b = newbuf (t, { n, m });

    store (y (j, i), x (i, j));

    for (int64_t p = 0; p < m * n; p++)
        save (want, t, p % n * m + p / n, load (a, t, p));

    if (!RUN (f, newbuf (t, { m, n }, a), b) || !EXPECT (b, t, m * n, want))
        printf ("  %lld x %lld of type 0x%x\n", m, n, t);
}

/* Transpose matrices of several types and shapes.  */
static void
transposes ()
{
    static const int64_t shapes[][2]
        = { { 1, 1 }, { 1, 9 }, { 8, 8 }, { 17, 3 }, { 33, 70 }, { 300, 301 } };

    static const yo_type_t types[]
        = { yo_u8, yo_f16, yo_f32, yo_f64, yo_uint (4) };

    for (yo_type_t t : types)
    {
        for (const auto &[m, n] : shapes)
            transpose (t, m, n);
    }
}

/* All orders of three dimensions.  */
static void
permute ()
{
    static const int orders[][3] = { { 0, 1, 2 }, { 0, 2, 1 }, { 1, 0, 2 },
                                     { 1, 2, 0 }, { 2, 0, 1 }, { 2, 1, 0 } };

    const dims_t dims = { 5, 9, 18 };
    constexpr int size = 5 * 9 * 18;

    for (const auto &p : orders)
    {
        const dims_t to = { dims[p[0]], dims[p[1]], dims[p[2]] };
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, yo_f32, dims), y = arg (f, yo_f32, to);
        val_t i[3];
        float *a = some (yo_f32, size), want[size];
        yo_buf_t *b = newbuf (yo_f32, to);

        for (int d = 0; d < 3; d++)
            i[d] = axis (f, dims[d]);

        store (y (i[p[0]], i[p[1]], i[p[2]]), x (i[0], i[1], i[2]));

        for (int e = 0; e < size; e++)
        {
            int at[3] = { e / 162, e / 18 % 9, e % 18 };

            want[(at[p[0]] * to[1] + at[p[1]]) * to[2] + at[p[2]]] = a[e];
        }

        if (!RUN (f, newbuf (yo_f32, dims, a), b)
            || !EXPECT (b, yo_f32, size, want))
            printf ("  order %d %d %d\n", p[0], p[1], p[2]);
    }
}

/* Sums of neighbors inside of the edge, which keeps its elements.  */
static void
shifts ()
{
    constexpr int m = 21, n = 50, size = m * n;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { m, n });

    val_t y = arg (f, yo_i32, { m, n });

    val_t i = axis (f, m - 2) + 1, j = axis (f, n - 2) + 1;
    val_t up = x (i - i.num (1), j);
    val_t down = x (i + 1, j);
    val_t left = x (i, j + -1), right = x (i, j + 1);

    uint32_t (*a)[n] = some (yo_i32, size), (*b)[n] = some (yo_i32, size);
    yo_buf_t *c = newbuf (yo_i32, { m, n }, b);

    store (y (i, j), (up + down) + (left - right));

    for (int p = 1; p < m - 1; p++)
    {
        for (int q = 1; q < n - 1; q++)
            b[p][q] = a[p - 1][q] + a[p + 1][q] + a[p][q - 1] - a[p][q + 1];
    }

    if (RUN (f, newbuf (yo_i32, { m, n }, a), c))
        EXPECT (c, yo_i32, size, b);
}

/* Rows, columns, scalars and constants in the shape of a matrix.  */
static void
broadcast ()
{
    constexpr int m = 19, n = 35, size = m * n * 3;
    static const float three[3] = { 10, 20, 30 };
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t row = arg (f, yo_f32, { n });

    val_t column = arg (f, yo_f32, { m });

    val_t one = arg (f, yo_f32);
    val_t y = arg (f, yo_f32, { m, n, 3 });

    val_t i = axis (f, m), j = axis (f, n), l = axis (f, 3);
    val_t c = data (f, yo_f32, { 3 }, three);
    val_t total = row (j) + column (i) * one;
    float *a = some (yo_f32, n), *b = some (yo_f32, m), s = 4;
    float want[size];
    yo_buf_t *d = newbuf (yo_f32, { m, n, 3 });

    store (y (i, j, l), total + c (l));

    for (int p = 0; p < size; p++)
        want[p] = a[p / 3 % n] + b[p / 3 / n] * s + three[p % 3];

    if (RUN (f, newbuf (yo_f32, { n }, a), newbuf (yo_f32, { m }, b),
             newbuf (yo_f32, {}, &s), d))
        EXPECT (d, yo_f32, size, want);
}

/* One number in all elements, from memory and from a constant.  */
static void
fill ()
{
    constexpr int n = 71;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i16);
    val_t y = arg (f, yo_i16, { n });

    val_t z = arg (f, yo_i16, { n, 2 });

    int16_t five = 5, a[n], b[2 * n];
    yo_buf_t *c = newbuf (yo_i16, { n }), *d = newbuf (yo_i16, { n, 2 });

    store (y, x);
    store (z, x.num (-7));

    for (int i = 0; i < 2 * n; i++)
    {
        a[i / 2] = 5;
        b[i] = -7;
    }

    if (RUN (f, newbuf (yo_i16, {}, &five), c, d))
    {
        EXPECT (c, yo_i16, n, a);
        EXPECT (d, yo_i16, 2 * n, b);
    }
}

/* y[i][j] = x[p[i]][j], and y[i] = x[i][q[i]].  */
static void
gather ()
{
    constexpr int m = 40, n = 33, size = m * n;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, { m, n });

    val_t p = arg (f, yo_i32, { m });

    val_t q = arg (f, yo_u8, { m });

    val_t y = arg (f, yo_f32, { m, n });

    val_t z = arg (f, yo_f32, { m });

    val_t i = axis (f, m), j = axis (f, n);

    float (*a)[n] = some (yo_f32, size), rows[m][n], ones[m];
    int32_t r[m];
    uint8_t c[m];
    yo_buf_t *b = newbuf (yo_f32, { m, n }), *d = newbuf (yo_f32, { m });

    store (y (i, j), x (cast (p (i), yo_index), j));
    store (z (i), x (i, cast (q (i), yo_index)));

    for (int e = 0; e < m; e++)
    {
        r[e] = between (0, m - 1);
        c[e] = between (0, n - 1);
        memcpy (rows[e], a[r[e]], sizeof rows[e]);
        ones[e] = a[e][c[e]];
    }

    if (RUN (f, newbuf (yo_f32, { m, n }, a), newbuf (yo_i32, { m }, r),
             newbuf (yo_u8, { m }, c), b, d))
    {
        EXPECT (b, yo_f32, size, rows);
        EXPECT (d, yo_f32, m, ones);
    }
}

/* Products and remainders of axes as positions: a reversed row, each
   second element, a turned row, a diagonal, and a flat view.  */
static void
computed ()
{
    constexpr int n = 48;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n, n }), y[5], at[5][2];
    val_t i = axis (f, n), zero = i.num (0), length = i.num (n);
    val_t two = i.num (2);

    int32_t (*a)[n] = some (yo_i32, n * n), want[5][n];
    bufs_t b = { newbuf (yo_i32, { n, n }, a) };

    for (int e = 0; e < 5; e++)
    {
        y[e] = arg (f, yo_i32, { n });

        b.push_back (newbuf (yo_i32, { n }));
        at[e][0] = zero;
    }

    at[0][1] = i.num (n - 1) - i;
    at[1][1] = i * two % length;
    at[2][1] = (i + 7) % length;
    at[3][0] = at[3][1] = i;
    at[4][0] = i / two;
    at[4][1] = i % two;

    for (int e = 0; e < 5; e++)
        store (y[e](i), x (at[e][0], at[e][1]));

    for (int e = 0; e < n; e++)
    {
        want[0][e] = a[0][n - 1 - e];
        want[1][e] = a[0][2 * e % n];
        want[2][e] = a[0][(e + 7) % n];
        want[3][e] = a[e][e];
        want[4][e] = a[e / 2][e % 2];
    }

    if (run (__FILE__, __LINE__, f, b))
    {
        for (int e = 0; e < 5; e++)
        {
            if (!EXPECT (b[e + 1], yo_i32, n, want[e]))
                printf ("  position %d\n", e);
        }
    }
}

/* Stores into a row, a column, a block, one element, and each third.  */
static void
parts ()
{
    constexpr int m = 23, n = 37, size = m * n;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f64, { m, n });

    val_t i = axis (f, m), j = axis (f, n), l = axis (f, 11);
    val_t three = i.num (3);

    double (*a)[n] = some (yo_f64, size);
    yo_buf_t *b = newbuf (yo_f64, { m, n }, a);

    store (x (three, j), x.num (100));
    store (x (i, three), cast (i, yo_f64));
    store (x (l + 5, j + 0), cast (j, yo_f64));
    store (x (i.num (m - 1), i.num (n - 1)), x.num (-1));
    store (x (i.num (0), l * three), x.num (9));

    for (int e = 0; e < n; e++)
        a[3][e] = 100;

    for (int e = 0; e < m; e++)
        a[e][3] = e;

    for (int e = 0; e < 11 * n; e++)
        a[5 + e / n][e % n] = e % n;

    a[m - 1][n - 1] = -1;

    for (int e = 0; e < 11; e++)
        a[0][3 * e] = 9;

    if (RUN (f, b))
        EXPECT (b, yo_f64, size, a);
}

/* A part of one matrix fills another, of which a part changes after that.  */
static void
partcopy ()
{
    constexpr int m = 40, n = 9;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t a = arg (f, yo_i32, { m, n });

    val_t x = arg (f, yo_i32, { n, n });

    val_t i = axis (f, n), j = axis (f, n);

    int32_t (*b)[n] = some (yo_i32, m * n), c[n][n];
    yo_buf_t *d = newbuf (yo_i32, { n, n });

    store (x (i, j), a (i + 21, j));

    val_t at = x (axis (f, 5), axis (f, 6) + 3);

    store (at, ~at);

    for (int p = 0; p < n; p++)
    {
        for (int q = 0; q < n; q++)
            c[p][q] = p < 5 && q >= 3 ? ~b[p + 21][q] : b[p + 21][q];
    }

    if (RUN (f, newbuf (yo_i32, { m, n }, b), d))
        EXPECT (d, yo_i32, n * n, c);
}

/* Axes as numbers in several types.  */
static void
value ()
{
    constexpr int m = 9, n = 300, size = m * n;

    for (yo_type_t t :
         { yo_u8, yo_i32, yo_u64, yo_f32, yo_f16, yo_bool, yo_index })
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, t, { m, n });

        val_t i = axis (f, m), j = axis (f, n);
        val_t total = i * i.num (7) + j;
        void *want = allocate (bytes (t, size));
        yo_buf_t *b = newbuf (t, { m, n });

        store (x (i, j), cast (total, t));

        for (int p = 0; p < size; p++)
        {
            uint64_t v = p / n * 7 + p % n;

            save (want, t, p, convert (yo_index, t, { v, 0 }));
        }

        if (!RUN (f, b) || !EXPECT (b, t, size, want))
            printf ("  type 0x%x\n", t);
    }
}

/* yo_bind makes a tensor, which can be used in several ways.  */
static void
bind ()
{
    constexpr int m = 12, n = 26;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { m, n });

    val_t y = arg (f, yo_i32, { n, m });

    val_t z = arg (f, yo_i32, { n });

    val_t i = axis (f, m), j = axis (f, n);
    val_t turned = bind (x (i, j) * x.num (3), { j, i });

    uint32_t (*a)[n] = some (yo_i32, m * n), first[n][m], last[n];
    yo_buf_t *b = newbuf (yo_i32, { n, m }), *c = newbuf (yo_i32, { n });

    store (y, turned + x.num (1));
    store (z (j), turned (j, i.num (5)));

    for (int p = 0; p < n * m; p++)
        first[p / m][p % m] = a[p % m][p / m] * 3 + 1;

    for (int p = 0; p < n; p++)
        last[p] = a[5][p] * 3;

    if (RUN (f, newbuf (yo_i32, { m, n }, a), b, c))
    {
        EXPECT (b, yo_i32, n * m, first);
        EXPECT (c, yo_i32, n, last);
    }
}

/* The most dimensions, some of length 1.  */
static void
rankeight ()
{
    static const dims_t shape = { 2, 1, 3, 2, 1, 2, 3, 5 };
    constexpr int size = 360;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, shape), y = arg (f, yo_f32, shape);
    vals_t all;
    float *a = some (yo_f32, size), want[size];
    yo_buf_t *b = newbuf (yo_f32, shape);

    for (int64_t length : shape)
        all.push_back (axis (f, length));

    store (y.get (all), neg (x.get (all)));

    for (int e = 0; e < size; e++)
        want[e] = -a[e];

    if (RUN (f, newbuf (yo_f32, shape, a), b))
        EXPECT (b, yo_f32, size, want);
}

/* A value that was read before a store keeps the old elements.  */
static void
before ()
{
    constexpr int n = 100;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n });

    val_t y = arg (f, yo_i32, { n });

    val_t i = axis (f, n), old = x (i);
    uint32_t *a = some (yo_i32, n), first[n], last[n];
    yo_buf_t *b = newbuf (yo_i32, { n }, a), *c = newbuf (yo_i32, { n });

    store (old, x.num (6));
    store (y (i), x (i) - old);

    for (int e = 0; e < n; e++)
    {
        first[e] = 6;
        last[e] = 6 - a[e];
    }

    if (RUN (f, b, c))
    {
        EXPECT (b, yo_i32, n, first);
        EXPECT (c, yo_i32, n, last);
    }
}

MAIN (TEST (transposes), TEST (permute), TEST (shifts), TEST (broadcast),
      TEST (fill), TEST (gather), TEST (computed), TEST (parts),
      TEST (partcopy), TEST (value), TEST (bind), TEST (rankeight),
      TEST (before))
