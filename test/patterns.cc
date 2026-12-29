/* patterns.cc - What the compiler treats specially.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The compiler has loops of its own for these.  Sizes are chosen so that
   tiles do not fit, and so that some kernels are too small for them.  */

#include "test.h"

/* The softmax of M rows of N numbers, also into the memory of the input.  */
static void
softmax (long long m, long long n, bool inplace)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, { m, n });

    val_t y = inplace ? x : arg (f, yo_f32, { m, n });

    val_t i = axis (f, m), j = axis (f, n), v = x (i, j);
    val_t e = exp (v - reduce (yo_op_max, v, { j }));
    float *a = some (yo_f32, m * n), *want = allocate (bytes (yo_f32, m * n));

    store (y (i, j), e / sum (e, { j }));

    for (int64_t p = 0; p < m; p++)
    {
        double top = -HUGE_VAL, total = 0;

        for (int64_t q = 0; q < n; q++)
        {
            a[p * n + q] *= 0.01f;
            top = std::fmax (top, a[p * n + q]);
        }

        for (int64_t q = 0; q < n; q++)
            total += std::exp (a[p * n + q] - top);

        for (int64_t q = 0; q < n; q++)
            want[p * n + q] = std::exp (a[p * n + q] - top) / total;
    }

    yo_buf_t *in = newbuf (yo_f32, { m, n }, a);
    yo_buf_t *out = inplace ? in : newbuf (yo_f32, { m, n });

    bool good = inplace ? RUN (f, in) : RUN (f, in, out);

    if (!good || !NEAR (out, yo_f32, m * n, want, 1e-5))
        printf ("  %lld x %lld, in place %d\n", m, n, inplace);
}

/* Rows of several lengths, also in place.  */
static void
softmaxes ()
{
    for (bool inplace : { false, true })
    {
        softmax (1, 100, inplace);
        softmax (15, 33, inplace);
        softmax (16, 1, inplace);
        softmax (67, 129, inplace);
        softmax (300, 1000, inplace);
        softmax (20, 5000, inplace);
    }
}

/* Rows of a tensor with three dimensions, less their mean and divided by
   their deviation, and the sum of the squares.  */
static void
normalize ()
{
    constexpr int l = 7, m = 5, n = 41, size = l * m * n;
    constexpr double count = n;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f64, { l, m, n });

    val_t y = arg (f, yo_f64, { l, m, n });

    val_t z = arg (f, yo_f64, { l, m });

    val_t h = axis (f, l), i = axis (f, m), j = axis (f, n), v = x (h, i, j);
    val_t d = v - sum (v, { j }) / count;
    val_t squares = sum (d * d, { j });

    store (y (h, i, j), d / sqrt (squares / count + 1.0));
    store (z (h, i), squares);

    double *a = some (yo_f64, size), *want = allocate (bytes (yo_f64, size));
    double sums[l * m] = {};

    for (int p = 0; p < l * m; p++)
    {
        double mean = 0;

        for (int q = 0; q < n; q++)
            mean += a[p * n + q] / n;

        for (int q = 0; q < n; q++)
            sums[p] += std::pow (a[p * n + q] - mean, 2);

        for (int q = 0; q < n; q++)
            want[p * n + q]
                = (a[p * n + q] - mean) / std::sqrt (sums[p] / n + 1);
    }

    yo_buf_t *b = newbuf (yo_f64, { l, m, n }), *c = newbuf (yo_f64, { l, m });

    if (RUN (f, newbuf (yo_f64, { l, m, n }, a), b, c))
    {
        NEAR (b, yo_f64, size, want, 1e-9);
        NEAR (c, yo_f64, l * m, sums, 1e-9);
    }
}

/* A matrix times a vector.  */
static void
matvec (yo_type_t t, long long m, long long n)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t a = arg (f, t, { m, n }), x = arg (f, t, { n });

    val_t y = arg (f, t, { m });

    val_t i = axis (f, m), j = axis (f, n);

    store (y (i), sum (a (i, j) * x (j), { j }));

    void *p = some (t, m * n), *q = some (t, n),
         *want = allocate (bytes (t, m));

    for (int64_t r = 0; r < m; r++)
    {
        num_t total = { 0, 0 };

        for (int64_t c = 0; c < n; c++)
        {
            num_t term
                = apply2 (yo_op_mul, t, load (p, t, r * n + c), load (q, t, c));

            total = apply2 (yo_op_add, t, total, term);
        }

        save (want, t, r, total);
    }

    yo_buf_t *b = newbuf (t, { m });

    if (!RUN (f, newbuf (t, { m, n }, p), newbuf (t, { n }, q), b)
        || !NEAR (b, t, m, want, isreal (t) ? 1e-3 : 0))
        printf ("  %lld x %lld of type 0x%x\n", m, n, t);
}

/* Matrices times vectors of several types and sizes.  */
static void
matvecs ()
{
    for (yo_type_t t : { yo_f32, yo_f64, yo_i32, yo_u8 })
    {
        for (int64_t m : { 1, 4, 7, 130 })
        {
            for (int64_t n : { 31, 32, 45, 300 })
                matvec (t, m, n);
        }
    }
}

/* A stencil in a box, so that only the border is copied in each iteration.  */
static void
border (long long steps)
{
    constexpr int l = 9, m = 12, n = 31, size = l * m * n;
    constexpr int row = m * n;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { l, m, n });

    loop (f, steps);

    val_t h = axis (f, l - 3), i = axis (f, m - 2);
    val_t j = axis (f, n - 5);

    store (x (h + 1, i + 2, j + 3), x (h, i, j) + x (h + 3, i + 1, j + 5) * 3);
    yo_endloop (f);

    uint32_t *a = some (yo_i32, size), now[size], next[size];

    memcpy (now, a, sizeof now);

    for (int64_t step = 0; step < steps; step++)
    {
        memcpy (next, now, sizeof next);

        for (int p = 0; p < l - 3; p++)
            for (int q = 0; q < m - 2; q++)
                for (int r = 0; r < n - 5; r++)
                    next[(p + 1) * row + (q + 2) * n + r + 3]
                        = now[p * row + q * n + r]
                          + 3 * now[(p + 3) * row + (q + 1) * n + r + 5];

        memcpy (now, next, sizeof now);
    }

    yo_buf_t *b = newbuf (yo_i32, { l, m, n }, a);

    if (!RUN (f, b) || !EXPECT (b, yo_i32, size, now))
        printf ("  %lld steps\n", steps);
}

/* A stencil with one, two and five steps.  */
static void
borders ()
{
    for (int64_t steps : { 1, 2, 5 })
        border (steps);
}

/* Many updates of few elements, with two axes and something left over.  */
static void
manyupdates (yo_binop_t op, yo_type_t t)
{
    constexpr int m = 1003, n = 101, size = m * n, bins = 13;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, t, { m, n }), y = arg (f, t, { 2, bins });

    val_t i = axis (f, m), j = axis (f, n);

    update (op, y (i % 2, (i + j) % bins), x (i, j));

    void *a = some (t, size), *want = some (t, 2 * bins);

    for (int e = 0; isreal (t) && e < size; e++)
    {
        long double v = between (-50, 50);

        save (a, t, e, { 0, v });
    }

    yo_buf_t *b = newbuf (t, { 2, bins }, want);

    for (int p = 0; p < m; p++)
    {
        for (int q = 0; q < n; q++)
        {
            int to = p % 2 * bins + (p + q) % bins;

            save (want, t, to,
                  apply2 (op, t, load (want, t, to), load (a, t, p * n + q)));
        }
    }

    if (!RUN (f, newbuf (t, { m, n }, a), b)
        || !NEAR (b, t, 2 * bins, want, isreal (t) ? 1e-3 : 0))
        printf ("  operation %d on type 0x%x\n", op, t);
}

/* Sums, minima, maxima, products and xor of many updates.  */
static void
updates ()
{
    for (yo_binop_t op : { yo_op_add, yo_op_min, yo_op_max })
    {
        for (yo_type_t t : { yo_f32, yo_f64, yo_i32, yo_u8, yo_i64 })
            manyupdates (op, t);
    }

    manyupdates (yo_op_mul, yo_i32);
    manyupdates (yo_op_xor, yo_u16);
}

/* The largest and smallest number of rows, which may have a NaN.  */
static void
extremes ()
{
    constexpr int m = 40, n = 77;

    for (yo_type_t t : { yo_f32, yo_f64 })
    {
        for (yo_binop_t op : { yo_op_max, yo_op_min })
        {
            yo_kern_t *f = yo_kernel (ctx, nullptr);
            val_t x = arg (f, t, { m, n });

            val_t y = arg (f, t, { m });

            val_t i = axis (f, m), j = axis (f, n);

            store (y (i), reduce (op, x (i, j), { j }));

            void *a = some (t, m * n), *want = allocate (bytes (t, m));

            for (int p = 0; p < m; p += 3)
                save (a, t, p * n + between (0, n - 1), { 0, NAN });

            for (int p = 0; p < m; p++)
            {
                num_t best = load (a, t, p * n);

                for (int q = 1; q < n; q++)
                    best = apply2 (op, t, best, load (a, t, p * n + q));

                save (want, t, p, best);
            }

            yo_buf_t *b = newbuf (t, { m });

            if (RUN (f, newbuf (t, { m, n }, a), b))
                EXPECT (b, t, m, want);
        }
    }
}

/* Products of matrices with single bits.  TURNED says whether the sum runs
   along the rows of B, and FLIP counts equal bits.  */
static void
bitproduct (yo_type_t to, long long m, long long z, long long n, bool turned,
            bool flip)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    dims_t shape = { turned ? n : z, turned ? z : n };
    val_t a = arg (f, yo_bool, { m, z });

    val_t b = arg (f, yo_bool, shape);
    val_t c = arg (f, to, { m, n });

    val_t i = axis (f, m), j = axis (f, n), l = axis (f, z);
    val_t x = a (i, l), y = turned ? b (j, l) : b (l, j);
    val_t v = flip ? cast (~(x ^ y), to) : cast (x, to) * cast (y, to);

    store (c (i, j), sum (v, { l }));

    void *p = some (yo_bool, m * z), *q = some (yo_bool, n * z);
    void *want = allocate (bytes (to, m * n));

    for (int64_t r = 0; r < m; r++)
    {
        for (int64_t s = 0; s < n; s++)
        {
            uint64_t total = 0;

            for (int64_t e = 0; e < z; e++)
            {
                int64_t at = turned ? s * z + e : e * n + s;
                bool u = load (p, yo_bool, r * z + e).i & 1;
                bool w = load (q, yo_bool, at).i & 1;

                total += flip ? u == w : u && w;
            }

            save (want, to, r * n + s, { total, 0 });
        }
    }

    yo_buf_t *out = newbuf (to, { m, n });

    if (!RUN (f, newbuf (yo_bool, { m, z }, p), newbuf (yo_bool, shape, q), out)
        || !EXPECT (out, to, m * n, want))
        printf ("  %lld x %lld x %lld, turned %d, flip %d, type 0x%x\n", m, z,
                n, turned, flip, to);
}

/* Products of bits, turned or not, with and or with equal bits.  */
static void
bitproducts ()
{
    for (bool turned : { false, true })
    {
        for (bool flip : { false, true })
        {
            bitproduct (yo_u32, 17, 128, 64, turned, flip);
            bitproduct (yo_u32, 40, 2048, 128, turned, flip);
            bitproduct (yo_u8, 9, 64, 192, turned, flip);
            bitproduct (yo_u64, 12, 192, 65, turned, flip);
            bitproduct (yo_u32, 64, 100, 64, turned, flip);
            bitproduct (yo_u32, 33, 50, 128, turned, flip);
        }
    }
}

/* Bits that come from numbers, and choose between numbers.  */
static void
masks (yo_type_t t, long long m, long long n)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, t, { m, n }), y = arg (f, t, { m, n });

    val_t below = arg (f, yo_bool, { m, n }), z = arg (f, t, { m, n });

    val_t i = axis (f, m), j = axis (f, n);
    val_t old = below (i, j);

    store (z (i, j), select (old, x (i, j), y (i, j)));
    store (below (i, j), x (i, j) < y (i, j));

    int64_t size = m * n;
    void *a = some (t, size), *b = some (t, size), *c = some (yo_bool, size);
    void *wantbelow = allocate (bytes (yo_bool, size)),
         *wantz = allocate (bytes (t, size));

    for (int64_t e = 0; e < size; e++)
    {
        save (wantz, t, e, load (load (c, yo_bool, e).i & 1 ? a : b, t, e));
        save (wantbelow, yo_bool, e,
              apply2 (yo_op_lt, t, load (a, t, e), load (b, t, e)));
    }

    yo_buf_t *bits = newbuf (yo_bool, { m, n }, c);
    yo_buf_t *out = newbuf (t, { m, n });

    if (!RUN (f, newbuf (t, { m, n }, a), newbuf (t, { m, n }, b), bits, out)
        || !EXPECT (bits, yo_bool, size, wantbelow)
        || !EXPECT (out, t, size, wantz))
        printf ("  %lld x %lld of type 0x%x\n", m, n, t);
}

/* Masks of several types and lengths.  */
static void
allmasks ()
{
    for (yo_type_t t : { yo_f32, yo_f64, yo_i8, yo_u16, yo_i64 })
    {
        for (int64_t n : { 40, 64, 77, 200, 1000, 70001 })
            masks (t, 1, n);

        for (int64_t n : { 64, 72, 77, 136 })
            masks (t, 5, n);
    }
}

/* Make V element I of the memory P of type T.  */
static void
setint (void *p, yo_type_t t, int64_t i, int64_t v)
{
    long double x = v;

    save (p, t, i, { wrap (t, v), x });
}

/* Products so large that one operand is copied to panels.  TURNED says
   whether the sum runs along the rows of B, and MORE adds a bias.  */
static void
largeproduct (yo_type_t t, yo_type_t to, long long m, long long z, long long n,
              bool turned, bool more)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    dims_t shape = { turned ? n : z, turned ? z : n };
    val_t a = arg (f, t, { m, z });

    val_t b = arg (f, t, shape);
    val_t c = arg (f, to, { m, n }), d = arg (f, to, { n });

    val_t i = axis (f, m), j = axis (f, n), l = axis (f, z);
    val_t y = turned ? b (j, l) : b (l, j);
    val_t v = sum (cast (a (i, l), to) * cast (y, to), { l });

    store (c (i, j), more ? max (v + d (j), 0) : v);

    /* Small whole numbers, whose sums have no error.  */
    int *p = allocate (4 * m * z), *q = allocate (4 * n * z);
    int *r = allocate (4 * n * m);
    void *x = allocate (bytes (t, m * z)), *w = allocate (bytes (t, n * z));
    void *bias = allocate (bytes (to, n)), *want = allocate (bytes (to, m * n));

    for (int64_t e = 0; e < m * z; e++)
        setint (x, t, e, p[e] = between (-9, 9));

    for (int64_t e = 0; e < n * z; e++)
        setint (w, t, e, q[e] = between (-9, 9));

    for (int64_t e = 0; e < n; e++)
        setint (bias, to, e, e % 7 - 3);

    for (int64_t e = 0; e < m; e++)
    {
        int *row = r + e * n;

        for (int64_t u = 0; u < z; u++)
        {
            for (int64_t g = 0; g < n; g++)
                row[g] += p[e * z + u] * q[turned ? g * z + u : u * n + g];
        }

        for (int64_t g = 0; g < n; g++)
        {
            int64_t biased = row[g] + g % 7 - 3;

            if (more)
                setint (want, to, e * n + g, biased > 0 ? biased : 0);
            else
                setint (want, to, e * n + g, row[g]);
        }
    }

    yo_buf_t *out = newbuf (to, { m, n });

    if (!RUN (f, newbuf (t, { m, z }, x), newbuf (t, shape, w), out,
              newbuf (to, { n }, bias))
        || !EXPECT (out, to, m * n, want))
        printf ("  %lld x %lld x %lld, turned %d, more %d, type 0x%x\n", m, z,
                n, turned, more, t);
}

/* Large products, turned or not, with a bias or not.  */
static void
largeproducts ()
{
    for (bool turned : { false, true })
    {
        for (bool more : { false, true })
        {
            largeproduct (yo_f32, yo_f32, 300, 700, 512, turned, more);
            largeproduct (yo_f32, yo_f32, 257, 256, 1040, turned, more);
            largeproduct (yo_f64, yo_f64, 256, 515, 264, turned, more);
        }
    }

    largeproduct (yo_i8, yo_i32, 259, 1025, 1040, false, false);
    largeproduct (yo_f32, yo_f32, 1001, 1100, 272, false, false);
}

/* The products of an attention: the weights have two dimensions for the
   results, or for the sum.  */
static void
headproducts ()
{
    constexpr int m = 260, d = 512, h = 4, e = 128, size = d * h * e;

    for (bool joins : { false, true })
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);

        val_t a
            = joins ? arg (f, yo_f32, { m, h, e }) : arg (f, yo_f32, { m, d });

        val_t w = joins ? arg (f, yo_f32, { h, e, d })
                        : arg (f, yo_f32, { d, h, e });

        val_t c
            = joins ? arg (f, yo_f32, { m, d }) : arg (f, yo_f32, { m, h, e });

        val_t i = axis (f, m), j = axis (f, d);
        val_t g = axis (f, h), k = axis (f, e);

        if (joins)
            store (c (i, j),
                   sum (max (a (i, g, k), 0) * w (g, k, j), { g, k }));
        else
            store (c (i, g, k), sum (a (i, j) * w (j, g, k), { j }));

        /* Both are the product of an M x D and a D x D matrix.  */
        static_assert (h * e == d);
        float *x = allocate (bytes (yo_f32, m * d));
        float *y = allocate (bytes (yo_f32, size));
        float *want = allocate (bytes (yo_f32, m * d));

        for (int64_t p = 0; p < m * d; p++)
            x[p] = between (-9, 9);

        for (int64_t p = 0; p < size; p++)
            y[p] = between (-9, 9);

        for (int64_t p = 0; p < m; p++)
        {
            for (int64_t q = 0; q < d; q++)
            {
                float v = x[p * d + q];

                if (joins && v < 0)
                    continue;

                for (int64_t r = 0; r < d; r++)
                    want[p * d + r] += v * y[q * d + r];
            }
        }

        yo_buf_t *out
            = joins ? newbuf (yo_f32, { m, d }) : newbuf (yo_f32, { m, h, e });

        yo_buf_t *in = joins ? newbuf (yo_f32, { m, h, e }, x)
                             : newbuf (yo_f32, { m, d }, x);

        yo_buf_t *weights = joins ? newbuf (yo_f32, { h, e, d }, y)
                                  : newbuf (yo_f32, { d, h, e }, y);

        if (RUN (f, in, weights, out))
            EXPECT (out, yo_f32, m * d, want);
    }
}

/* Transpositions in squares, whose sizes are no multiples of a cache line.  */
static void
turn (yo_type_t t, long long m, long long n)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t a = arg (f, t, { m, n }), c = arg (f, t, { n, m });

    val_t i = axis (f, m), j = axis (f, n);

    store (c (j, i), a (i, j));

    void *x = allocate (bytes (t, m * n)), *want = allocate (bytes (t, m * n));

    for (int64_t p = 0; p < m; p++)
    {
        for (int64_t q = 0; q < n; q++)
        {
            int64_t v = (p * 31 + q * 7) % 251;

            setint (x, t, p * n + q, v);
            setint (want, t, q * m + p, v);
        }
    }

    yo_buf_t *out = newbuf (t, { n, m });

    if (!RUN (f, newbuf (t, { m, n }, x), out) || !EXPECT (out, t, m * n, want))
        printf ("  %lld x %lld\n", m, n);
}

/* Transpositions of several sizes.  */
static void
turns ()
{
    turn (yo_f32, 1003, 1201);
    turn (yo_f32, 1024, 33);
    turn (yo_f32, 40, 1027);
    turn (yo_f64, 777, 600);
    turn (yo_u8, 1001, 131);
    turn (yo_u8, 640, 1000);
    turn (yo_u16, 517, 523);
}

/* A launch with the buffers of the last one skips the checks.  It must not
   use memory that is gone, or miss that a buffer changed.  */
static void
launchagain ()
{
    constexpr int n = 5000;
    yo_kern_t *f = yo_kernel (ctx, nullptr), *big = yo_kernel (ctx, nullptr);
    val_t a = arg (f, yo_i32, { n }), c = arg (f, yo_i32, { n });

    val_t i = axis (f, n);

    store (c (i), a (i) + a.num (1));

    /* Its temporary values need more memory than those before.  */
    val_t d = arg (big, yo_i32, { n }), e = arg (big, yo_i32, { n });

    val_t j = axis (big, n), l = axis (big, n);
    val_t t = bind (d (j) * d.num (3), { j });

    store (e (l), t (l) + t (l.num (n - 1) - l));

    int32_t x[n], want[n], twice[n];

    for (int round = 0; round < 4; round++)
    {
        for (int p = 0; p < n; p++)
        {
            x[p] = p * (round + 1);
            want[p] = x[p] + 1;
        }

        for (int p = 0; p < n; p++)
            twice[p] = 3 * (x[p] + x[n - 1 - p]);

        yo_buf_t *in = newbuf (yo_i32, { n }, x);
        yo_buf_t *out = newbuf (yo_i32, { n });

        yo_buf_t *other = newbuf (yo_i32, { n });

        for (int time = 0; time < 3; time++)
        {
            if (RUN (f, in, out))
                EXPECT (out, yo_i32, n, want);

            if (RUN (big, in, other))
                EXPECT (other, yo_i32, n, twice);
        }

        /* These are errors, also right after a launch that worked.  */
        CHECK (!launch (f, { in, in }));
        CHECK (!launch (f, { in }));

        if (RUN (f, in, out))
            EXPECT (out, yo_i32, n, want);

        yo_buffree (in);
        yo_buffree (out);
        yo_buffree (other);
    }
}

/* Fill P with numbers of type T, often the largest and the smallest ones.  */
static void
extreme (void *p, yo_type_t t, int64_t n)
{
    int width = yo_width (t);
    int64_t low = hassign (t) ? -(INT64_C (1) << (width - 1)) : 0;
    int64_t high = low + (INT64_C (1) << width) - 1;

    for (int64_t i = 0; i < n; i++)
    {
        int kind = between (0, 3);

        setint (p, t, i,
                kind == 0   ? low
                : kind == 1 ? high
                            : between (-128, 255));
    }
}

/* The product of an M x Z matrix of A and a Z x N matrix of B, whose sums
   have 32 bits.  */
static void
smallproduct (yo_type_t a, yo_type_t b, long long m, long long z, long long n)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, a, { m, z }), y = arg (f, b, { z, n });

    val_t c = arg (f, yo_i32, { m, n });

    val_t i = axis (f, m), j = axis (f, n), l = axis (f, z);

    store (c (i, j),
           sum (cast (x (i, l), yo_i32) * cast (y (l, j), yo_i32), { l }));

    void *p = allocate (bytes (a, m * z)), *q = allocate (bytes (b, z * n));
    uint32_t *want = allocate (4 * m * n);

    extreme (p, a, m * z);
    extreme (q, b, z * n);

    for (int64_t r = 0; r < m; r++)
    {
        for (int64_t e = 0; e < z; e++)
        {
            for (int64_t u = 0; u < n; u++)
                want[r * n + u]
                    += load (p, a, r * z + e).i * load (q, b, e * n + u).i;
        }
    }

    yo_buf_t *out = newbuf (yo_i32, { m, n });

    if (!RUN (f, newbuf (a, { m, z }, p), newbuf (b, { z, n }, q), out)
        || !EXPECT (out, yo_i32, m * n, want))
        printf ("  %lld x %lld x %lld, 0x%x and 0x%x\n", m, z, n, a, b);
}

/* Products of small integers in several shapes and types.  */
static void
smallproducts ()
{
    static const int64_t shapes[][3]
        = { { 6, 2, 16 },   { 13, 65, 48 },   { 64, 64, 64 },
            { 49, 33, 41 }, { 200, 515, 64 }, { 200, 1301, 272 } };

    for (const auto &[m, z, n] : shapes)
    {
        smallproduct (yo_i8, yo_i8, m, z, n);
        smallproduct (yo_u8, yo_i8, m, z, n);
        smallproduct (yo_u8, yo_u8, m, z, n);
        smallproduct (yo_i16, yo_i16, m, z, n);
        smallproduct (yo_u16, yo_i16, m, z, n);
        smallproduct (yo_i16, yo_i8, m, z, n);
    }
}

/* Results that are too large for the caches, which are written past them.
   The next step reads them at once.  */
static void
hugeresults ()
{
    constexpr int n = 6'000'011, m = 3001, z = 2003;
    float *x = allocate (4 * n), *want = allocate (4 * n);

    for (int i = 0; i < n; i++)
    {
        x[i] = i % 1021;
        want[i] = i % 1021 * 3 + 2;
    }

    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t a = arg (f, yo_f32, { n }), b = arg (f, yo_f32, { n });

    val_t c = arg (f, yo_f32, { 1 }), o = axis (f, 1);
    val_t i = axis (f, n), j = axis (f, n);

    store (b (i), a (i) * a.num (3) + a.num (2));
    store (c (o), reduce (yo_op_max, b (j), { j }));

    yo_buf_t *in = newbuf (yo_f32, { n }, x);
    yo_buf_t *out = newbuf (yo_f32, { n });

    yo_buf_t *top = newbuf (yo_f32, { 1 });

    float most = 1020 * 3 + 2;

    for (int time = 0; time < 3; time++)
    {
        if (RUN (f, in, out, top))
        {
            EXPECT (out, yo_f32, n, want);
            EXPECT (top, yo_f32, 1, &most);
        }
    }

    turn (yo_f32, m, z);
    turn (yo_f32, 4096, 1200);
    turn (yo_u8, 6007, 4099);
}

/* Products and sums whose sizes do not fit the tiles, also with something
   added to the old result, and with a function of the sum.  */
static void
oddtiles ()
{
    static const int64_t shapes[][3]
        = { { 1, 7, 3 },      { 5, 1, 9 },      { 33, 40, 65 },
            { 130, 17, 258 }, { 255, 64, 257 }, { 301, 90, 1001 },
            { 1024, 33, 700 } };

    for (const auto &[m, z, n] : shapes)
    {
        float *a = allocate (4 * m * z), *b = allocate (4 * z * n);
        float *c = allocate (4 * m * n), *plain = allocate (4 * m * n);
        float *more = allocate (4 * m * n), *rows = allocate (4 * m);

        for (int64_t e = 0; e < m * z; e++)
            a[e] = between (-4, 4);

        for (int64_t e = 0; e < z * n; e++)
            b[e] = between (-4, 4);

        for (int64_t e = 0; e < m * n; e++)
            c[e] = between (-9, 9);

        for (int64_t i = 0; i < m; i++)
        {
            for (int64_t j = 0; j < n; j++)
            {
                float total = 0;

                for (int64_t l = 0; l < z; l++)
                    total += a[i * z + l] * b[l * n + j];

                int64_t e = i * n + j;

                plain[e] = fmaxf (total, 0) + 1;
                more[e] = c[e] + total;
                rows[i] += plain[e];
            }
        }

        /* The third product has the columns of the second matrix in its rows.
         */
        for (int kind = 0; kind < 3; kind++)
        {
            yo_kern_t *f = yo_kernel (ctx, nullptr);
            val_t x = arg (f, yo_f32, { m, z });

            val_t y = arg (f, yo_f32, { z, n });

            val_t r = arg (f, yo_f32, { m, n }), s = arg (f, yo_f32, { m });

            val_t i = axis (f, m), j = axis (f, n), l = axis (f, z);
            val_t turned = y;

            if (kind == 2)
            {
                val_t v = var (f, yo_f32, { n, z });

                store (v (j, l), y (l, j));
                turned = v;
            }

            val_t total = sum (
                x (i, l) * (kind == 2 ? turned (j, l) : y (l, j)), { l });

            if (kind == 1)
                store (r (i, j), r (i, j) + total);
            else
                store (r (i, j), max (total, 0) + 1);

            store (s (i), sum (r (i, j), { j }));

            yo_buf_t *out = newbuf (yo_f32, { m, n }, c);
            yo_buf_t *sums = newbuf (yo_f32, { m });

            RUN (f, newbuf (yo_f32, { m, z }, a), newbuf (yo_f32, { z, n }, b),
                 out, sums);

            EXPECT (out, yo_f32, m * n, kind == 1 ? more : plain);

            if (kind != 1)
                EXPECT (sums, yo_f32, m, rows);
        }

        turn (yo_f32, m, n);
        turn (yo_f64, n, m);
    }
}

MAIN (TEST (softmaxes), TEST (normalize), TEST (matvecs), TEST (borders),
      TEST (updates), TEST (extremes), TEST (bitproducts), TEST (allmasks),
      TEST (largeproducts), TEST (headproducts), TEST (turns),
      TEST (launchagain), TEST (smallproducts), TEST (hugeresults),
      TEST (oddtiles))
