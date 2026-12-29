/* matrix.cc - Matrix products.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

/* A product of an M x K and a K x N matrix, or of BATCH of them.  */
struct shape
{
    int64_t batch, m, k, n;
    bool turna, turnb;
};

typedef struct shape shape_t;

/* Return the matrix X, whose rows I and columns J may be swapped by TURN.  */
static val_t
at (val_t x, val_t b, val_t i, val_t j, bool turn)
{
    return turn ? x (b, j, i) : x (b, i, j);
}

/* Add to F an argument of type T for B matrices of M x N, stored as N x
   M with TURN.  */
static val_t
argument (yo_kern_t *f, yo_type_t t, int64_t b, int64_t m, int64_t n, bool turn)
{
    return turn ? arg (f, t, { b, n, m }) : arg (f, t, { b, m, n });
}

/* Return the M x N matrix number C of X without a turn.  */
static num_t *
straight (yo_type_t t, const void *x, int64_t c, int64_t m, int64_t n,
          bool turn)
{
    num_t *y = allocate (sizeof *y * m * n);

    for (int64_t e = 0; e < m * n; e++)
        y[e] = load (x, t, c * m * n + (turn ? e % n * m + e / n : e));

    return y;
}

/* Compute the product WANT of A and B in the type TO.  Integers wrap
   around.  */
static void
reference (const shape_t &s, yo_type_t t, yo_type_t to, const void *a,
           const void *b, void *want)
{
    for (int64_t c = 0; c < s.batch; c++)
    {
        num_t *x = straight (t, a, c, s.m, s.k, s.turna);
        num_t *y = straight (t, b, c, s.k, s.n, s.turnb);

        for (int64_t e = 0; e < s.m * s.n; e++)
        {
            const num_t *p = x + e / s.n * s.k, *q = y + e % s.n;
            double sum = 0;
            uint64_t bits = 0;

            for (int64_t k = 0; k < s.k; k++)
            {
                double u = p[k].f, v = q[k * s.n].f;

                if (isreal (t))
                    sum += u * v;
                else
                    bits += p[k].i * q[k * s.n].i;
            }

            save (want, to, c * s.m * s.n + e, { wrap (to, bits), sum });
        }
    }
}

/* Multiply matrices of type T, with the sum in the type TO.  */
static void
multiply (shape_t s, yo_type_t t, yo_type_t to)
{
    int64_t na = s.batch * s.m * s.k, nb = s.batch * s.k * s.n;
    int64_t nc = s.batch * s.m * s.n;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = argument (f, t, s.batch, s.m, s.k, s.turna);
    val_t y = argument (f, t, s.batch, s.k, s.n, s.turnb);
    val_t z = arg (f, to, { s.batch, s.m, s.n });

    val_t b = axis (f, s.batch), i = axis (f, s.m);
    val_t j = axis (f, s.n), l = axis (f, s.k);
    val_t p = cast (at (x, b, i, l, s.turna), to);
    val_t q = cast (at (y, b, l, j, s.turnb), to);
    void *da = some (t, na), *db = some (t, nb),
         *want = allocate (bytes (to, nc));

    yo_buf_t *ab = newbuf (t, { s.batch, x.dim (1), x.dim (2) }, da);
    yo_buf_t *bb = newbuf (t, { s.batch, y.dim (1), y.dim (2) }, db);
    yo_buf_t *cb = newbuf (to, { s.batch, s.m, s.n });

    store (z (b, i, j), sum (p * q, { l }));
    reference (s, t, to, da, db, want);

    if (!RUN (f, ab, bb, cb) || !NEAR (cb, to, nc, want, 1e-300))
    {
        long long batch = s.batch, m = s.m, k = s.k, n = s.n;

        printf ("  %lld times %lld x %lld x %lld, turned %d %d, 0x%x to 0x%x\n",
                batch, m, k, n, s.turna, s.turnb, t, to);
    }

    yo_buffree (ab);
    yo_buffree (bb);
    yo_buffree (cb);
}

/* Square matrices of small sizes.  */
static void
squares ()
{
    for (int64_t n = 1; n <= 20; n++)
        multiply ({ 1, n, n, n, false, false }, yo_f32, yo_f32);

    for (int64_t n : { 31, 64, 100 })
        multiply ({ 1, n, n, n, false, false }, yo_f32, yo_f32);
}

/* Matrices with long and short sides.  */
static void
oblong ()
{
    static const shape_t shapes[]
        = { { 1, 257, 129, 77, false, false }, { 1, 1, 100, 1, false, false },
            { 1, 1, 33, 65, false, false },    { 1, 65, 33, 1, false, false },
            { 1, 40, 1, 40, false, false },    { 1, 3, 500, 7, false, false },
            { 1, 6, 9, 300, false, false },    { 1, 300, 9, 6, false, false } };

    for (const shape_t &s : shapes)
        multiply (s, yo_f32, yo_f32);
}

/* Large enough for all levels of the cache, and for threads.  */
static void
large ()
{
    multiply ({ 1, 390, 410, 371, false, false }, yo_f32, yo_f32);
}

/* Operands whose rows and columns are swapped.  */
static void
turned ()
{
    for (int i = 1; i < 4; i++)
    {
        bool a = i & 1, b = i & 2;

        multiply ({ 1, 9, 13, 21, a, b }, yo_f32, yo_f32);
        multiply ({ 1, 70, 90, 50, a, b }, yo_f32, yo_f32);
    }
}

/* Many products at once.  */
static void
batches ()
{
    multiply ({ 5, 7, 11, 13, false, false }, yo_f32, yo_f32);
    multiply ({ 3, 50, 60, 70, false, true }, yo_f32, yo_f32);
    multiply ({ 200, 4, 4, 4, false, false }, yo_f32, yo_f32);
}

/* Pairs of types of the operands and of the sum.  */
static void
types ()
{
    static const yo_type_t pairs[][2]
        = { { yo_f64, yo_f64 }, { yo_u8, yo_i32 },  { yo_i8, yo_i32 },
            { yo_i32, yo_i32 }, { yo_f16, yo_f32 }, { yo_bf16, yo_f32 },
            { yo_f16, yo_f16 }, { yo_i16, yo_i64 } };

    for (const auto &pair : pairs)
    {
        multiply ({ 1, 5, 6, 7, false, false }, pair[0], pair[1]);
        multiply ({ 1, 45, 38, 51, false, false }, pair[0], pair[1]);
    }
}

/* z = max (a b + bias, 0) + z, with a view of a larger matrix as a.  */
static void
joined ()
{
    constexpr int m = 37, k = 24, n = 53;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t a = arg (f, yo_f32, { m + 2, k + 3 });

    val_t b = arg (f, yo_f32, { k, n });

    val_t bias = arg (f, yo_f32, { n });

    val_t z = arg (f, yo_f32, { m, n });

    val_t i = axis (f, m), j = axis (f, n), l = axis (f, k);
    val_t part = a (i + 2, l + 1);
    val_t total = sum (part * b (l, j), { l });

    float (*x)[k + 3] = some (yo_f32, (m + 2) * (k + 3));
    float (*y)[n] = some (yo_f32, k * n), *w = some (yo_f32, n);
    float (*c)[n] = some (yo_f32, m * n);
    yo_buf_t *out = newbuf (yo_f32, { m, n }, c);

    total = max (total + bias (j), 0);
    store (z (i, j), total + z (i, j));

    for (int e = 0; e < m * n; e++)
    {
        float s = w[e % n];

        for (int p = 0; p < k; p++)
            s += x[e / n + 2][p + 1] * y[p][e % n];

        c[e / n][e % n] += s > 0 ? s : 0;
    }

    if (RUN (f, newbuf (yo_f32, { m + 2, k + 3 }, x),
             newbuf (yo_f32, { k, n }, y), newbuf (yo_f32, { n }, w), out))
        NEAR (out, yo_f32, m * n, c, 1e-300);
}

/* a b c, with the first product only inside of the kernel, and a square,
   whose operands are the same memory.  */
static void
chain ()
{
    constexpr int n = 34;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t a = arg (f, yo_f64, { n, n });

    val_t z = arg (f, yo_f64, { n, n });

    val_t i = axis (f, n), j = axis (f, n), l = axis (f, n);
    val_t two = bind (sum (a (i, l) * a (l, j), { l }), { i, j });

    shape_t s = { 1, n, n, n, false, false };
    void *x = some (yo_f64, n * n), *y = allocate (8 * n * n),
         *w = allocate (8 * n * n);

    yo_buf_t *out = newbuf (yo_f64, { n, n });

    store (z (i, j), sum (two (i, l) * a (l, j), { l }));
    reference (s, yo_f64, yo_f64, x, x, y);
    reference (s, yo_f64, yo_f64, y, x, w);

    if (RUN (f, newbuf (yo_f64, { n, n }, x), out))
        NEAR (out, yo_f64, n * n, w, 1e-300);
}

/* A matrix and a vector.  */
static void
vector ()
{
    constexpr int m = 129, n = 67;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t a = arg (f, yo_f32, { m, n });

    val_t x = arg (f, yo_f32, { n });

    val_t y = arg (f, yo_f32, { m });

    val_t i = axis (f, m), j = axis (f, n);

    float (*p)[n] = some (yo_f32, m * n), *q = some (yo_f32, n),
          want[m] = { 0 };

    yo_buf_t *out = newbuf (yo_f32, { m });

    store (y (i), sum (a (i, j) * x (j), { j }));

    for (int e = 0; e < m * n; e++)
        want[e / n] += p[e / n][e % n] * q[e % n];

    if (RUN (f, newbuf (yo_f32, { m, n }, p), newbuf (yo_f32, { n }, q), out))
        NEAR (out, yo_f32, m, want, 1e-300);
}

MAIN (TEST (squares), TEST (oblong), TEST (large), TEST (turned),
      TEST (batches), TEST (types), TEST (joined), TEST (chain), TEST (vector))
