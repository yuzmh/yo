/* update.cc - Updates of elements.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

/* Count N numbers of type T into BINS bins.  */
static void
histogram (yo_type_t t, int64_t n, int64_t bins)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, t, { n });

    val_t y = arg (f, yo_i32, { bins });

    val_t i = axis (f, n), at = cast (x (i), yo_index);
    void *a = allocate (bytes (t, n));
    int32_t *want = allocate (4 * bins);

    for (int64_t j = 0; j < bins; j++)
        want[j] = j;

    yo_buf_t *b = newbuf (yo_i32, { bins }, want);

    update (yo_op_add, y (at), y.num (1));

    for (int64_t j = 0; j < n; j++)
    {
        uint64_t bin = between (0, bins - 1);

        save (a, t, j, { bin, 0 });

        want[bin]++;
    }

    if (!RUN (f, newbuf (t, { n }, a), b) || !EXPECT (b, yo_i32, bins, want))
    {
        long long count = n, size = bins;

        printf ("  %lld numbers in %lld bins\n", count, size);
    }
}

/* Histograms with few and many numbers and bins.  */
static void
histograms ()
{
    histogram (yo_u8, 1, 256);
    histogram (yo_u8, 1000, 256);
    histogram (yo_u8, 1000003, 256);
    histogram (yo_i32, 300000, 1);
    histogram (yo_i32, 300000, 100000);
    histogram (yo_bool, 100001, 2);
}

/* Enough updates of type T with OP for copies of the result that parts of
   the device share: ROWS x N of them into 3 x BINS places.  */
static void
many (yo_type_t t, yo_binop_t op, int64_t n, int64_t rows, int64_t bins)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t p = arg (f, yo_i32, { rows, n }), y = arg (f, t, { 3, bins });

    val_t i = axis (f, rows), j = axis (f, n), at = p (i, j);
    int32_t *place = allocate (4 * rows * n);
    void *want = allocate (bytes (t, 3 * bins));

    for (int64_t x = 0; x < 3 * bins; x++)
        save (want, t, x, { 5, 5 });

    yo_buf_t *b = newbuf (t, { 3, bins }, want);

    /* Every seventh place has no update.  */
    updateif (op, ne (at % 7, at.num (3)),
              y (cast (i % 3, yo_index), cast (at, yo_index)),
              cast (at % 16 + cast (j % 4, yo_i32), t));

    for (int64_t x = 0; x < rows; x++)
    {
        for (int64_t z = 0; z < n; z++)
        {
            int32_t bin = between (0, bins - 1);

            place[x * n + z] = bin;

            if (bin % 7 == 3)
                continue;

            uint64_t v = bin % 16 + z % 4;
            int64_t to = x % 3 * bins + bin;

            long double real = v;

            save (want, t, to, apply2 (op, t, load (want, t, to), { v, real }));
        }
    }

    if (!RUN (f, newbuf (yo_i32, { rows, n }, place), b)
        || !EXPECT (b, t, 3 * bins, want))
        printf ("  operation %u on type 0x%x\n", unsigned (op), t);
}

/* Updates that many parts of the device take from each other.  */
static void
shared ()
{
    for (yo_type_t t : { yo_i32, yo_u32, yo_i64, yo_f32, yo_f64 })
    {
        many (t, yo_op_add, 100003, 5, 11);
        many (t, yo_op_max, 65536, 8, 600);
        many (t, yo_op_min, 77777, 6, 50);
    }

    many (yo_u32, yo_op_xor, 99999, 7, 40);
    many (yo_i32, yo_op_add, 1 << 20, 1, 300);
}

/* N updates with OP on type T, with a value for each index.  */
static void
kind (yo_binop_t op, yo_type_t t, int64_t n)
{
    constexpr int bins = 17;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, t, { n }), y = arg (f, t, { bins });

    val_t p = arg (f, yo_u8, { n }), i = axis (f, n);
    void *a = some (t, n), *want = some (t, bins);
    uint8_t *place = allocate (n);
    yo_buf_t *b = newbuf (t, { bins }, want);

    update (op, y (cast (p (i), yo_index)), x (i));

    for (int64_t j = 0; j < n; j++)
    {
        num_t v = load (a, t, j);

        /* Products of floats need few digits.  */
        if (op == yo_op_mul)
        {
            v.f = between (0, 1) ? 1 : between (0, 1) ? -2 : 0.5;
            save (a, t, j, v);
        }

        place[j] = between (0, bins - 1);

        num_t old = load (want, t, place[j]);

        save (want, t, place[j], apply2 (op, t, old, v));
    }

    if (!RUN (f, newbuf (t, { n }, a), b, newbuf (yo_u8, { n }, place))
        || !NEAR (b, t, bins, want, isreal (t) ? 1e-300 : 0))
    {
        long long count = n;

        printf ("  operation %u with %lld elements of type 0x%x\n",
                unsigned (op), count, t);
    }
}

/* All operations and types.  */
static void
kinds ()
{
    static const yo_type_t types[]
        = { yo_bool, yo_uint (4), yo_i8,  yo_u8,  yo_i16, yo_i32,
            yo_u32,  yo_u64,      yo_f16, yo_f32, yo_f64 };

    for (int op = yo_op_add; op <= yo_op_xor; op++)
    {
        for (yo_type_t t : types)
        {
            /* The operations from "and" on have no floats.  */
            if (!isreal (t) || op < yo_op_and)
                kind (yo_binop_t (op), t, 100);
        }
    }
}

/* Enough for several threads.  */
static void
large ()
{
    static const yo_type_t types[] = { yo_uint (4), yo_i16, yo_i64, yo_f64 };

    for (yo_type_t t : types)
    {
        kind (yo_op_add, t, 200001);
        kind (yo_op_max, t, 200001);
    }
}

/* Each index has a place of its own, or all have the same one.  */
static void
plain ()
{
    constexpr int m = 13, n = 40;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, { m, n });

    val_t y = arg (f, yo_f32, { m, n });

    val_t z = arg (f, yo_f32, { m });

    val_t w = arg (f, yo_f32);
    val_t i = axis (f, m), j = axis (f, n), v = x (i, j);

    float (*a)[n] = some (yo_f32, m * n), (*b)[n] = some (yo_f32, m * n);
    float *c = some (yo_f32, m), d = 3;
    yo_buf_t *p = newbuf (yo_f32, { m, n }, a);
    yo_buf_t *q = newbuf (yo_f32, { m, n }, b);
    yo_buf_t *r = newbuf (yo_f32, { m }, c);
    yo_buf_t *s = newbuf (yo_f32, {}, &d);

    update (yo_op_mul, y (i, j), v);
    update (yo_op_add, z (i), v);
    update (yo_op_add, w, v);

    for (int e = 0; e < m * n; e++)
    {
        b[e / n][e % n] *= a[e / n][e % n];
        c[e / n] += a[e / n][e % n];
        d += a[e / n][e % n];
    }

    if (RUN (f, p, q, r, s))
    {
        NEAR (q, yo_f32, m * n, b, 1e-300);
        NEAR (r, yo_f32, m, c, 1e-300);
        NEAR (s, yo_f32, 1, &d, 1e-300);
    }
}

/* Positions from two axes, as in a transposed convolution.  */
static void
overlap ()
{
    constexpr int m = 90, n = 5, size = m + n - 1;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { m });

    val_t w = arg (f, yo_i32, { n });

    val_t y = arg (f, yo_i32, { size });

    val_t i = axis (f, m), j = axis (f, n);
    uint32_t *a = some (yo_i32, m), *b = some (yo_i32, n), c[size] = { 0 };
    yo_buf_t *d = newbuf (yo_i32, { size });

    store (y, y.num (0));
    update (yo_op_add, y (i + j), x (i) * w (j));

    for (int e = 0; e < m * n; e++)
        c[e / n + e % n] += a[e / n] * b[e % n];

    if (RUN (f, newbuf (yo_i32, { m }, a), newbuf (yo_i32, { n }, b), d))
        EXPECT (d, yo_i32, size, c);
}

/* Without an operation, one of the values stays.  */
static void
collide ()
{
    constexpr int n = 1000, bins = 7;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t y = arg (f, yo_i32, { bins + 1 }), i = axis (f, n);
    int32_t have[bins + 1] = { 0 };
    yo_buf_t *b = newbuf (yo_i32, { bins + 1 }, have);

    store (y (i % i.num (bins)), cast (i, yo_i32) + y.num (bins));

    if (!RUN (f, b))
        return;

    CHECK (bufget (b, have));
    CHECK (have[bins] == 0);

    for (int j = 0; j < bins; j++)
        CHECK (have[j] >= bins && have[j] < n + bins && have[j] % bins == j);
}

/* An update that reads what it changes sees only old elements.  */
static void
readold ()
{
    constexpr int n = 64;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n }), i = axis (f, n);
    val_t half = i / i.num (2);
    uint32_t *a = some (yo_i32, n), b[n];
    yo_buf_t *c = newbuf (yo_i32, { n }, a);

    update (yo_op_add, x (half), x (i));
    memcpy (b, a, sizeof b);

    for (int e = 0; e < n; e++)
        b[e / 2] += a[e];

    if (RUN (f, c))
        EXPECT (c, yo_i32, n, b);
}

/* Types between the powers of two wrap around at their own width.  */
static void
narrow ()
{
    constexpr int n = 41;

    for (yo_type_t t : { yo_sint (3), yo_uint (3), yo_sint (12), yo_uint (12),
                         yo_sint (17), yo_uint (33) })
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, t, { n }), y = arg (f, t, { n });

        val_t i = axis (f, n), at = x (i % i.num (n));
        void *a = some (t, n), *b = some (t, n);
        yo_buf_t *c = newbuf (t, { n }, a);

        update (yo_op_add, at, y (i));
        update (yo_op_min, at, x.num (1));

        for (int64_t j = 0; j < n; j++)
        {
            num_t v = apply2 (yo_op_add, t, load (a, t, j), load (b, t, j));

            save (a, t, j, apply2 (yo_op_min, t, v, { 1, 1 }));
        }

        if (!RUN (f, c, newbuf (t, { n }, b)) || !EXPECT (c, t, n, a))
            printf ("  type 0x%x\n", t);
    }
}

/* A part of one tensor fills another, which an update changes after that.  */
static void
partcopy ()
{
    constexpr int n = 9;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t a = arg (f, yo_i32, { 2 * n });

    val_t x = arg (f, yo_i32, { n }), i = axis (f, n);
    int32_t *b = some (yo_i32, 2 * n), c[n];
    yo_buf_t *d = newbuf (yo_i32, { n });

    store (x (i), a (i + i.num (4)));
    update (yo_op_max, x (i / i.num (2)), x.num (0));

    for (int e = 0; e < n; e++)
        c[e] = e <= (n - 1) / 2 && b[e + 4] < 0 ? 0 : b[e + 4];

    if (RUN (f, newbuf (yo_i32, { 2 * n }, b), d))
        EXPECT (d, yo_i32, n, c);
}

MAIN (TEST (histograms), TEST (shared), TEST (kinds), TEST (large),
      TEST (plain), TEST (overlap), TEST (collide), TEST (readold),
      TEST (narrow), TEST (partcopy))
