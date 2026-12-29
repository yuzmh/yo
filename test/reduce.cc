/* reduce.cc - Reductions.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

static const yo_binop_t ops[] = { yo_op_add, yo_op_mul, yo_op_min, yo_op_max,
                                  yo_op_and, yo_op_or,  yo_op_xor };

/* Return N elements for a reduction with OP that floats do without
   rounding.  */
static void *
input (yo_binop_t op, yo_type_t t, int64_t n)
{
    void *p = some (t, n);

    for (int64_t i = 0; i < n && isreal (t); i++)
    {
        long double x = between (0, 1);

        /* Large products and sums of small floats have too many digits.  */
        if (op == yo_op_mul)
            x = between (0, 20) ? 1 : between (0, 1) ? 2 : -0.5;

        if (op < yo_op_min)
            save (p, t, i, { 0, x });
    }

    return p;
}

/* All elements of a row become one.  */
static void
whole (yo_binop_t op, yo_type_t t, long long n)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, t, { n }), y = arg (f, t);
    val_t i = axis (f, n);
    void *a = input (op, t, n), *want = allocate (bytes (t, 1));
    yo_buf_t *b = newbuf (t, {}), *c = newbuf (t, { n }, a);
    num_t total = load (a, t, 0);

    store (y, reduce (op, x (i), { i }));

    for (int64_t j = 1; j < n; j++)
        total = apply2 (op, t, total, load (a, t, j));

    save (want, t, 0, total);

    /* The order of the two zeros is not defined.  */
    if (!RUN (f, c, b) || !NEAR (b, t, 1, want, isreal (t) ? 1e-300 : 0))
        printf ("  operation %d of %lld elements of type 0x%x\n", op, n, t);

    yo_buffree (b);
    yo_buffree (c);
}

/* All operations on all types.  */
static void
kinds ()
{
    static const yo_type_t types[]
        = { yo_bool, yo_i8,  yo_u8,  yo_i16, yo_i32,
            yo_u32,  yo_i64, yo_f16, yo_f32, yo_f64 };

    for (yo_binop_t op : ops)
    {
        for (yo_type_t t : types)
        {
            /* Floats have no operations on bits.  */
            if (!isreal (t) || op < yo_op_and)
                whole (op, t, t == yo_f16 ? 203 : 1003);
        }
    }
}

/* Rows of lengths around the sizes of vectors.  */
static void
sizes ()
{
    for (int64_t n : { 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 64, 65, 127, 129,
                       255, 4095, 4097 })
    {
        whole (yo_op_add, yo_f32, n);
        whole (yo_op_min, yo_i16, n);
    }
}

/* Large ones run on several threads.  */
static void
large ()
{
    for (int64_t n : { (1 << 17) - 1, 1 << 17, (1 << 17) + 1, 1000003 })
    {
        whole (yo_op_add, yo_f32, n);
        whole (yo_op_add, yo_i64, n);
        whole (yo_op_xor, yo_u8, n);
        whole (yo_op_max, yo_f64, n);
    }
}

/* Each set of the axes of a tensor with three dimensions.  */
static void
axes (int set, const dims_t &dims)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, dims), i[3];
    vals_t in, out;
    dims_t kept;
    int64_t n = product (dims);
    float *a = some (yo_f32, n);

    for (int d = 0; d < 3; d++)
    {
        i[d] = axis (f, dims[d]);

        if (set >> d & 1)
        {
            in.push_back (i[d]);
        }
        else
        {
            kept.push_back (dims[d]);
            out.push_back (i[d]);
        }
    }

    int64_t m = product (kept);
    float *want = allocate (bytes (yo_f32, m));
    val_t y = arg (f, yo_f32, kept);
    yo_buf_t *b = newbuf (yo_f32, kept);
    val_t v = reduce (yo_op_add, x (i[0], i[1], i[2]), in);

    store (out.empty () ? y : y.get (out), v);

    for (int64_t e = 0; e < n; e++)
    {
        int64_t at[3]
            = { e / dims[2] / dims[1], e / dims[2] % dims[1], e % dims[2] };

        int64_t place = 0;

        for (int d = 0; d < 3; d++)
            place = set >> d & 1 ? place : place * dims[d] + at[d];

        want[place] += a[e];
    }

    if (!RUN (f, newbuf (yo_f32, dims, a), b)
        || !NEAR (b, yo_f32, m, want, 1e-300))
    {
        long long p = dims[0], q = dims[1], r = dims[2];

        printf ("  axes %d of %lld x %lld x %lld\n", set, p, q, r);
    }
}

/* Tensors of several shapes, with all sets of axes.  */
static void
several ()
{
    static const dims_t shapes[]
        = { { 3, 5, 7 }, { 16, 8, 32 }, { 33, 1, 17 }, { 61, 40, 53 } };

    for (const dims_t &dims : shapes)
    {
        for (int set = 1; set < 8; set++)
            axes (set, dims);
    }
}

/* A reduction inside of another, used twice: the variance of rows.  */
static void
nested ()
{
    constexpr int m = 14, n = 64;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f64, { m, n });

    val_t y = arg (f, yo_f64, { m });

    val_t i = axis (f, m), j = axis (f, n), v = x (i, j);
    val_t count = x.num (n), mean = sum (v, { j }) / count;
    val_t far = v - mean;

    double (*a)[n] = some (yo_f64, m * n), want[m];
    yo_buf_t *b = newbuf (yo_f64, { m });

    store (y (i), sum (far * far, { j }) / count);

    for (int p = 0; p < m; p++)
    {
        double total = 0, squares = 0;

        for (int q = 0; q < n; q++)
            total += a[p][q];

        for (int q = 0; q < n; q++)
            squares += (a[p][q] - total / n) * (a[p][q] - total / n);

        want[p] = squares / n;
    }

    if (RUN (f, newbuf (yo_f64, { m, n }, a), b))
        NEAR (b, yo_f64, m, want, 1e-14);
}

/* A number that does not depend on the axis counts for each index.  */
static void
unused ()
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { 6 });

    val_t y = arg (f, yo_i32);
    val_t z = arg (f, yo_i32, { 6 }), i = axis (f, 6);
    val_t j = axis (f, 10);
    int32_t a[6] = { 1, -2, 3, 4, 5, 6 }, total = 0, each[6];
    yo_buf_t *b = newbuf (yo_i32, {}), *c = newbuf (yo_i32, { 6 });

    store (y, sum (x (i), { i, j }));
    store (z (i), sum (x (i), { j }));

    for (int e = 0; e < 6; e++)
    {
        total += 10 * a[e];
        each[e] = 10 * a[e];
    }

    if (RUN (f, newbuf (yo_i32, { 6 }, a), b, c))
    {
        EXPECT (b, yo_i32, 1, &total);
        EXPECT (c, yo_i32, 6, each);
    }
}

/* NaN in one element goes to the minimum and the maximum.  */
static void
nans ()
{
    constexpr int n = 77;

    for (int at = 0; at < n; at += 19)
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, yo_f32, { n }), i = axis (f, n);
        val_t y = arg (f, yo_f32);
        val_t z = arg (f, yo_f32);
        float *a = some (yo_f32, n), want = NAN;
        yo_buf_t *b = newbuf (yo_f32, {}), *c = newbuf (yo_f32, {});

        a[at] = NAN;
        store (y, reduce (yo_op_min, x (i), { i }));
        store (z, reduce (yo_op_max, x (i), { i }));

        if (RUN (f, newbuf (yo_f32, { n }, a), b, c))
        {
            EXPECT (b, yo_f32, 1, &want);
            EXPECT (c, yo_f32, 1, &want);
        }
    }
}

/* The position of the largest element, by two reductions.  */
static void
argmax ()
{
    constexpr int n = 501;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, { n }), i = axis (f, n);
    val_t y = arg (f, yo_index), v = x (i);
    val_t top = reduce (yo_op_max, v, { i }), number = cast (i, yo_i64);
    val_t at = select (eq (v, top), number, number.num (n));
    float *a = some (yo_f32, n);
    int64_t want = 0;
    yo_buf_t *b = newbuf (yo_index, {});

    store (y, cast (reduce (yo_op_min, at, { i }), yo_index));

    for (int e = 0; e < n; e++)
        want = a[e] > a[want] ? e : want;

    if (RUN (f, newbuf (yo_f32, { n }, a), b))
        EXPECT (b, yo_index, 1, &want);
}

/* Sums of the position itself, which pieces and lanes have to keep.  */
static void
positions ()
{
    constexpr int64_t rows = 3;

    for (bool isopen : { false, true })
    {
        for (int64_t n : { 1, 40, 700, 9001, 300007 })
        {
            yo_kern_t *f = yo_kernel (ctx, nullptr);
            int64_t length = isopen ? yo_dyn (f) : n;
            val_t x = arg (f, yo_i32, { rows, length });

            val_t out = arg (f, yo_i64, { rows });

            val_t r = axis (f, rows), i = axis (f, length);
            val_t weight = i * 5 + r;

            store (
                out (r),
                sum (cast (x (r, i), yo_i64) * cast (weight, yo_i64), { i }));

            int32_t *a = allocate (4 * rows * n);

            std::vector<int64_t> want (rows), got (rows);

            for (int64_t j = 0; j < rows * n; j++)
            {
                int32_t x0 = rnd () % 2001;

                a[j] = x0 - 1000;
                want[j / n] += a[j] * (j % n * 5 + j / n);
            }

            yo_buf_t *in = newbuf (yo_i32, { rows, n }, a);
            yo_buf_t *b = newbuf (yo_i64, { rows });

            CHECK (launch (f, { in, b }) && bufget (b, got.data ()));
            CHECK (got == want);
        }
    }
}

/* The logarithm of a sum of exponentials, with axes of a single element
   left.  A loop that computes several values then has some that nobody
   needs.  */
static void
singles ()
{
    constexpr int n = 100;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, { n }), out = arg (f, yo_f32);
    val_t i = axis (f, n), j = axis (f, 1), zero = num (f, yo_index, 0);
    val_t top = bind (reduce (yo_op_max, x (i), { i }), { j });

    val_t e = bind (exp (x (i) - top (zero)), { i });

    val_t total = log (bind (sum (e (i), { i }), { j })) + top;

    store (out, reduce (yo_op_max, total (j), { j }));

    float data[n], got = 0;
    double want = 0;

    for (float &v : data)
    {
        float x0 = rnd () % 1000;

        v = x0 / 100;
        want += std::exp (double{ v });
    }

    yo_buf_t *a = newbuf (yo_f32, { n }, data);
    yo_buf_t *b = newbuf (yo_f32, {});

    CHECK (launch (f, { a, b }) && bufget (b, &got));
    CHECK (std::fabs (got - std::log (want)) < 1e-4);
}

MAIN (TEST (positions), TEST (kinds), TEST (sizes), TEST (large),
      TEST (several), TEST (nested), TEST (unused), TEST (nans), TEST (argmax),
      TEST (singles))
