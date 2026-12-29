/* packed.cc - Types that are smaller than a byte.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

static const yo_type_t types[]
    = { yo_bool,     yo_sint (1), yo_uint (2), yo_sint (2),
        yo_uint (3), yo_sint (3), yo_uint (4), yo_sint (4) };

static const int64_t sizes[]
    = { 1, 2, 3, 5, 7, 8, 9, 15, 17, 31, 33, 63, 65, 127, 130, 1001 };

/* Return N random elements of type T, and random bits behind them up to the
   end of the last byte.  */
static void *
anybits (yo_type_t t, int64_t n)
{
    unsigned char *p = allocate (bytes (t, n));

    for (size_t i = 0; i < bytes (t, n); i++)
        p[i] = rnd ();

    return p;
}

/* z = x + y for all types and many sizes.  */
static void
sums ()
{
    for (size_t i = 0; i < std::size (types) * std::size (sizes); i++)
    {
        yo_type_t t = types[i % std::size (types)];
        int64_t n = sizes[i / std::size (types)];
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, t, { n }), y = arg (f, t, { n });

        val_t z = arg (f, t, { n });

        void *a = some (t, n), *b = some (t, n);
        void *want = allocate (bytes (t, n));
        yo_buf_t *c = newbuf (t, { n });

        store (z, x + y);

        for (int64_t j = 0; j < n; j++)
            save (want, t, j,
                  apply2 (yo_op_add, t, load (a, t, j), load (b, t, j)));

        long long count = n;

        if (!RUN (f, newbuf (t, { n }, a), newbuf (t, { n }, b), c)
            || !EXPECT (c, t, n, want))
            printf ("  %lld elements of type 0x%x\n", count, t);
    }
}

/* From packed to wide elements, and back.  */
static void
widen ()
{
    constexpr int size = 133;

    for (yo_type_t t : types)
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, t, { size }), i = axis (f, size);
        val_t y = arg (f, yo_i32, { size });

        val_t z = arg (f, t, { size });

        void *a = some (t, size), *wide = allocate (4 * size);
        void *want = allocate (bytes (t, size));
        yo_buf_t *b = newbuf (yo_i32, { size }), *c = newbuf (t, { size });

        store (y (i), cast (x (i), yo_i32));
        store (z, cast (y * y.num (3), t));

        for (int64_t j = 0; j < size; j++)
        {
            num_t v = convert (t, yo_i32, load (a, t, j));

            save (wide, yo_i32, j, v);
            v.i *= 3;
            save (want, t, j, convert (yo_i32, t, v));
        }

        if (!RUN (f, newbuf (t, { size }, a), b, c)
            || !EXPECT (b, yo_i32, size, wide) || !EXPECT (c, t, size, want))
            printf ("  type 0x%x\n", t);
    }
}

/* Store N numbers of type T from position FIRST on in a row of SIZE, and
   check that nothing around them changes.  */
static void
part (yo_type_t t, int64_t first, int64_t n, int64_t size)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, t, { size }), y = arg (f, t, { n });

    val_t i = axis (f, n);
    void *a = anybits (t, size), *b = some (t, n);
    yo_buf_t *c = newbuf (t, { size }, a);

    store (x (i + i.num (first)), y (i));

    for (int64_t j = 0; j < n; j++)
        save (a, t, first + j, load (b, t, j));

    if (!RUN (f, c, newbuf (t, { n }, b)) || !EXPECT (c, t, size, a))
    {
        long long count = n, from = first, all = size;

        printf ("  type 0x%x, %lld elements from %lld of %lld\n", t, count,
                from, all);
    }
}

/* Check stores into parts that begin and end inside of bytes.  */
static void
parts ()
{
    static const int64_t where[][3]
        = { { 0, 1, 9 },   { 1, 1, 9 },   { 8, 1, 9 },
            { 3, 5, 11 },  { 1, 7, 8 },   { 5, 64, 77 },
            { 8, 64, 80 }, { 7, 65, 90 }, { 0, 100, 101 } };

    for (const auto &[first, n, size] : where)
    {
        for (size_t j = 0; j < std::size (types); j += 2)
            part (types[j], first, n, size);
    }
}

/* A column of a matrix shares its bytes with the columns beside it.  */
static void
column ()
{
    constexpr int m = 301, n = 7;

    for (yo_type_t t : types)
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, t, { m, n }), i = axis (f, m);
        val_t at = x (i, i.num (3));
        void *a = some (t, m * n);
        yo_buf_t *b = newbuf (t, { m, n }, a);

        store (at, ~at);

        for (int64_t j = 3; j < m * n; j += n)
            save (a, t, j, apply1 (yo_op_not, t, load (a, t, j)));

        if (!RUN (f, b) || !EXPECT (b, t, m * n, a))
            printf ("  type 0x%x\n", t);
    }
}

/* Threads that write to neighbors must not lose anything.  */
static void
large ()
{
    constexpr int n = 1000003;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n }), i = axis (f, n);
    val_t y = arg (f, yo_bool, { n + 5 });

    val_t at = y (i + i.num (3));
    int32_t *a = some (yo_i32, n);
    void *want = anybits (yo_bool, n + 5);
    yo_buf_t *b = newbuf (yo_bool, { n + 5 }, want);

    store (at, x (i) < x.num (0));

    for (int64_t j = 0; j < n; j++)
        save (want, yo_bool, j + 3, { a[j] < 0, 0 });

    if (RUN (f, newbuf (yo_i32, { n }, a), b))
        EXPECT (b, yo_bool, n + 5, want);
}

/* Single bits at positions from memory.  */
static void
dynamic ()
{
    constexpr int n = 77, m = 203;

    for (yo_type_t t : types)
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, t, { m }), y = arg (f, t, { n });

        val_t z = arg (f, t, { m }), i = axis (f, n);
        val_t p = arg (f, yo_u8, { n });

        val_t at = cast (p (i), yo_index);
        void *a = some (t, m), *read = allocate (bytes (t, n));
        void *put = some (t, m);
        uint8_t place[n];
        yo_buf_t *b = newbuf (t, { m }, a), *c = newbuf (t, { n });

        yo_buf_t *d = newbuf (t, { m }, put);

        store (y (i), x (at));
        store (z (at), x (i));

        /* Places of their own, as 5 and 203 have no common factor.  */
        for (int j = 0; j < n; j++)
        {
            place[j] = j * 5 % m;
            save (read, t, j, load (a, t, place[j]));
            save (put, t, place[j], load (a, t, j));
        }

        if (!RUN (f, b, c, d, newbuf (yo_u8, { n }, place))
            || !EXPECT (c, t, n, read) || !EXPECT (d, t, m, put))
            printf ("  type 0x%x\n", t);
    }
}

/* Constants and variables are packed too.  */
static void
constant ()
{
    static const unsigned char bits[2] = { 0xa6, 0x05 };
    static const int32_t ones[11] = { 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1 };

    /* 0xa6 is 2, 1, 2, 2 from the lowest bits, and 2 is -2 with a sign.  */
    static const int32_t signs[8] = { -2, 1, -2, -2, 1, 1, 0, 0 };

    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { 11 });

    val_t y = arg (f, yo_i32, { 8 });

    val_t v = var (f, yo_uint (3), { 11 });

    val_t c = data (f, yo_bool, { 11 }, bits);
    val_t d = data (f, yo_sint (2), { 8 }, bits);
    yo_buf_t *a = newbuf (yo_i32, { 11 }), *b = newbuf (yo_i32, { 8 });

    store (v, cast (c, yo_uint (3)));
    store (x, cast (v, yo_i32));
    store (y, cast (d, yo_i32));

    if (RUN (f, a, b))
    {
        EXPECT (a, yo_i32, 11, ones);
        EXPECT (b, yo_i32, 8, signs);
    }
}

/* The sum of many small numbers in a wide type.  */
static void
counts ()
{
    constexpr int n = 4099;

    for (yo_type_t t : types)
    {
        yo_kern_t *f = yo_kernel (ctx, nullptr);
        val_t x = arg (f, t, { n }), i = axis (f, n);
        val_t y = arg (f, yo_i32);
        val_t z = arg (f, t);
        void *a = some (t, n), *most = allocate (16);
        int32_t total = 0;
        num_t best = load (a, t, 0);
        yo_buf_t *b = newbuf (yo_i32, {}), *c = newbuf (t, {});

        store (y, sum (cast (x (i), yo_i32), { i }));
        store (z, reduce (yo_op_max, x (i), { i }));

        for (int64_t j = 0; j < n; j++)
        {
            total += int32_t (load (a, t, j).i);
            best = apply2 (yo_op_max, t, best, load (a, t, j));
        }

        save (most, t, 0, best);

        if (!RUN (f, newbuf (t, { n }, a), b, c)
            || !EXPECT (b, yo_i32, 1, &total) || !EXPECT (c, t, 1, most))
            printf ("  type 0x%x\n", t);
    }
}

MAIN (TEST (sums), TEST (widen), TEST (parts), TEST (column), TEST (large),
      TEST (dynamic), TEST (constant), TEST (counts))
