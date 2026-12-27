/* Packed types with less than 8 bits.
   SPDX-License-Identifier: MIT  */

#include "test.h"

static const yo_dtype types[] = {YO_BOOL, YO_I(1), YO_U(2), YO_I(2), YO_U(3),
                                 YO_I(3), YO_U(4), YO_I(4)};
static const int64_t sizes[] = {1, 2, 3, 5, 7, 8, 9, 15, 17, 31, 33, 63, 65,
                                127, 130, 1001};

/* Return N random elements, and random bits behind them up to the end of the
   last byte.  */
static void *anybits(yo_dtype t, int64_t n)
{
    unsigned char *p = mem(bytes(t, n));

    for (size_t i = 0; i < bytes(t, n); i++)
        p[i] = (unsigned char)rnd();

    return p;
}

/* z = x + y for all types and many sizes.  */
static void sums(void)
{
    for (size_t i = 0; i < COUNT(types) * COUNT(sizes); i++) {
        yo_dtype t = types[i % COUNT(types)];
        int64_t n = sizes[i / COUNT(types)];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, t, YO_SHAPE(n)), *y = yo_arg(k, t, YO_SHAPE(n));
        yo_ten *z = yo_arg(k, t, YO_SHAPE(n));
        void *a = some(t, n), *b = some(t, n), *want = mem(bytes(t, n));
        yo_buf *c = mkbuf(t, YO_SHAPE(n), NULL);

        yo_store(z, yo_add(x, y));
        for (int64_t j = 0; j < n; j++)
            save(want, t, j, refbin(YO_ADD, t, load(a, t, j), load(b, t, j)));

        if (!RUN(k, mkbuf(t, YO_SHAPE(n), a), mkbuf(t, YO_SHAPE(n), b), c) ||
            !EXPECT(c, t, n, want))
            printf("  %lld elements of type 0x%x\n", (long long)n, t);
    }
}

/* From packed to wide elements, and back.  */
static void widen(void)
{
    for (size_t i = 0; i < COUNT(types); i++) {
        enum { N = 133 };
        yo_dtype t = types[i];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, t, YO_SHAPE(N)), *n = yo_axis(k, N);
        yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(N));
        yo_ten *z = yo_arg(k, t, YO_SHAPE(N));
        void *a = some(t, N), *wide = mem(4 * N), *want = mem(bytes(t, N));
        yo_buf *b = mkbuf(YO_I32, YO_SHAPE(N), NULL);
        yo_buf *c = mkbuf(t, YO_SHAPE(N), NULL);

        yo_store(yo_at(y, n), yo_cast(yo_at(x, n), YO_I32));
        yo_store(z, yo_cast(yo_mul(y, yo_int(y, 3)), t));

        for (int64_t j = 0; j < N; j++) {
            num v = refcast(t, YO_I32, load(a, t, j));

            save(wide, YO_I32, j, v);
            v.i *= 3;
            save(want, t, j, refcast(YO_I32, t, v));
        }

        if (!RUN(k, mkbuf(t, YO_SHAPE(N), a), b, c) ||
            !EXPECT(b, YO_I32, N, wide) || !EXPECT(c, t, N, want))
            printf("  type 0x%x\n", t);
    }
}

/* Store N numbers from position FIRST on in a row of SIZE, and check that
   nothing around them changes.  */
static void part(yo_dtype t, int64_t first, int64_t n, int64_t size)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, t, YO_SHAPE(size)), *y = yo_arg(k, t, YO_SHAPE(n));
    yo_ten *i = yo_axis(k, n);
    void *a = anybits(t, size), *b = some(t, n);
    yo_buf *c = mkbuf(t, YO_SHAPE(size), a);

    yo_store(yo_at(x, yo_add(i, yo_int(i, first))), yo_at(y, i));
    for (int64_t j = 0; j < n; j++)
        save(a, t, first + j, load(b, t, j));

    if (!RUN(k, c, mkbuf(t, YO_SHAPE(n), b)) || !EXPECT(c, t, size, a))
        printf("  type 0x%x, %lld elements from %lld of %lld\n", t,
               (long long)n, (long long)first, (long long)size);
}

static void parts(void)
{
    static const int64_t where[][3] = {
        {0, 1, 9},   {1, 1, 9},   {8, 1, 9},   {3, 5, 11},   {1, 7, 8},
        {5, 64, 77}, {8, 64, 80}, {7, 65, 90}, {0, 100, 101}};

    for (size_t i = 0; i < COUNT(where); i++) {
        for (size_t j = 0; j < COUNT(types); j += 2)
            part(types[j], where[i][0], where[i][1], where[i][2]);
    }
}

/* A column of a matrix shares its bytes with the columns beside it.  */
static void column(void)
{
    enum { R = 301, C = 7 };

    for (size_t i = 0; i < COUNT(types); i++) {
        yo_dtype t = types[i];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, t, YO_SHAPE(R, C)), *n = yo_axis(k, R);
        yo_ten *at = yo_at(x, n, yo_int(n, 3));
        void *a = some(t, R * C);
        yo_buf *b = mkbuf(t, YO_SHAPE(R, C), a);

        yo_store(at, yo_not(at));
        for (int64_t j = 3; j < R * C; j += C)
            save(a, t, j, refun(YO_NOT, t, load(a, t, j)));

        if (!RUN(k, b) || !EXPECT(b, t, R * C, a))
            printf("  type 0x%x\n", t);
    }
}

/* Threads that write to neighbors must not lose anything.  */
static void large(void)
{
    enum { N = 1000003 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N)), *n = yo_axis(k, N);
    yo_ten *y = yo_arg(k, YO_BOOL, YO_SHAPE(N + 5));
    yo_ten *at = yo_at(y, yo_add(n, yo_int(n, 3)));
    int32_t *a = some(YO_I32, N);
    void *want = anybits(YO_BOOL, N + 5);
    yo_buf *b = mkbuf(YO_BOOL, YO_SHAPE(N + 5), want);

    yo_store(at, yo_lt(yo_at(x, n), yo_int(x, 0)));
    for (int64_t i = 0; i < N; i++)
        save(want, YO_BOOL, i + 3, (num){a[i] < 0, 0});

    if (RUN(k, mkbuf(YO_I32, YO_SHAPE(N), a), b))
        EXPECT(b, YO_BOOL, N + 5, want);
}

/* Single bits at positions from memory.  */
static void dynamic(void)
{
    enum { N = 77, M = 203 };

    for (size_t i = 0; i < COUNT(types); i++) {
        yo_dtype t = types[i];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, t, YO_SHAPE(M)), *y = yo_arg(k, t, YO_SHAPE(N));
        yo_ten *z = yo_arg(k, t, YO_SHAPE(M)), *n = yo_axis(k, N);
        yo_ten *p = yo_arg(k, YO_U8, YO_SHAPE(N));
        yo_ten *at = yo_cast(yo_at(p, n), YO_INDEX);
        void *a = some(t, M), *read = mem(bytes(t, N)), *put = some(t, M);
        uint8_t place[N];
        yo_buf *b[] = {mkbuf(t, YO_SHAPE(M), a), mkbuf(t, YO_SHAPE(N), NULL),
                       mkbuf(t, YO_SHAPE(M), put), NULL};

        yo_store(yo_at(y, n), yo_at(x, at));
        yo_store(yo_at(z, at), yo_at(x, n));

        /* Places of their own, as 5 and 203 have no common factor.  */
        for (int j = 0; j < N; j++) {
            place[j] = (uint8_t)(j * 5 % M);
            save(read, t, j, load(a, t, place[j]));
            save(put, t, place[j], load(a, t, j));
        }

        b[3] = mkbuf(YO_U8, YO_SHAPE(N), place);
        if (!RUN(k, b[0], b[1], b[2], b[3]) || !EXPECT(b[1], t, N, read) ||
            !EXPECT(b[2], t, M, put))
            printf("  type 0x%x\n", t);
    }
}

/* Constants and variables are packed too.  */
static void constant(void)
{
    static const unsigned char data[2] = {0xa6, 0x05};
    static const int32_t want[11] = {0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1};
    static const int32_t pairs[8] = {2, 1, -2, -2, 1, 1, 0, 0};
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(11));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(8));
    yo_ten *v = yo_var(k, YO_U(3), YO_SHAPE(11));
    yo_ten *c = yo_const(k, YO_BOOL, YO_SHAPE(11), data);
    yo_ten *d = yo_const(k, YO_I(2), YO_SHAPE(8), data);
    yo_buf *a = mkbuf(YO_I32, YO_SHAPE(11), NULL);
    yo_buf *b = mkbuf(YO_I32, YO_SHAPE(8), NULL);
    int32_t signs[8];

    yo_store(v, yo_cast(c, YO_U(3)));
    yo_store(x, yo_cast(v, YO_I32));
    yo_store(y, yo_cast(d, YO_I32));

    /* 0xa6 is 2, 1, 2, 2 from the lowest bits, and 2 is -2 with a sign.  */
    memcpy(signs, pairs, sizeof signs);
    signs[0] = -2;

    if (RUN(k, a, b)) {
        EXPECT(a, YO_I32, 11, want);
        EXPECT(b, YO_I32, 8, signs);
    }
}

/* The sum of many small numbers in a wide type.  */
static void counts(void)
{
    enum { N = 4099 };

    for (size_t i = 0; i < COUNT(types); i++) {
        yo_dtype t = types[i];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, t, YO_SHAPE(N)), *n = yo_axis(k, N);
        yo_ten *y = yo_arg(k, YO_I32, YO_SCALAR);
        yo_ten *z = yo_arg(k, t, YO_SCALAR);
        void *a = some(t, N), *most = mem(1);
        int32_t sum = 0;
        num best = load(a, t, 0);
        yo_buf *b = mkbuf(YO_I32, YO_SCALAR, NULL);
        yo_buf *c = mkbuf(t, YO_SCALAR, NULL);

        yo_store(y, yo_reduce(YO_ADD, yo_cast(yo_at(x, n), YO_I32), n));
        yo_store(z, yo_reduce(YO_MAX, yo_at(x, n), n));

        for (int64_t j = 0; j < N; j++) {
            sum += (int32_t)load(a, t, j).i;
            best = refbin(YO_MAX, t, best, load(a, t, j));
        }
        save(most, t, 0, best);

        if (!RUN(k, mkbuf(t, YO_SHAPE(N), a), b, c) ||
            !EXPECT(b, YO_I32, 1, &sum) || !EXPECT(c, t, 1, most))
            printf("  type 0x%x\n", t);
    }
}

MAIN(TEST(sums), TEST(widen), TEST(parts), TEST(column), TEST(large),
     TEST(dynamic), TEST(constant), TEST(counts))
