/* Kernels that read and write the same memory.
   SPDX-License-Identifier: MIT  */

#include "test.h"

enum { N = 5003 };

/* Return the axis I plus X.  */
static yo_ten *plus(yo_ten *i, int64_t x)
{
    return yo_add(i, yo_int(i, x));
}

/* x = f (x), which can work in place.  */
static void inplace(void)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N));
    uint32_t *a = some(YO_I32, N);
    yo_buf *b = mkbuf(YO_I32, YO_SHAPE(N), a);

    yo_store(x, yo_add(yo_mul(x, x), yo_int(x, 1)));

    for (int s = 0; s < 3; s++) {
        for (int e = 0; e < N; e++)
            a[e] = a[e] * a[e] + 1;
        if (RUN(k, b))
            EXPECT(b, YO_I32, N, a);
    }
}

/* x[i + TO] = x[i + FROM] for N - 9 indices, which overlap.  */
static void shift(int64_t from, int64_t to)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N)), *i = yo_axis(k, N - 9);
    int32_t *a = some(YO_I32, N);
    yo_buf *b = mkbuf(YO_I32, YO_SHAPE(N), a);

    yo_store(yo_at(x, plus(i, to)), yo_at(x, plus(i, from)));
    memmove(a + to, a + from, 4 * (N - 9));

    if (!RUN(k, b) || !EXPECT(b, YO_I32, N, a))
        printf("  from %d to %d\n", (int)from, (int)to);
}

static void shifts(void)
{
    shift(1, 0);
    shift(0, 1);
    shift(9, 0);
    shift(0, 9);
    shift(4, 4);
}

/* A row in reverse order, and a square matrix turned in place.  */
static void turn(void)
{
    enum { M = 70 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N)), *i = yo_axis(k, N);
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(M, M));
    yo_ten *p = yo_axis(k, M), *q = yo_axis(k, M);
    int32_t *a = some(YO_I32, N), *b = some(YO_I32, M * M);
    int32_t *c = mem(4 * N), *d = mem(4 * M * M);
    yo_buf *e = mkbuf(YO_I32, YO_SHAPE(N), a);
    yo_buf *f = mkbuf(YO_I32, YO_SHAPE(M, M), b);

    yo_store(yo_at(x, i), yo_at(x, yo_sub(yo_int(i, N - 1), i)));
    yo_store(yo_at(y, p, q), yo_at(y, q, p));
    for (int s = 0; s < N; s++)
        c[s] = a[N - 1 - s];
    for (int s = 0; s < M * M; s++)
        d[s] = b[s % M * M + s / M];

    if (RUN(k, e, f)) {
        EXPECT(e, YO_I32, N, c);
        EXPECT(f, YO_I32, M * M, d);
    }
}

/* Two arguments change places: with whole tensors, and element by element.  */
static void swap(void)
{
    for (int s = 0; s < 2; s++) {
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N));
        yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(N)), *i = yo_axis(k, N);
        yo_ten *p = yo_at(x, i), *q = yo_at(y, i);
        int32_t *a = some(YO_I32, N), *b = some(YO_I32, N);
        yo_buf *c = mkbuf(YO_I32, YO_SHAPE(N), a);
        yo_buf *d = mkbuf(YO_I32, YO_SHAPE(N), b);

        if (s)
            yo_store(x, yo_bind(q, i));
        else
            yo_store(yo_at(x, i), q);
        yo_store(yo_at(y, i), p);

        if (RUN(k, c, d)) {
            EXPECT(c, YO_I32, N, b);
            EXPECT(d, YO_I32, N, a);
        }
    }
}

/* Three arguments rotate, and each one changes.  */
static void rotate(void)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x[3], *v[3], *i = NULL;
    int32_t *a[3];
    yo_buf *b[3];

    for (int e = 0; e < 3; e++) {
        x[e] = yo_arg(k, YO_I32, YO_SHAPE(N));
        i = i ? i : yo_axis(k, N);
        v[e] = yo_at(x[e], i);
        a[e] = some(YO_I32, N);
        b[e] = mkbuf(YO_I32, YO_SHAPE(N), a[e]);
    }
    for (int e = 0; e < 3; e++)
        yo_store(yo_at(x[e], i), yo_xor(v[(e + 1) % 3], yo_int(v[0], e)));

    if (!RUN(k, b[0], b[1], b[2]))
        return;

    for (int e = 0; e < 3; e++) {
        int32_t *want = mem(4 * N);

        for (int s = 0; s < N; s++)
            want[s] = a[(e + 1) % 3][s] ^ e;
        EXPECT(b[e], YO_I32, N, want);
    }
}

/* A copy of one argument, before the argument changes, and one after it.  */
static void copies(void)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_ten *z = yo_arg(k, YO_I32, YO_SHAPE(N));
    int32_t *a = some(YO_I32, N), *b = mem(4 * N);
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(N), a);
    yo_buf *d = mkbuf(YO_I32, YO_SHAPE(N), NULL);
    yo_buf *e = mkbuf(YO_I32, YO_SHAPE(N), NULL);

    yo_store(y, x);
    yo_store(x, yo_not(x));
    yo_store(z, x);
    for (int s = 0; s < N; s++)
        b[s] = ~a[s];

    if (RUN(k, c, d, e)) {
        EXPECT(c, YO_I32, N, b);
        EXPECT(d, YO_I32, N, a);
        EXPECT(e, YO_I32, N, b);
    }
}

/* Elements that are stored one after another into the same argument.  */
static void sequence(void)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(4)), *i = yo_axis(k, 4);
    yo_ten *p[4], *t;
    int32_t a[4] = {10, 20, 30, 40}, b[4] = {40, 40, 33, 33};
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(4), a);

    for (int e = 0; e < 4; e++)
        p[e] = yo_int(i, e);
    t = yo_at(x, p[3]);
    yo_store(yo_at(x, p[3]), yo_int(x, 33));
    yo_store(yo_at(x, p[2]), yo_at(x, p[3]));
    yo_store(yo_at(x, p[0]), t);
    yo_store(yo_at(x, p[1]), yo_at(x, p[0]));

    if (RUN(k, c))
        EXPECT(c, YO_I32, 4, b);
}

/* A buffer that is written must not be another argument too, but two inputs
   may share one.  */
static void twice(void)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_ten *z = yo_arg(k, YO_I32, YO_SHAPE(N));
    int32_t *a = some(YO_I32, N), *b = mem(4 * N);
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(N), a);
    yo_buf *d = mkbuf(YO_I32, YO_SHAPE(N), a);

    yo_store(z, yo_add(x, y));
    for (int s = 0; s < N; s++)
        b[s] = (int32_t)(2 * (uint32_t)a[s]);

    CHECK(yo_launch(k, c, d, c) == -1);
    CHECK(strstr(yo_error(), "stores into buffer 2"));
    CHECK(yo_launch(k, c, d, d) == -1);
    if (EXPECT(d, YO_I32, N, a) && RUN(k, c, c, d))
        EXPECT(d, YO_I32, N, b);
}

MAIN(TEST(inplace), TEST(shifts), TEST(turn), TEST(swap), TEST(rotate),
     TEST(copies), TEST(sequence), TEST(twice))
