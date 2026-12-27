/* Positions: transposition, shifts, broadcasts, and positions from memory.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Return the axis I plus X.  */
static yo_ten *plus(yo_ten *i, int64_t x)
{
    return yo_add(i, yo_int(i, x));
}

/* Transpose matrices of type T.  */
static void transpose(yo_dtype t, int64_t m, int64_t n)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, t, YO_SHAPE(m, n)), *y = yo_arg(k, t, YO_SHAPE(n, m));
    yo_ten *i = yo_axis(k, m), *j = yo_axis(k, n);
    void *a = some(t, m * n), *want = mem(bytes(t, m * n));
    yo_buf *b = mkbuf(t, YO_SHAPE(n, m), NULL);

    yo_store(yo_at(y, j, i), yo_at(x, i, j));
    for (int64_t p = 0; p < m * n; p++)
        save(want, t, p % n * m + p / n, load(a, t, p));

    if (!RUN(k, mkbuf(t, YO_SHAPE(m, n), a), b) || !EXPECT(b, t, m * n, want))
        printf("  %lld x %lld of type 0x%x\n", (long long)m, (long long)n, t);
}

static void transposes(void)
{
    static const yo_dtype types[] = {YO_U8, YO_F16, YO_F32, YO_F64, YO_U(4)};
    static const int64_t shapes[][2] = {{1, 1}, {1, 9}, {8, 8}, {17, 3},
                                        {33, 70}, {300, 301}};

    for (size_t i = 0; i < COUNT(types); i++) {
        for (size_t j = 0; j < COUNT(shapes); j++)
            transpose(types[i], shapes[j][0], shapes[j][1]);
    }
}

/* All orders of three dimensions.  */
static void permute(void)
{
    static const int orders[][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                                    {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    static const int64_t dims[3] = {5, 9, 18};
    enum { N = 5 * 9 * 18 };

    for (size_t o = 0; o < COUNT(orders); o++) {
        const int *p = orders[o];
        const int64_t to[3] = {dims[p[0]], dims[p[1]], dims[p[2]]};
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, YO_F32, 3, dims), *y = yo_arg(k, YO_F32, 3, to);
        yo_ten *i[3];
        float *a = some(YO_F32, N), want[N];
        yo_buf *b = mkbuf(YO_F32, 3, to, NULL);

        for (int d = 0; d < 3; d++)
            i[d] = yo_axis(k, dims[d]);
        yo_store(yo_at(y, i[p[0]], i[p[1]], i[p[2]]),
                 yo_at(x, i[0], i[1], i[2]));

        for (int64_t e = 0; e < N; e++) {
            int64_t at[3] = {e / 162, e / 18 % 9, e % 18};

            want[(at[p[0]] * to[1] + at[p[1]]) * to[2] + at[p[2]]] = a[e];
        }

        if (!RUN(k, mkbuf(YO_F32, 3, dims, a), b) ||
            !EXPECT(b, YO_F32, N, want))
            printf("  order %d %d %d\n", p[0], p[1], p[2]);
    }
}

/* Sums of neighbors inside of the edge, which keeps its elements.  */
static void shifts(void)
{
    enum { M = 21, N = 50 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(M, N));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(M, N));
    yo_ten *i = plus(yo_axis(k, M - 2), 1), *j = plus(yo_axis(k, N - 2), 1);
    yo_ten *up = yo_at(x, yo_sub(i, yo_int(i, 1)), j);
    yo_ten *down = yo_at(x, plus(i, 1), j);
    yo_ten *left = yo_at(x, i, plus(j, -1)), *right = yo_at(x, i, plus(j, 1));
    int32_t(*a)[N] = some(YO_I32, M * N), (*b)[N] = some(YO_I32, M * N);
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(M, N), b);

    yo_store(yo_at(y, i, j), yo_add(yo_add(up, down), yo_sub(left, right)));
    for (int p = 1; p < M - 1; p++) {
        for (int q = 1; q < N - 1; q++)
            b[p][q] = (int32_t)((uint32_t)a[p - 1][q] + (uint32_t)a[p + 1][q] +
                                (uint32_t)a[p][q - 1] - (uint32_t)a[p][q + 1]);
    }

    if (RUN(k, mkbuf(YO_I32, YO_SHAPE(M, N), a), c))
        EXPECT(c, YO_I32, M * N, b);
}

/* Rows, columns, scalars and constants in the shape of a matrix.  */
static void broadcast(void)
{
    enum { M = 19, N = 35 };
    static const float three[3] = {10, 20, 30};
    yo_kern *k = yo_newkern(ctx);
    yo_ten *row = yo_arg(k, YO_F32, YO_SHAPE(N));
    yo_ten *column = yo_arg(k, YO_F32, YO_SHAPE(M));
    yo_ten *one = yo_arg(k, YO_F32, YO_SCALAR);
    yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(M, N, 3));
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N), *l = yo_axis(k, 3);
    yo_ten *c = yo_const(k, YO_F32, YO_SHAPE(3), three);
    yo_ten *sum = yo_add(yo_at(row, j), yo_mul(yo_at(column, i), one));
    float *a = some(YO_F32, N), *b = some(YO_F32, M), s = 4;
    float want[M][N][3];
    yo_buf *d = mkbuf(YO_F32, YO_SHAPE(M, N, 3), NULL);

    yo_store(yo_at(y, i, j, l), yo_add(sum, yo_at(c, l)));
    for (int p = 0; p < M * N * 3; p++)
        want[0][0][p] = a[p / 3 % N] + b[p / 3 / N] * s + three[p % 3];

    if (RUN(k, mkbuf(YO_F32, YO_SHAPE(N), a), mkbuf(YO_F32, YO_SHAPE(M), b),
            mkbuf(YO_F32, YO_SCALAR, &s), d))
        EXPECT(d, YO_F32, M * N * 3, want);
}

/* One number in all elements, from memory and from a constant.  */
static void fill(void)
{
    enum { N = 71 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I16, YO_SCALAR);
    yo_ten *y = yo_arg(k, YO_I16, YO_SHAPE(N));
    yo_ten *z = yo_arg(k, YO_I16, YO_SHAPE(N, 2));
    int16_t five = 5, a[N], b[2 * N];
    yo_buf *c = mkbuf(YO_I16, YO_SHAPE(N), NULL);
    yo_buf *d = mkbuf(YO_I16, YO_SHAPE(N, 2), NULL);

    yo_store(y, x);
    yo_store(z, yo_int(x, -7));
    for (int i = 0; i < 2 * N; i++)
        a[i / 2] = 5, b[i] = -7;

    if (RUN(k, mkbuf(YO_I16, YO_SCALAR, &five), c, d)) {
        EXPECT(c, YO_I16, N, a);
        EXPECT(d, YO_I16, 2 * N, b);
    }
}

/* y[i][j] = x[p[i]][j], and y[i] = x[i][q[i]].  */
static void gather(void)
{
    enum { M = 40, N = 33 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(M, N));
    yo_ten *p = yo_arg(k, YO_I32, YO_SHAPE(M));
    yo_ten *q = yo_arg(k, YO_U8, YO_SHAPE(M));
    yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(M, N));
    yo_ten *z = yo_arg(k, YO_F32, YO_SHAPE(M));
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N);
    float(*a)[N] = some(YO_F32, M * N), rows[M][N], ones[M];
    int32_t r[M];
    uint8_t c[M];
    yo_buf *b = mkbuf(YO_F32, YO_SHAPE(M, N), NULL);
    yo_buf *d = mkbuf(YO_F32, YO_SHAPE(M), NULL);

    yo_store(yo_at(y, i, j), yo_at(x, yo_cast(yo_at(p, i), YO_INDEX), j));
    yo_store(yo_at(z, i), yo_at(x, i, yo_cast(yo_at(q, i), YO_INDEX)));

    for (int e = 0; e < M; e++) {
        r[e] = (int32_t)between(0, M - 1);
        c[e] = (uint8_t)between(0, N - 1);
        memcpy(rows[e], a[r[e]], sizeof rows[e]);
        ones[e] = a[e][c[e]];
    }

    if (RUN(k, mkbuf(YO_F32, YO_SHAPE(M, N), a), mkbuf(YO_I32, YO_SHAPE(M), r),
            mkbuf(YO_U8, YO_SHAPE(M), c), b, d)) {
        EXPECT(b, YO_F32, M * N, rows);
        EXPECT(d, YO_F32, M, ones);
    }
}

/* Products and remainders of axes as positions: a reversed row, each second
   element, a turned row, a diagonal, and a flat view.  */
static void computed(void)
{
    enum { N = 48 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N, N)), *y[5], *at[5][2];
    yo_ten *i = yo_axis(k, N), *zero = yo_int(i, 0), *n = yo_int(i, N);
    yo_ten *two = yo_int(i, 2);
    int32_t(*a)[N] = some(YO_I32, N * N), want[5][N];
    yo_buf *b[6] = {mkbuf(YO_I32, YO_SHAPE(N, N), a)};

    for (int e = 0; e < 5; e++) {
        y[e] = yo_arg(k, YO_I32, YO_SHAPE(N));
        b[e + 1] = mkbuf(YO_I32, YO_SHAPE(N), NULL);
        at[e][0] = zero;
    }
    at[0][1] = yo_sub(yo_int(i, N - 1), i);
    at[1][1] = yo_rem(yo_mul(i, two), n);
    at[2][1] = yo_rem(plus(i, 7), n);
    at[3][0] = at[3][1] = i;
    at[4][0] = yo_div(i, two);
    at[4][1] = yo_rem(i, two);

    for (int e = 0; e < 5; e++)
        yo_store(yo_at(y[e], i), yo_at(x, at[e][0], at[e][1]));

    for (int e = 0; e < N; e++) {
        want[0][e] = a[0][N - 1 - e];
        want[1][e] = a[0][2 * e % N];
        want[2][e] = a[0][(e + 7) % N];
        want[3][e] = a[e][e];
        want[4][e] = a[e / 2][e % 2];
    }

    if (run(__FILE__, __LINE__, k, 6, b)) {
        for (int e = 0; e < 5; e++) {
            if (!EXPECT(b[e + 1], YO_I32, N, want[e]))
                printf("  position %d\n", e);
        }
    }
}

/* Stores into a row, a column, a block, one element, and each third.  */
static void parts(void)
{
    enum { M = 23, N = 37 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F64, YO_SHAPE(M, N));
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N), *l = yo_axis(k, 11);
    yo_ten *three = yo_int(i, 3);
    double(*a)[N] = some(YO_F64, M * N);
    yo_buf *b = mkbuf(YO_F64, YO_SHAPE(M, N), a);

    yo_store(yo_at(x, three, j), yo_int(x, 100));
    yo_store(yo_at(x, i, three), yo_cast(i, YO_F64));
    yo_store(yo_at(x, plus(l, 5), plus(j, 0)), yo_cast(j, YO_F64));
    yo_store(yo_at(x, yo_int(i, M - 1), yo_int(i, N - 1)), yo_int(x, -1));
    yo_store(yo_at(x, yo_int(i, 0), yo_mul(l, three)), yo_int(x, 9));

    for (int e = 0; e < N; e++)
        a[3][e] = 100;
    for (int e = 0; e < M; e++)
        a[e][3] = e;
    for (int e = 0; e < 11 * N; e++)
        a[5 + e / N][e % N] = e % N;
    a[M - 1][N - 1] = -1;
    for (int e = 0; e < 11; e++)
        a[0][3 * e] = 9;

    if (RUN(k, b))
        EXPECT(b, YO_F64, M * N, a);
}

/* A part of one matrix fills another, of which a part changes after that.  */
static void partcopy(void)
{
    enum { M = 40, N = 9 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *a = yo_arg(k, YO_I32, YO_SHAPE(M, N));
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N, N)), *at;
    yo_ten *i = yo_axis(k, N), *j = yo_axis(k, N);
    int32_t(*b)[N] = some(YO_I32, M * N), c[N][N];
    yo_buf *d = mkbuf(YO_I32, YO_SHAPE(N, N), NULL);

    yo_store(yo_at(x, i, j), yo_at(a, plus(i, 21), j));
    at = yo_at(x, yo_axis(k, 5), plus(yo_axis(k, 6), 3));
    yo_store(at, yo_not(at));

    for (int p = 0; p < N; p++) {
        for (int q = 0; q < N; q++)
            c[p][q] = p < 5 && q >= 3 ? ~b[p + 21][q] : b[p + 21][q];
    }

    if (RUN(k, mkbuf(YO_I32, YO_SHAPE(M, N), b), d))
        EXPECT(d, YO_I32, N * N, c);
}

/* Axes as numbers in several types.  */
static void value(void)
{
    enum { M = 9, N = 300 };
    static const yo_dtype types[] = {YO_U8, YO_I32, YO_U64, YO_F32, YO_F16,
                                     YO_BOOL, YO_INDEX};

    for (size_t e = 0; e < COUNT(types); e++) {
        yo_dtype t = types[e];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, t, YO_SHAPE(M, N));
        yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N);
        yo_ten *sum = yo_add(yo_mul(i, yo_int(i, 7)), j);
        void *want = mem(bytes(t, M * N));
        yo_buf *b = mkbuf(t, YO_SHAPE(M, N), NULL);

        yo_store(yo_at(x, i, j), yo_cast(sum, t));
        for (int64_t p = 0; p < M * N; p++) {
            num v = {(uint64_t)(p / N * 7 + p % N), 0};

            save(want, t, p, refcast(YO_INDEX, t, v));
        }

        if (!RUN(k, b) || !EXPECT(b, t, M * N, want))
            printf("  type 0x%x\n", t);
    }
}

/* yo_bind makes a tensor, which can be used in several ways.  */
static void bind(void)
{
    enum { M = 12, N = 26 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(M, N));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(N, M));
    yo_ten *z = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N);
    yo_ten *turned = yo_bind(yo_mul(yo_at(x, i, j), yo_int(x, 3)), j, i);
    int32_t(*a)[N] = some(YO_I32, M * N), first[N][M], last[N];
    yo_buf *b = mkbuf(YO_I32, YO_SHAPE(N, M), NULL);
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(N), NULL);

    yo_store(y, yo_add(turned, yo_int(x, 1)));
    yo_store(yo_at(z, j), yo_at(turned, j, yo_int(i, 5)));

    for (int p = 0; p < N * M; p++)
        first[p / M][p % M] = (int32_t)((uint32_t)a[p % M][p / M] * 3 + 1);
    for (int p = 0; p < N; p++)
        last[p] = (int32_t)((uint32_t)a[5][p] * 3);

    if (RUN(k, mkbuf(YO_I32, YO_SHAPE(M, N), a), b, c)) {
        EXPECT(b, YO_I32, N * M, first);
        EXPECT(c, YO_I32, N, last);
    }
}

/* The most dimensions, some of length 1.  */
static void rank8(void)
{
    static const int64_t shape[8] = {2, 1, 3, 2, 1, 2, 3, 5};
    enum { N = 360 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F32, 8, shape), *y = yo_arg(k, YO_F32, 8, shape);
    yo_ten *i[8];
    float *a = some(YO_F32, N), want[N];
    yo_buf *b = mkbuf(YO_F32, 8, shape, NULL);

    for (int d = 0; d < 8; d++)
        i[d] = yo_axis(k, shape[d]);
    yo_store(yo_atn(y, 8, i), yo_neg(yo_atn(x, 8, i)));
    for (int e = 0; e < N; e++)
        want[e] = -a[e];

    if (RUN(k, mkbuf(YO_F32, 8, shape, a), b))
        EXPECT(b, YO_F32, N, want);
}

/* A value that was read before a store keeps the old elements.  */
static void before(void)
{
    enum { N = 100 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_ten *i = yo_axis(k, N), *old = yo_at(x, i);
    int32_t *a = some(YO_I32, N), first[N], last[N];
    yo_buf *b = mkbuf(YO_I32, YO_SHAPE(N), a);
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(N), NULL);

    yo_store(old, yo_int(x, 6));
    yo_store(yo_at(y, i), yo_sub(yo_at(x, i), old));
    for (int e = 0; e < N; e++) {
        first[e] = 6;
        last[e] = (int32_t)(6 - (uint32_t)a[e]);
    }

    if (RUN(k, b, c)) {
        EXPECT(b, YO_I32, N, first);
        EXPECT(c, YO_I32, N, last);
    }
}

MAIN(TEST(transposes), TEST(permute), TEST(shifts), TEST(broadcast), TEST(fill),
     TEST(gather), TEST(computed), TEST(parts), TEST(partcopy), TEST(value),
     TEST(bind), TEST(rank8), TEST(before))
