/* Updates of places that several indices may lead to.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Count N numbers of type T into BINS bins.  */
static void histogram(yo_dtype t, int64_t n, int64_t bins)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, t, YO_SHAPE(n));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(bins));
    yo_ten *i = yo_axis(k, n), *at = yo_cast(yo_at(x, i), YO_INDEX);
    void *a = mem(bytes(t, n));
    int32_t *want = mem(4 * (size_t)bins);
    yo_buf *b;

    for (int64_t j = 0; j < bins; j++)
        want[j] = (int32_t)j;
    b = mkbuf(YO_I32, YO_SHAPE(bins), want);

    yo_update(YO_ADD, yo_at(y, at), yo_int(y, 1));
    for (int64_t j = 0; j < n; j++) {
        int64_t bin = between(0, bins - 1);

        save(a, t, j, (num){(uint64_t)bin, 0});
        want[bin]++;
    }

    if (!RUN(k, mkbuf(t, YO_SHAPE(n), a), b) || !EXPECT(b, YO_I32, bins, want))
        printf("  %lld numbers in %lld bins\n", (long long)n, (long long)bins);
}

static void histograms(void)
{
    histogram(YO_U8, 1, 256);
    histogram(YO_U8, 1000, 256);
    histogram(YO_U8, 1000003, 256);
    histogram(YO_I32, 300000, 1);
    histogram(YO_I32, 300000, 100000);
    histogram(YO_BOOL, 100001, 2);
}

/* All operations and types, with a value for each index.  */
static void kind(enum yo_bin op, yo_dtype t, int64_t n)
{
    enum { BINS = 17 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, t, YO_SHAPE(n)), *y = yo_arg(k, t, YO_SHAPE(BINS));
    yo_ten *p = yo_arg(k, YO_U8, YO_SHAPE(n)), *i = yo_axis(k, n);
    void *a = some(t, n), *want = some(t, BINS);
    uint8_t *place = mem((size_t)n);
    yo_buf *b = mkbuf(t, YO_SHAPE(BINS), want);

    yo_update(op, yo_at(y, yo_cast(yo_at(p, i), YO_INDEX)), yo_at(x, i));
    for (int64_t j = 0; j < n; j++) {
        num old, v = load(a, t, j);

        /* Products of floats need few digits.  */
        if (op == YO_MUL) {
            v.f = between(0, 1) ? 1 : between(0, 1) ? -2 : 0.5;
            save(a, t, j, v);
        }
        place[j] = (uint8_t)between(0, BINS - 1);
        old = load(want, t, place[j]);
        save(want, t, place[j], refbin(op, t, old, v));
    }

    if (!RUN(k, mkbuf(t, YO_SHAPE(n), a), b,
             mkbuf(YO_U8, YO_SHAPE(n), place)) ||
        !NEAR(b, t, BINS, want, isreal(t) ? 1e-300 : 0))
        printf("  operation %d with %lld elements of type 0x%x\n", op,
               (long long)n, t);
}

static void kinds(void)
{
    static const yo_dtype types[] = {YO_BOOL, YO_U(4), YO_I8, YO_U8, YO_I16,
                                     YO_I32, YO_U32, YO_U64, YO_F16, YO_F32,
                                     YO_F64};

    for (enum yo_bin op = YO_ADD; op <= YO_XOR; op++) {
        for (size_t i = 0; i < COUNT(types); i++) {
            if (!isreal(types[i]) || op < YO_AND)
                kind(op, types[i], 100);
        }
    }
}

/* Enough for several threads.  */
static void large(void)
{
    static const yo_dtype types[] = {YO_U(4), YO_I16, YO_I64, YO_F64};

    for (size_t i = 0; i < COUNT(types); i++) {
        kind(YO_ADD, types[i], 200001);
        kind(YO_MAX, types[i], 200001);
    }
}

/* Each index has a place of its own, or all have the same one.  */
static void plain(void)
{
    enum { M = 13, N = 40 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(M, N));
    yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(M, N));
    yo_ten *z = yo_arg(k, YO_F32, YO_SHAPE(M));
    yo_ten *w = yo_arg(k, YO_F32, YO_SCALAR);
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N), *v = yo_at(x, i, j);
    float(*a)[N] = some(YO_F32, M * N), (*b)[N] = some(YO_F32, M * N);
    float *c = some(YO_F32, M), d = 3;
    yo_buf *e[4] = {
        mkbuf(YO_F32, YO_SHAPE(M, N), a), mkbuf(YO_F32, YO_SHAPE(M, N), b),
        mkbuf(YO_F32, YO_SHAPE(M), c), mkbuf(YO_F32, YO_SCALAR, &d)};

    yo_update(YO_MUL, yo_at(y, i, j), v);
    yo_update(YO_ADD, yo_at(z, i), v);
    yo_update(YO_ADD, w, v);

    for (int p = 0; p < M * N; p++) {
        b[p / N][p % N] *= a[p / N][p % N];
        c[p / N] += a[p / N][p % N];
        d += a[p / N][p % N];
    }

    if (RUN(k, e[0], e[1], e[2], e[3])) {
        NEAR(e[1], YO_F32, M * N, b, 1e-300);
        NEAR(e[2], YO_F32, M, c, 1e-300);
        NEAR(e[3], YO_F32, 1, &d, 1e-300);
    }
}

/* Positions from two axes, as in a transposed convolution.  */
static void overlap(void)
{
    enum { M = 90, N = 5 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(M));
    yo_ten *f = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(M + N - 1));
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N);
    uint32_t *a = some(YO_I32, M), *b = some(YO_I32, N), c[M + N - 1] = {0};
    yo_buf *d = mkbuf(YO_I32, YO_SHAPE(M + N - 1), NULL);

    yo_store(y, yo_int(y, 0));
    yo_update(YO_ADD, yo_at(y, yo_add(i, j)), yo_mul(yo_at(x, i), yo_at(f, j)));
    for (int p = 0; p < M * N; p++)
        c[p / N + p % N] += a[p / N] * b[p % N];

    if (RUN(k, mkbuf(YO_I32, YO_SHAPE(M), a), mkbuf(YO_I32, YO_SHAPE(N), b), d))
        EXPECT(d, YO_I32, M + N - 1, c);
}

/* Without an operation, one of the values stays.  */
static void collide(void)
{
    enum { N = 1000, BINS = 7 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(BINS + 1)), *i = yo_axis(k, N);
    int32_t have[BINS + 1] = {0};
    yo_buf *b = mkbuf(YO_I32, YO_SHAPE(BINS + 1), have);

    yo_store(yo_at(y, yo_rem(i, yo_int(i, BINS))),
             yo_add(yo_cast(i, YO_I32), yo_int(y, BINS)));
    if (!RUN(k, b))
        return;

    CHECK(!yo_read(b, have));
    CHECK(have[BINS] == 0);
    for (int j = 0; j < BINS; j++)
        CHECK(have[j] >= BINS && have[j] < N + BINS && have[j] % BINS == j);
}

/* An update that reads what it changes sees only old elements.  */
static void readold(void)
{
    enum { N = 64 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N)), *i = yo_axis(k, N);
    yo_ten *half = yo_div(i, yo_int(i, 2));
    uint32_t *a = some(YO_I32, N), b[N];
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(N), a);

    yo_update(YO_ADD, yo_at(x, half), yo_at(x, i));
    memcpy(b, a, sizeof b);
    for (int e = 0; e < N; e++)
        b[e / 2] += a[e];

    if (RUN(k, c))
        EXPECT(c, YO_I32, N, b);
}

/* Types between the powers of two wrap around at their own width.  */
static void narrow(void)
{
    static const yo_dtype types[] = {YO_I(3), YO_U(3), YO_I(12), YO_U(12),
                                     YO_I(17), YO_U(33)};
    enum { N = 41 };

    for (size_t e = 0; e < COUNT(types); e++) {
        yo_dtype t = types[e];
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, t, YO_SHAPE(N)), *y = yo_arg(k, t, YO_SHAPE(N));
        yo_ten *i = yo_axis(k, N), *at = yo_at(x, yo_rem(i, yo_int(i, N)));
        void *a = some(t, N), *b = some(t, N);
        yo_buf *c = mkbuf(t, YO_SHAPE(N), a);

        yo_update(YO_ADD, at, yo_at(y, i));
        yo_update(YO_MIN, at, yo_int(x, 1));
        for (int64_t j = 0; j < N; j++) {
            num v = refbin(YO_ADD, t, load(a, t, j), load(b, t, j));

            save(a, t, j, refbin(YO_MIN, t, v, (num){1, 1}));
        }

        if (!RUN(k, c, mkbuf(t, YO_SHAPE(N), b)) || !EXPECT(c, t, N, a))
            printf("  type 0x%x\n", t);
    }
}

/* A part of one tensor fills another, which an update changes after that.  */
static void partcopy(void)
{
    enum { N = 9 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *a = yo_arg(k, YO_I32, YO_SHAPE(2 * N));
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N)), *i = yo_axis(k, N);
    int32_t *b = some(YO_I32, 2 * N), c[N];
    yo_buf *d = mkbuf(YO_I32, YO_SHAPE(N), NULL);

    yo_store(yo_at(x, i), yo_at(a, yo_add(i, yo_int(i, 4))));
    yo_update(YO_MAX, yo_at(x, yo_div(i, yo_int(i, 2))), yo_int(x, 0));

    for (int e = 0; e < N; e++)
        c[e] = e <= (N - 1) / 2 && b[e + 4] < 0 ? 0 : b[e + 4];
    if (RUN(k, mkbuf(YO_I32, YO_SHAPE(2 * N), b), d))
        EXPECT(d, YO_I32, N, c);
}

MAIN(TEST(histograms), TEST(kinds), TEST(large), TEST(plain), TEST(overlap),
     TEST(collide), TEST(readold), TEST(narrow), TEST(partcopy))
