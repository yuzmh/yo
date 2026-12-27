/* Reductions.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* An operation and a type that go together.  */
static bool goes(enum yo_bin op, yo_dtype t)
{
    return !isreal(t) || op < YO_AND;
}

/* Return N elements for a reduction with OP that floats do without
   rounding.  */
static void *input(enum yo_bin op, yo_dtype t, int64_t n)
{
    void *p = some(t, n);

    for (int64_t i = 0; i < n && isreal(t); i++) {
        num v = {0, between(0, 1)};

        /* Large products and sums of small floats have too many digits.  */
        if (op == YO_MUL)
            v.f = between(0, 20) ? 1 : between(0, 1) ? 2 : -0.5;
        if (op < YO_MIN)
            save(p, t, i, v);
    }

    return p;
}

/* All elements of a row become one.  */
static void whole(enum yo_bin op, yo_dtype t, int64_t n)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, t, YO_SHAPE(n)), *y = yo_arg(k, t, YO_SCALAR);
    yo_ten *i = yo_axis(k, n);
    void *a = input(op, t, n), *want = mem(bytes(t, 1));
    yo_buf *b = mkbuf(t, YO_SCALAR, NULL), *c = mkbuf(t, YO_SHAPE(n), a);
    num sum = load(a, t, 0);

    yo_store(y, yo_reduce(op, yo_at(x, i), i));
    for (int64_t j = 1; j < n; j++)
        sum = refbin(op, t, sum, load(a, t, j));
    save(want, t, 0, sum);

    /* The order of the two zeros is not defined.  */
    if (!RUN(k, c, b) || !NEAR(b, t, 1, want, isreal(t) ? 1e-300 : 0))
        printf("  operation %d of %lld elements of type 0x%x\n", op,
               (long long)n, t);
    yo_freebuf(b);
    yo_freebuf(c);
}

static void kinds(void)
{
    static const yo_dtype types[] = {YO_BOOL, YO_I8, YO_U8, YO_I16, YO_I32,
                                     YO_U32, YO_I64, YO_F16, YO_F32, YO_F64};

    for (enum yo_bin op = YO_ADD; op <= YO_XOR; op++) {
        for (size_t i = 0; i < COUNT(types); i++) {
            if (goes(op, types[i]))
                whole(op, types[i], types[i] == YO_F16 ? 203 : 1003);
        }
    }
}

static void sizes(void)
{
    static const int64_t all[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 64, 65,
                                  127, 129, 255, 4095, 4097};

    for (size_t i = 0; i < COUNT(all); i++) {
        whole(YO_ADD, YO_F32, all[i]);
        whole(YO_MIN, YO_I16, all[i]);
    }
}

/* Large ones run on several threads.  */
static void large(void)
{
    static const int64_t all[] = {(1 << 17) - 1, 1 << 17, (1 << 17) + 1,
                                  1000003};

    for (size_t i = 0; i < COUNT(all); i++) {
        whole(YO_ADD, YO_F32, all[i]);
        whole(YO_ADD, YO_I64, all[i]);
        whole(YO_XOR, YO_U8, all[i]);
        whole(YO_MAX, YO_F64, all[i]);
    }
}

/* Each set of the axes of a tensor with three dimensions.  */
static void axes(int set, const int64_t dims[3])
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F32, 3, dims), *i[3], *in[3], *out[3], *v, *y;
    int64_t n = product(3, dims), kept[3], m;
    int ins = 0, outs = 0;
    float *a = some(YO_F32, n), *want;
    yo_buf *b;

    for (int d = 0; d < 3; d++) {
        i[d] = yo_axis(k, dims[d]);
        if (set >> d & 1) {
            in[ins++] = i[d];
        } else {
            kept[outs] = dims[d];
            out[outs++] = i[d];
        }
    }
    m = product(outs, kept);
    want = mem(bytes(YO_F32, m));

    y = yo_arg(k, YO_F32, outs, kept);
    b = mkbuf(YO_F32, outs, kept, NULL);
    v = yo_reducen(YO_ADD, yo_at(x, i[0], i[1], i[2]), ins, in);
    yo_store(outs ? yo_atn(y, outs, out) : y, v);

    for (int64_t e = 0; e < n; e++) {
        int64_t at[3] = {e / dims[2] / dims[1], e / dims[2] % dims[1],
                         e % dims[2]};
        int64_t place = 0;

        for (int d = 0; d < 3; d++)
            place = set >> d & 1 ? place : place * dims[d] + at[d];
        want[place] += a[e];
    }

    if (!RUN(k, mkbuf(YO_F32, 3, dims, a), b) ||
        !NEAR(b, YO_F32, m, want, 1e-300))
        printf("  axes %d of %lld x %lld x %lld\n", set, (long long)dims[0],
               (long long)dims[1], (long long)dims[2]);
}

static void several(void)
{
    static const int64_t shapes[][3] = {{3, 5, 7}, {16, 8, 32}, {33, 1, 17},
                                        {61, 40, 53}};

    for (size_t s = 0; s < COUNT(shapes); s++) {
        for (int set = 1; set < 8; set++)
            axes(set, shapes[s]);
    }
}

/* A reduction inside of another, used twice: the variance of rows.  */
static void nested(void)
{
    enum { M = 14, N = 64 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F64, YO_SHAPE(M, N));
    yo_ten *y = yo_arg(k, YO_F64, YO_SHAPE(M));
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N), *v = yo_at(x, i, j);
    yo_ten *n = yo_int(x, N), *mean = yo_div(yo_reduce(YO_ADD, v, j), n);
    yo_ten *far = yo_sub(v, mean);
    double(*a)[N] = some(YO_F64, M * N), want[M];
    yo_buf *b = mkbuf(YO_F64, YO_SHAPE(M), NULL);

    yo_store(yo_at(y, i), yo_div(yo_reduce(YO_ADD, yo_mul(far, far), j), n));

    for (int p = 0; p < M; p++) {
        double sum = 0, squares = 0;

        for (int q = 0; q < N; q++)
            sum += a[p][q];
        for (int q = 0; q < N; q++)
            squares += (a[p][q] - sum / N) * (a[p][q] - sum / N);
        want[p] = squares / N;
    }

    if (RUN(k, mkbuf(YO_F64, YO_SHAPE(M, N), a), b))
        NEAR(b, YO_F64, M, want, 1e-14);
}

/* A number that does not depend on the axis counts for each index.  */
static void unused(void)
{
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(6));
    yo_ten *y = yo_arg(k, YO_I32, YO_SCALAR);
    yo_ten *z = yo_arg(k, YO_I32, YO_SHAPE(6)), *i = yo_axis(k, 6);
    yo_ten *j = yo_axis(k, 10);
    int32_t a[6] = {1, -2, 3, 4, 5, 6}, all = 0, each[6];
    yo_buf *b = mkbuf(YO_I32, YO_SCALAR, NULL);
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(6), NULL);

    yo_store(y, yo_reduce(YO_ADD, yo_at(x, i), i, j));
    yo_store(yo_at(z, i), yo_reduce(YO_ADD, yo_at(x, i), j));
    for (int e = 0; e < 6; e++) {
        all += 10 * a[e];
        each[e] = 10 * a[e];
    }

    if (RUN(k, mkbuf(YO_I32, YO_SHAPE(6), a), b, c)) {
        EXPECT(b, YO_I32, 1, &all);
        EXPECT(c, YO_I32, 6, each);
    }
}

/* NaN in one element goes to the minimum and the maximum.  */
static void nans(void)
{
    enum { N = 77 };

    for (int at = 0; at < N; at += 19) {
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(N)), *i = yo_axis(k, N);
        yo_ten *y = yo_arg(k, YO_F32, YO_SCALAR);
        yo_ten *z = yo_arg(k, YO_F32, YO_SCALAR);
        float *a = some(YO_F32, N), want = NAN;
        yo_buf *b = mkbuf(YO_F32, YO_SCALAR, NULL);
        yo_buf *c = mkbuf(YO_F32, YO_SCALAR, NULL);

        a[at] = NAN;
        yo_store(y, yo_reduce(YO_MIN, yo_at(x, i), i));
        yo_store(z, yo_reduce(YO_MAX, yo_at(x, i), i));

        if (RUN(k, mkbuf(YO_F32, YO_SHAPE(N), a), b, c)) {
            EXPECT(b, YO_F32, 1, &want);
            EXPECT(c, YO_F32, 1, &want);
        }
    }
}

/* The position of the largest element, by two reductions.  */
static void argmax(void)
{
    enum { N = 501 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(N)), *i = yo_axis(k, N);
    yo_ten *y = yo_arg(k, YO_INDEX, YO_SCALAR), *v = yo_at(x, i);
    yo_ten *most = yo_reduce(YO_MAX, v, i), *n = yo_cast(i, YO_I64);
    yo_ten *at = yo_select(yo_eq(v, most), n, yo_int(n, N));
    float *a = some(YO_F32, N);
    int64_t want = 0;
    yo_buf *b = mkbuf(YO_INDEX, YO_SCALAR, NULL);

    yo_store(y, yo_cast(yo_reduce(YO_MIN, at, i), YO_INDEX));
    for (int e = 0; e < N; e++)
        want = a[e] > a[want] ? e : want;

    if (RUN(k, mkbuf(YO_F32, YO_SHAPE(N), a), b))
        EXPECT(b, YO_INDEX, 1, &want);
}

MAIN(TEST(kinds), TEST(sizes), TEST(large), TEST(several), TEST(nested),
     TEST(unused), TEST(nans), TEST(argmax))
