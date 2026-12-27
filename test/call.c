/* Definitions and their calls.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Return a definition of a b + c on scalars of type T.  */
static yo_def *mkfma(yo_dtype t)
{
    yo_def *d = yo_newdef(ctx);
    yo_ten *a = yo_arg(d, t, YO_SCALAR), *b = yo_arg(d, t, YO_SCALAR);
    yo_ten *c = yo_arg(d, t, YO_SCALAR);

    yo_ret(d, yo_add(yo_mul(a, b), c));

    return d;
}

/* Return a definition of the product of an M x K and a K x N matrix.  */
static yo_def *mkmul(int64_t m, int64_t k, int64_t n)
{
    yo_def *d = yo_newdef(ctx);
    yo_ten *a = yo_arg(d, YO_F32, YO_SHAPE(m, k));
    yo_ten *b = yo_arg(d, YO_F32, YO_SHAPE(k, n));
    yo_ten *i = yo_axis(d, m), *j = yo_axis(d, n), *l = yo_axis(d, k);
    yo_ten *v = yo_reduce(YO_ADD, yo_mul(yo_at(a, i, l), yo_at(b, l, j)), l);

    yo_ret(d, yo_bind(v, i, j));

    return d;
}

static void multiply(int m, int k, int n, const float *a, const float *b,
                     float *c)
{
    for (int e = 0; e < m * n; e++) {
        c[e] = 0;
        for (int l = 0; l < k; l++)
            c[e] += a[e / n * k + l] * b[l * n + e % n];
    }
}

/* Scalars that depend on axes are arguments.  */
static void scalars(void)
{
    enum { N = 45 };
    yo_def *fma = mkfma(YO_F32);
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(N));
    yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(N));
    yo_ten *i = yo_axis(k, N), *v = yo_at(x, i);
    float *a = some(YO_F32, N), b[N];
    yo_buf *c = mkbuf(YO_F32, YO_SHAPE(N), NULL);

    /* ((x + 2) x - 3) x + i  */
    v = yo_call(fma, yo_int(x, 1), v, yo_int(x, 2));
    v = yo_call(fma, v, yo_at(x, i), yo_float(x, -3));
    v = yo_call(fma, v, yo_at(x, i), yo_cast(i, YO_F32));
    yo_store(yo_at(y, i), v);
    for (int e = 0; e < N; e++)
        b[e] = ((a[e] + 2) * a[e] - 3) * a[e] + (float)e;

    if (RUN(k, mkbuf(YO_F32, YO_SHAPE(N), a), c))
        NEAR(c, YO_F32, N, b, 1e-300);
}

/* A definition with tensors, called several times with its own results.  */
static void tensors(void)
{
    enum { N = 21 };
    yo_def *mul = mkmul(N, N, N);
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(N, N));
    yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(N, N)), *two = yo_call(mul, x, x);
    float *a = some(YO_F32, N * N), b[N * N], c[N * N];
    yo_buf *out = mkbuf(YO_F32, YO_SHAPE(N, N), NULL);

    yo_store(y, yo_add(yo_call(mul, two, x), two));
    multiply(N, N, N, a, a, b);
    multiply(N, N, N, b, a, c);
    for (int e = 0; e < N * N; e++)
        c[e] += b[e];

    if (RUN(k, mkbuf(YO_F32, YO_SHAPE(N, N), a), out))
        NEAR(out, YO_F32, N * N, c, 1e-300);
}

/* c = max (a b / 2 + 1, 0) for an M x N matrix A and a square matrix B.  */
static void relu(int m, int n, const float *a, const float *b, float *c)
{
    multiply(m, n, n, a, b, c);
    for (int e = 0; e < m * n; e++)
        c[e] = c[e] / 2 + 1 > 0 ? c[e] / 2 + 1 : 0;
}

/* A network: a definition that calls two others, in one kernel twice.  */
static void nested(void)
{
    enum { B = 9, M = 24, N = 24 };
    yo_def *mul = mkmul(B, M, N), *fma = mkfma(YO_F32), *layer = yo_newdef(ctx);
    yo_ten *x = yo_arg(layer, YO_F32, YO_SHAPE(B, M));
    yo_ten *w = yo_arg(layer, YO_F32, YO_SHAPE(M, N));
    yo_ten *i = yo_axis(layer, B), *j = yo_axis(layer, N), *v, *y, *z;
    yo_kern *k = yo_newkern(ctx);
    float *a = some(YO_F32, B * M), *b = some(YO_F32, M * N), c[B * N];
    float d[B * N];
    yo_buf *out = mkbuf(YO_F32, YO_SHAPE(B, N), NULL);

    v = yo_at(yo_call(mul, x, w), i, j);
    v = yo_call(fma, v, yo_float(v, 0.5), yo_int(v, 1));
    yo_ret(layer, yo_bind(yo_max(v, yo_int(v, 0)), i, j));

    y = yo_arg(k, YO_F32, YO_SHAPE(B, M));
    z = yo_arg(k, YO_F32, YO_SHAPE(M, N));
    v = yo_arg(k, YO_F32, YO_SHAPE(B, N));
    yo_store(v, yo_call(layer, yo_call(layer, y, z), z));

    relu(B, M, a, b, c);
    relu(B, N, c, b, d);

    if (RUN(k, mkbuf(YO_F32, YO_SHAPE(B, M), a),
            mkbuf(YO_F32, YO_SHAPE(M, N), b), out))
        NEAR(out, YO_F32, B * N, d, 1e-300);
}

/* A definition without axes in its arguments, whose axes meet those of the
   caller: each call sums a table of its own.  */
static void capture(void)
{
    enum { N = 30, M = 8 };
    yo_def *d = yo_newdef(ctx);
    yo_ten *x = yo_arg(d, YO_I32, YO_SCALAR), *l = yo_axis(d, M);
    yo_kern *k = yo_newkern(ctx);
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(N)), *i = yo_axis(k, N);
    yo_ten *n = yo_cast(i, YO_I32);
    int32_t want[N];
    yo_buf *b = mkbuf(YO_I32, YO_SHAPE(N), NULL);

    /* The sum of x^2 + l is 8 x^2 + 28.  */
    yo_ret(d, yo_reduce(YO_ADD, yo_add(yo_mul(x, x), yo_cast(l, YO_I32)), l));
    yo_store(yo_at(y, i), yo_call(d, yo_add(yo_call(d, n), n)));
    for (int e = 0; e < N; e++) {
        int32_t v = 8 * e * e + 28 + e;

        want[e] = 8 * v * v + 28;
    }

    if (RUN(k, b))
        EXPECT(b, YO_I32, N, want);
}

/* A deep chain of definitions, each of which calls the one before twice.  */
static void deep(void)
{
    enum { N = 10 };
    yo_def *before = yo_newdef(ctx);
    yo_ten *x = yo_arg(before, YO_U32, YO_SHAPE(N));
    yo_kern *k = yo_newkern(ctx);
    uint32_t *a = some(YO_U32, N), b[N];
    yo_buf *c;

    yo_ret(before, yo_add(x, yo_int(x, 1)));
    for (int s = 0; s < 6; s++) {
        yo_def *d = yo_newdef(ctx);

        x = yo_arg(d, YO_U32, YO_SHAPE(N));
        yo_ret(d, yo_call(before, yo_call(before, x)));
        before = d;
    }

    for (int e = 0; e < N; e++)
        b[e] = a[e] + 64;
    x = yo_arg(k, YO_U32, YO_SHAPE(N));
    yo_store(x, yo_call(before, x));
    c = mkbuf(YO_U32, YO_SHAPE(N), a);

    if (RUN(k, c))
        EXPECT(c, YO_U32, N, b);
}

/* A definition in two kernels, in a loop, and with a constant inside.  */
static void shared(void)
{
    static const float table[4] = {1, -2, 3, 4};
    yo_def *d = yo_newdef(ctx);
    yo_ten *x = yo_arg(d, YO_F32, YO_SHAPE(4)), *y;

    yo_ret(d, yo_add(x, yo_const(d, YO_F32, YO_SHAPE(4), table)));

    for (int s = 1; s < 3; s++) {
        yo_kern *k = yo_newkern(ctx);
        float a[4] = {5, 6, 7, 8}, b[4];
        yo_buf *c = mkbuf(YO_F32, YO_SHAPE(4), a);

        y = yo_arg(k, YO_F32, YO_SHAPE(4));
        CHECK(yo_for(k, 3 * s));
        yo_store(y, yo_call(d, y));
        yo_end(k);
        for (int e = 0; e < 4; e++)
            b[e] = a[e] + 3 * (float)s * table[e];

        if (RUN(k, c))
            EXPECT(c, YO_F32, 4, b);
    }
}

MAIN(TEST(scalars), TEST(tensors), TEST(nested), TEST(capture), TEST(deep),
     TEST(shared))
