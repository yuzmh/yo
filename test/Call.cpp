/* Definitions and their calls.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Return a definition of a b + c on scalars of type T.  */
static Function mkfma(ElementType t)
{
    Function d = ctx->createFunction();
    Tensor a = d.addArgument(t, {}), b = d.addArgument(t, {});
    Tensor c = d.addArgument(t, {});

    d.setResult(add(mul(a, b), c));

    return d;
}

/* Return a definition of the product of an M x K and a K x N matrix.  */
static Function mkmul(int64_t m, int64_t k, int64_t n)
{
    Function d = ctx->createFunction();
    Tensor a = d.addArgument(F32, {m, k});
    Tensor b = d.addArgument(F32, {k, n});
    Tensor i = d.createAxis(m), j = d.createAxis(n), l = d.createAxis(k);
    Tensor v = reduce(BinaryOp::Add, mul(a(i, l), b(l, j)), {l});

    d.setResult(bind(v, {i, j}));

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
    Function fma = mkfma(F32);
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F32, {N});
    Tensor y = k.addArgument(F32, {N});
    Tensor i = k.createAxis(N), v = x(i);
    float *a = some(F32, N), b[N];
    Buffer c = mkbuf(F32, {N}, nullptr);

    /* ((x + 2) x - 3) x + i  */
    v = fma(x.getInt(1), v, x.getInt(2));
    v = fma(v, x(i), x.getFloat(-3));
    v = fma(v, x(i), cast(i, F32));
    store(y(i), v);
    for (int e = 0; e < N; e++)
        b[e] = ((a[e] + 2) * a[e] - 3) * a[e] + (float)e;

    if (RUN(k, mkbuf(F32, {N}, a), c))
        NEAR(c, F32, N, b, 1e-300);
}

/* A definition with tensors, called several times with its own results.  */
static void tensors(void)
{
    enum { N = 21 };
    Function mul = mkmul(N, N, N);
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F32, {N, N});
    Tensor y = k.addArgument(F32, {N, N}), two = mul(x, x);
    float *a = some(F32, N * N), b[N * N], c[N * N];
    Buffer out = mkbuf(F32, {N, N}, nullptr);

    store(y, add(mul(two, x), two));
    multiply(N, N, N, a, a, b);
    multiply(N, N, N, b, a, c);
    for (int e = 0; e < N * N; e++)
        c[e] += b[e];

    if (RUN(k, mkbuf(F32, {N, N}, a), out))
        NEAR(out, F32, N * N, c, 1e-300);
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
    Function mul = mkmul(B, M, N), fma = mkfma(F32), layer = ctx->createFunction();
    Tensor x = layer.addArgument(F32, {B, M});
    Tensor w = layer.addArgument(F32, {M, N});
    Tensor i = layer.createAxis(B), j = layer.createAxis(N), v, y, z;
    Kernel k = ctx->createKernel();
    float *a = some(F32, B * M), *b = some(F32, M * N), c[B * N];
    float d[B * N];
    Buffer out = mkbuf(F32, {B, N}, nullptr);

    v = mul(x, w)(i, j);
    v = fma(v, v.getFloat(0.5), v.getInt(1));
    layer.setResult(bind(max(v, v.getInt(0)), {i, j}));

    y = k.addArgument(F32, {B, M});
    z = k.addArgument(F32, {M, N});
    v = k.addArgument(F32, {B, N});
    store(v, layer(layer(y, z), z));

    relu(B, M, a, b, c);
    relu(B, N, c, b, d);

    if (RUN(k, mkbuf(F32, {B, M}, a),
            mkbuf(F32, {M, N}, b), out))
        NEAR(out, F32, B * N, d, 1e-300);
}

/* A definition without axes in its arguments, whose axes meet those of the
   caller: each call sums a table of its own.  */
static void capture(void)
{
    enum { N = 30, M = 8 };
    Function d = ctx->createFunction();
    Tensor x = d.addArgument(I32, {}), l = d.createAxis(M);
    Kernel k = ctx->createKernel();
    Tensor y = k.addArgument(I32, {N}), i = k.createAxis(N);
    Tensor n = cast(i, I32);
    int32_t want[N];
    Buffer b = mkbuf(I32, {N}, nullptr);

    /* The sum of x^2 + l is 8 x^2 + 28.  */
    d.setResult(reduce(BinaryOp::Add, add(mul(x, x), cast(l, I32)), {l}));
    store(y(i), d(add(d(n), n)));
    for (int e = 0; e < N; e++) {
        int32_t v = 8 * e * e + 28 + e;

        want[e] = 8 * v * v + 28;
    }

    if (RUN(k, b))
        EXPECT(b, I32, N, want);
}

/* A deep chain of definitions, each of which calls the one before twice.  */
static void deep(void)
{
    enum { N = 10 };
    Function before = ctx->createFunction();
    Tensor x = before.addArgument(U32, {N});
    Kernel k = ctx->createKernel();
    uint32_t *a = some(U32, N), b[N];
    Buffer c;

    before.setResult(add(x, x.getInt(1)));
    for (int s = 0; s < 6; s++) {
        Function d = ctx->createFunction();

        x = d.addArgument(U32, {N});
        d.setResult(before(before(x)));
        before = d;
    }

    for (int e = 0; e < N; e++)
        b[e] = a[e] + 64;
    x = k.addArgument(U32, {N});
    store(x, before(x));
    c = mkbuf(U32, {N}, a);

    if (RUN(k, c))
        EXPECT(c, U32, N, b);
}

/* A definition in two kernels, in a loop, and with a constant inside.  */
static void shared(void)
{
    static const float table[4] = {1, -2, 3, 4};
    Function d = ctx->createFunction();
    Tensor x = d.addArgument(F32, {4}), y;

    d.setResult(add(x, d.createConstant(F32, {4}, table)));

    for (int s = 1; s < 3; s++) {
        Kernel k = ctx->createKernel();
        float a[4] = {5, 6, 7, 8}, b[4];
        Buffer c = mkbuf(F32, {4}, a);

        y = k.addArgument(F32, {4});
        CHECK(k.beginLoop(3 * s));
        store(y, d(y));
        k.endLoop();
        for (int e = 0; e < 4; e++)
            b[e] = a[e] + 3 * (float)s * table[e];

        if (RUN(k, c))
            EXPECT(c, F32, 4, b);
    }
}

MAIN(TEST(scalars), TEST(tensors), TEST(nested), TEST(capture), TEST(deep),
     TEST(shared))
