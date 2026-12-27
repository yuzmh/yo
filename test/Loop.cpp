/* Loops of kernels.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Return the axis I plus X.  */
static Tensor plus(Tensor i, int64_t x)
{
    return add(i, i.getInt(x));
}

/* A sum over neighbors, STEPS times.  With SWAP, the kernel copies the result
   back in each iteration, and otherwise it computes in place.  */
static void stencil(int64_t steps, bool swap)
{
    enum { M = 30, N = 41 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {M, N});
    Tensor y = swap ? k.addArgument(I32, {M, N}) : x;
    Tensor i = plus(k.createAxis(M - 2), 1), j = plus(k.createAxis(N - 2), 1);
    uint32_t(*a)[N] = some(I32, M * N), (*b)[N] = mem(4 * M * N);
    Buffer in = mkbuf(I32, {M, N}, a), out;

    out = mkbuf(I32, {M, N}, a);
    memcpy(b, a, 4 * M * N);

    CHECK(k.beginLoop(steps));
    Tensor v = add(x(plus(i, -1), j), x(plus(i, 1), j));
    v = add(v, add(x(i, plus(j, -1)), x(i, plus(j, 1))));
    store(y(i, j), v);
    if (swap)
        store(x, y);
    k.endLoop();

    for (int64_t s = 0; s < steps; s++) {
        for (int p = 1; p < M - 1; p++) {
            for (int q = 1; q < N - 1; q++)
                b[p][q] = a[p - 1][q] + a[p + 1][q] + a[p][q - 1] + a[p][q + 1];
        }
        memcpy(a, b, 4 * M * N);
    }

    if (swap ? RUN(k, in, out) : RUN(k, in)) {
        if (!EXPECT(in, I32, M * N, a) ||
            (swap && !EXPECT(out, I32, M * N, a)))
            printf("  %lld steps\n", (long long)steps);
    }
}

static void stencils(void)
{
    static const int64_t steps[] = {0, 1, 2, 3, 10};

    for (size_t i = 0; i < std::size(steps); i++) {
        stencil(steps[i], true);
        stencil(steps[i], false);
    }
}

/* A stencil that exchanges two variables, without a copy in the program.  */
static void exchange(void)
{
    enum { N = 100 };

    for (int64_t steps = 0; steps < 6; steps++) {
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(F32, {N});
        Tensor now = k.createVariable(F32, {N});
        Tensor next = k.createVariable(F32, {N}), old;
        Tensor i = k.createAxis(N), last = i.getInt(N - 1);
        float *a = some(F32, N), b[N];
        Buffer c = mkbuf(F32, {N}, a);

        store(now, x);
        store(next, x.getInt(0));
        CHECK(k.beginLoop(steps));
        old = add(now, x.getInt(0));
        store(now(i), add(next(i), old(sub(last, i))));
        store(next, old);
        k.endLoop();
        store(x, sub(now, next));

        memset(b, 0, sizeof b);
        for (int64_t s = 0; s < steps; s++) {
            float c1[N];

            for (int e = 0; e < N; e++)
                c1[e] = b[e] + a[N - 1 - e];
            memcpy(b, a, sizeof b);
            memcpy(a, c1, sizeof c1);
        }
        for (int e = 0; e < N; e++)
            a[e] -= b[e];

        if (!RUN(k, c) || !NEAR(c, F32, N, a, 1e-300))
            printf("  %lld steps\n", (long long)steps);
    }
}

/* A loop without iterations changes nothing, and what follows it runs.  */
static void never(void)
{
    enum { N = 20 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N});
    Tensor y = k.addArgument(I32, {N}), n;
    int32_t *a = some(I32, N), b[N];
    Buffer c = mkbuf(I32, {N}, a);
    Buffer d = mkbuf(I32, {N}, nullptr);

    n = k.beginLoop(0);
    store(x, cast(n, I32));
    k.endLoop();
    store(y, add(x, x.getInt(1)));

    for (int e = 0; e < N; e++)
        b[e] = (int32_t)((uint32_t)a[e] + 1);
    if (RUN(k, c, d)) {
        EXPECT(c, I32, N, a);
        EXPECT(d, I32, N, b);
    }
}

/* The numbers of nested iterations as values and as positions.  */
static void nested(void)
{
    enum { M = 6, N = 9, L = 35 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {M, N, L});
    Tensor y = k.addArgument(I32, {L});
    Tensor i = k.createAxis(L), p, q, v;
    int32_t a[M][N][L], b[L] = {0};
    Buffer c = mkbuf(I32, {M, N, L}, nullptr);
    Buffer d = mkbuf(I32, {L}, nullptr);

    store(y, y.getInt(0));
    p = k.beginLoop(M);
    q = k.beginLoop(N);
    v = add(mul(cast(p, I32), y.getInt(100)), cast(q, I32));
    store(y, add(y, v));
    store(x(p, q, i), y(i));
    k.endLoop();
    store(y(i), sub(y(i), cast(i, I32)));
    k.endLoop();

    for (int e = 0; e < M * N * L; e++) {
        int s = e % L;

        b[s] += e / L / N * 100 + e / L % N;
        (&a[0][0][0])[e] = b[s];
        if (e / L % N == N - 1)
            b[s] -= s;
    }

    if (RUN(k, c, d)) {
        EXPECT(c, I32, M * N * L, a);
        EXPECT(d, I32, L, b);
    }
}

/* Places that a loop does not touch keep their values, also when others move
   between them.  */
static void several(void)
{
    enum { N = 44 };
    Kernel k = ctx->createKernel();
    Tensor x[4], old;
    int32_t *a[4], t[N];
    Buffer b[4];

    for (int i = 0; i < 4; i++) {
        x[i] = k.addArgument(I32, {N});
        a[i] = some(I32, N);
        b[i] = mkbuf(I32, {N}, a[i]);
    }

    /* The first three rotate, and the last stays.  */
    CHECK(k.beginLoop(5));
    old = bitXor(x[0], x[0].getInt(0));
    store(x[0], x[1]);
    store(x[1], x[2]);
    store(x[2], add(old, x[3]));
    k.endLoop();

    for (int s = 0; s < 5; s++) {
        memcpy(t, a[0], sizeof t);
        memcpy(a[0], a[1], sizeof t);
        memcpy(a[1], a[2], sizeof t);
        for (int e = 0; e < N; e++)
            a[2][e] = (int32_t)((uint32_t)t[e] + (uint32_t)a[3][e]);
    }

    if (RUN(k, b[0], b[1], b[2], b[3])) {
        for (int i = 0; i < 4; i++) {
            if (!EXPECT(b[i], I32, N, a[i]))
                printf("  argument %d\n", i);
        }
    }
}

/* What a loop computes in the same way each time, and what depends on the
   iteration before.  */
static void power(void)
{
    enum { N = 12 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(U64, {N, N});
    Tensor y = k.addArgument(U64, {N, N});
    Tensor i = k.createAxis(N), j = k.createAxis(N), l = k.createAxis(N);
    uint64_t(*a)[N] = some(U64, N * N), b[N][N], c[N][N];
    Buffer out = mkbuf(U64, {N, N}, nullptr);

    store(y, x);
    CHECK(k.beginLoop(7));
    store(y(i, j), reduce(BinaryOp::Add, mul(y(i, l), x(l, j)), {l}));
    k.endLoop();

    memcpy(b, a, sizeof b);
    for (int s = 0; s < 7; s++) {
        memset(c, 0, sizeof c);
        for (int e = 0; e < N * N * N; e++)
            c[e / N / N][e / N % N] +=
                b[e / N / N][e % N] * a[e % N][e / N % N];
        memcpy(b, c, sizeof b);
    }

    if (RUN(k, mkbuf(U64, {N, N}, a), out))
        EXPECT(out, U64, N * N, b);
}

/* Prefix sums: positions depend on the iteration.  */
static void prefix(void)
{
    enum { N = 60 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I64, {N}), n;
    int64_t *a = some(I64, N);
    Buffer b = mkbuf(I64, {N}, a);

    n = k.beginLoop(N - 1);
    store(x(plus(n, 1)), add(x(plus(n, 1)), x(n)));
    k.endLoop();
    for (int e = 1; e < N; e++)
        a[e] = (int64_t)((uint64_t)a[e] + (uint64_t)a[e - 1]);

    if (RUN(k, b))
        EXPECT(b, I64, N, a);
}

/* Two loops, with work between them, and constants inside.  */
static void two(void)
{
    enum { N = 50 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N}), v, c;
    int32_t *a = some(I32, N), ones[N];
    Buffer b = mkbuf(I32, {N}, a);

    for (int e = 0; e < N; e++)
        ones[e] = e;

    v = k.createVariable(I32, {N});
    store(v, v.getInt(1));
    CHECK(k.beginLoop(3));
    c = k.createConstant(I32, {N}, ones);
    store(v, add(v, c));
    k.endLoop();
    store(v, mul(v, v.getInt(2)));
    CHECK(k.beginLoop(4));
    store(x, add(x, v));
    k.endLoop();

    for (int e = 0; e < N; e++)
        a[e] = (int32_t)((uint32_t)a[e] + 4 * 2 * (1 + 3 * (uint32_t)e));
    if (RUN(k, b))
        EXPECT(b, I32, N, a);
}

MAIN(TEST(stencils), TEST(exchange), TEST(never), TEST(nested), TEST(several),
     TEST(power), TEST(prefix), TEST(two))
