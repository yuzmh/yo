/* Loops of kernels.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Return the axis I plus X.  */
static yo_ten *plus(yo_ten *i, int64_t x)
{
    return yo_add(i, yo_int(i, x));
}

/* A sum over neighbors, STEPS times.  With SWAP, the kernel copies the result
   back in each iteration, and otherwise it computes in place.  */
static void stencil(int64_t steps, bool swap)
{
    enum { M = 30, N = 41 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(M, N));
    yo_ten *y = swap ? yo_arg(k, YO_I32, YO_SHAPE(M, N)) : x;
    yo_ten *i = plus(yo_axis(k, M - 2), 1), *j = plus(yo_axis(k, N - 2), 1);
    uint32_t(*a)[N] = some(YO_I32, M * N), (*b)[N] = mem(4 * M * N);
    yo_buf *in = mkbuf(YO_I32, YO_SHAPE(M, N), a), *out;

    out = mkbuf(YO_I32, YO_SHAPE(M, N), a);
    memcpy(b, a, 4 * M * N);

    CHECK(yo_for(k, steps));
    yo_ten *v = yo_add(yo_at(x, plus(i, -1), j), yo_at(x, plus(i, 1), j));
    v = yo_add(v, yo_add(yo_at(x, i, plus(j, -1)), yo_at(x, i, plus(j, 1))));
    yo_store(yo_at(y, i, j), v);
    if (swap)
        yo_store(x, y);
    yo_end(k);

    for (int64_t s = 0; s < steps; s++) {
        for (int p = 1; p < M - 1; p++) {
            for (int q = 1; q < N - 1; q++)
                b[p][q] = a[p - 1][q] + a[p + 1][q] + a[p][q - 1] + a[p][q + 1];
        }
        memcpy(a, b, 4 * M * N);
    }

    if (swap ? RUN(k, in, out) : RUN(k, in)) {
        if (!EXPECT(in, YO_I32, M * N, a) ||
            (swap && !EXPECT(out, YO_I32, M * N, a)))
            printf("  %lld steps\n", (long long)steps);
    }
}

static void stencils(void)
{
    static const int64_t steps[] = {0, 1, 2, 3, 10};

    for (size_t i = 0; i < COUNT(steps); i++) {
        stencil(steps[i], true);
        stencil(steps[i], false);
    }
}

/* A stencil that exchanges two variables, without a copy in the program.  */
static void exchange(void)
{
    enum { N = 100 };

    for (int64_t steps = 0; steps < 6; steps++) {
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(N));
        yo_ten *now = yo_var(k, YO_F32, YO_SHAPE(N));
        yo_ten *next = yo_var(k, YO_F32, YO_SHAPE(N)), *old;
        yo_ten *i = yo_axis(k, N), *last = yo_int(i, N - 1);
        float *a = some(YO_F32, N), b[N];
        yo_buf *c = mkbuf(YO_F32, YO_SHAPE(N), a);

        yo_store(now, x);
        yo_store(next, yo_int(x, 0));
        CHECK(yo_for(k, steps));
        old = yo_add(now, yo_int(x, 0));
        yo_store(yo_at(now, i),
                 yo_add(yo_at(next, i), yo_at(old, yo_sub(last, i))));
        yo_store(next, old);
        yo_end(k);
        yo_store(x, yo_sub(now, next));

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

        if (!RUN(k, c) || !NEAR(c, YO_F32, N, a, 1e-300))
            printf("  %lld steps\n", (long long)steps);
    }
}

/* A loop without iterations changes nothing, and what follows it runs.  */
static void never(void)
{
    enum { N = 20 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(N)), *n;
    int32_t *a = some(YO_I32, N), b[N];
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(N), a);
    yo_buf *d = mkbuf(YO_I32, YO_SHAPE(N), NULL);

    n = yo_for(k, 0);
    yo_store(x, yo_cast(n, YO_I32));
    yo_end(k);
    yo_store(y, yo_add(x, yo_int(x, 1)));

    for (int e = 0; e < N; e++)
        b[e] = (int32_t)((uint32_t)a[e] + 1);
    if (RUN(k, c, d)) {
        EXPECT(c, YO_I32, N, a);
        EXPECT(d, YO_I32, N, b);
    }
}

/* The numbers of nested iterations as values and as positions.  */
static void nested(void)
{
    enum { M = 6, N = 9, L = 35 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(M, N, L));
    yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(L));
    yo_ten *i = yo_axis(k, L), *p, *q, *v;
    int32_t a[M][N][L], b[L] = {0};
    yo_buf *c = mkbuf(YO_I32, YO_SHAPE(M, N, L), NULL);
    yo_buf *d = mkbuf(YO_I32, YO_SHAPE(L), NULL);

    yo_store(y, yo_int(y, 0));
    p = yo_for(k, M);
    q = yo_for(k, N);
    v = yo_add(yo_mul(yo_cast(p, YO_I32), yo_int(y, 100)), yo_cast(q, YO_I32));
    yo_store(y, yo_add(y, v));
    yo_store(yo_at(x, p, q, i), yo_at(y, i));
    yo_end(k);
    yo_store(yo_at(y, i), yo_sub(yo_at(y, i), yo_cast(i, YO_I32)));
    yo_end(k);

    for (int e = 0; e < M * N * L; e++) {
        int s = e % L;

        b[s] += e / L / N * 100 + e / L % N;
        a[0][0][e] = b[s];
        if (e / L % N == N - 1)
            b[s] -= s;
    }

    if (RUN(k, c, d)) {
        EXPECT(c, YO_I32, M * N * L, a);
        EXPECT(d, YO_I32, L, b);
    }
}

/* Places that a loop does not touch keep their values, also when others move
   between them.  */
static void several(void)
{
    enum { N = 44 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x[4], *old;
    int32_t *a[4], t[N];
    yo_buf *b[4];

    for (int i = 0; i < 4; i++) {
        x[i] = yo_arg(k, YO_I32, YO_SHAPE(N));
        a[i] = some(YO_I32, N);
        b[i] = mkbuf(YO_I32, YO_SHAPE(N), a[i]);
    }

    /* The first three rotate, and the last stays.  */
    CHECK(yo_for(k, 5));
    old = yo_xor(x[0], yo_int(x[0], 0));
    yo_store(x[0], x[1]);
    yo_store(x[1], x[2]);
    yo_store(x[2], yo_add(old, x[3]));
    yo_end(k);

    for (int s = 0; s < 5; s++) {
        memcpy(t, a[0], sizeof t);
        memcpy(a[0], a[1], sizeof t);
        memcpy(a[1], a[2], sizeof t);
        for (int e = 0; e < N; e++)
            a[2][e] = (int32_t)((uint32_t)t[e] + (uint32_t)a[3][e]);
    }

    if (RUN(k, b[0], b[1], b[2], b[3])) {
        for (int i = 0; i < 4; i++) {
            if (!EXPECT(b[i], YO_I32, N, a[i]))
                printf("  argument %d\n", i);
        }
    }
}

/* What a loop computes in the same way each time, and what depends on the
   iteration before.  */
static void power(void)
{
    enum { N = 12 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_U64, YO_SHAPE(N, N));
    yo_ten *y = yo_arg(k, YO_U64, YO_SHAPE(N, N));
    yo_ten *i = yo_axis(k, N), *j = yo_axis(k, N), *l = yo_axis(k, N);
    uint64_t(*a)[N] = some(YO_U64, N * N), b[N][N], c[N][N];
    yo_buf *out = mkbuf(YO_U64, YO_SHAPE(N, N), NULL);

    yo_store(y, x);
    CHECK(yo_for(k, 7));
    yo_store(yo_at(y, i, j),
             yo_reduce(YO_ADD, yo_mul(yo_at(y, i, l), yo_at(x, l, j)), l));
    yo_end(k);

    memcpy(b, a, sizeof b);
    for (int s = 0; s < 7; s++) {
        memset(c, 0, sizeof c);
        for (int e = 0; e < N * N * N; e++)
            c[e / N / N][e / N % N] +=
                b[e / N / N][e % N] * a[e % N][e / N % N];
        memcpy(b, c, sizeof b);
    }

    if (RUN(k, mkbuf(YO_U64, YO_SHAPE(N, N), a), out))
        EXPECT(out, YO_U64, N * N, b);
}

/* Prefix sums: positions depend on the iteration.  */
static void prefix(void)
{
    enum { N = 60 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I64, YO_SHAPE(N)), *n;
    int64_t *a = some(YO_I64, N);
    yo_buf *b = mkbuf(YO_I64, YO_SHAPE(N), a);

    n = yo_for(k, N - 1);
    yo_store(yo_at(x, plus(n, 1)), yo_add(yo_at(x, plus(n, 1)), yo_at(x, n)));
    yo_end(k);
    for (int e = 1; e < N; e++)
        a[e] = (int64_t)((uint64_t)a[e] + (uint64_t)a[e - 1]);

    if (RUN(k, b))
        EXPECT(b, YO_I64, N, a);
}

/* Two loops, with work between them, and constants inside.  */
static void two(void)
{
    enum { N = 50 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N)), *v, *c;
    int32_t *a = some(YO_I32, N), ones[N];
    yo_buf *b = mkbuf(YO_I32, YO_SHAPE(N), a);

    for (int e = 0; e < N; e++)
        ones[e] = e;

    v = yo_var(k, YO_I32, YO_SHAPE(N));
    yo_store(v, yo_int(v, 1));
    CHECK(yo_for(k, 3));
    c = yo_const(k, YO_I32, YO_SHAPE(N), ones);
    yo_store(v, yo_add(v, c));
    yo_end(k);
    yo_store(v, yo_mul(v, yo_int(v, 2)));
    CHECK(yo_for(k, 4));
    yo_store(x, yo_add(x, v));
    yo_end(k);

    for (int e = 0; e < N; e++)
        a[e] = (int32_t)((uint32_t)a[e] + 4 * 2 * (1 + 3 * (uint32_t)e));
    if (RUN(k, b))
        EXPECT(b, YO_I32, N, a);
}

MAIN(TEST(stencils), TEST(exchange), TEST(never), TEST(nested), TEST(several),
     TEST(power), TEST(prefix), TEST(two))
