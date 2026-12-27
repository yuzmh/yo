/* Kernels that read and write the same memory.
   SPDX-License-Identifier: MIT  */

#include "test.h"

enum { N = 5003 };

/* Return the axis I plus X.  */
static Tensor plus(Tensor i, int64_t x)
{
    return add(i, i.getInt(x));
}

/* x = f (x), which can work in place.  */
static void inplace(void)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N});
    uint32_t *a = some(I32, N);
    Buffer b = mkbuf(I32, {N}, a);

    store(x, add(mul(x, x), x.getInt(1)));

    for (int s = 0; s < 3; s++) {
        for (int e = 0; e < N; e++)
            a[e] = a[e] * a[e] + 1;
        if (RUN(k, b))
            EXPECT(b, I32, N, a);
    }
}

/* x[i + TO] = x[i + FROM] for N - 9 indices, which overlap.  */
static void shift(int64_t from, int64_t to)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N}), i = k.createAxis(N - 9);
    int32_t *a = some(I32, N);
    Buffer b = mkbuf(I32, {N}, a);

    store(x(plus(i, to)), x(plus(i, from)));
    memmove(a + to, a + from, 4 * (N - 9));

    if (!RUN(k, b) || !EXPECT(b, I32, N, a))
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
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N}), i = k.createAxis(N);
    Tensor y = k.addArgument(I32, {M, M});
    Tensor p = k.createAxis(M), q = k.createAxis(M);
    int32_t *a = some(I32, N), *b = some(I32, M * M);
    int32_t *c = mem(4 * N), *d = mem(4 * M * M);
    Buffer e = mkbuf(I32, {N}, a);
    Buffer f = mkbuf(I32, {M, M}, b);

    store(x(i), x(sub(i.getInt(N - 1), i)));
    store(y(p, q), y(q, p));
    for (int s = 0; s < N; s++)
        c[s] = a[N - 1 - s];
    for (int s = 0; s < M * M; s++)
        d[s] = b[s % M * M + s / M];

    if (RUN(k, e, f)) {
        EXPECT(e, I32, N, c);
        EXPECT(f, I32, M * M, d);
    }
}

/* Two arguments change places: with whole tensors, and element by element.  */
static void swap(void)
{
    for (int s = 0; s < 2; s++) {
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(I32, {N});
        Tensor y = k.addArgument(I32, {N}), i = k.createAxis(N);
        Tensor p = x(i), q = y(i);
        int32_t *a = some(I32, N), *b = some(I32, N);
        Buffer c = mkbuf(I32, {N}, a);
        Buffer d = mkbuf(I32, {N}, b);

        if (s)
            store(x, bind(q, {i}));
        else
            store(x(i), q);
        store(y(i), p);

        if (RUN(k, c, d)) {
            EXPECT(c, I32, N, b);
            EXPECT(d, I32, N, a);
        }
    }
}

/* Three arguments rotate, and each one changes.  */
static void rotate(void)
{
    Kernel k = ctx->createKernel();
    Tensor x[3], v[3], i;
    int32_t *a[3];
    Buffer b[3];

    for (int e = 0; e < 3; e++) {
        x[e] = k.addArgument(I32, {N});
        i = i ? i : k.createAxis(N);
        v[e] = x[e](i);
        a[e] = some(I32, N);
        b[e] = mkbuf(I32, {N}, a[e]);
    }
    for (int e = 0; e < 3; e++)
        store(x[e](i), bitXor(v[(e + 1) % 3], v[0].getInt(e)));

    if (!RUN(k, b[0], b[1], b[2]))
        return;

    for (int e = 0; e < 3; e++) {
        int32_t *want = mem(4 * N);

        for (int s = 0; s < N; s++)
            want[s] = a[(e + 1) % 3][s] ^ e;
        EXPECT(b[e], I32, N, want);
    }
}

/* A copy of one argument, before the argument changes, and one after it.  */
static void copies(void)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N});
    Tensor y = k.addArgument(I32, {N});
    Tensor z = k.addArgument(I32, {N});
    int32_t *a = some(I32, N), *b = mem(4 * N);
    Buffer c = mkbuf(I32, {N}, a);
    Buffer d = mkbuf(I32, {N}, nullptr);
    Buffer e = mkbuf(I32, {N}, nullptr);

    store(y, x);
    store(x, bitNot(x));
    store(z, x);
    for (int s = 0; s < N; s++)
        b[s] = ~a[s];

    if (RUN(k, c, d, e)) {
        EXPECT(c, I32, N, b);
        EXPECT(d, I32, N, a);
        EXPECT(e, I32, N, b);
    }
}

/* Elements that are stored one after another into the same argument.  */
static void sequence(void)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {4}), i = k.createAxis(4);
    Tensor p[4], t;
    int32_t a[4] = {10, 20, 30, 40}, b[4] = {40, 40, 33, 33};
    Buffer c = mkbuf(I32, {4}, a);

    for (int e = 0; e < 4; e++)
        p[e] = i.getInt(e);
    t = x(p[3]);
    store(x(p[3]), x.getInt(33));
    store(x(p[2]), x(p[3]));
    store(x(p[0]), t);
    store(x(p[1]), x(p[0]));

    if (RUN(k, c))
        EXPECT(c, I32, 4, b);
}

/* A buffer that is written must not be another argument too, but two inputs
   may share one.  */
static void twice(void)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N});
    Tensor y = k.addArgument(I32, {N});
    Tensor z = k.addArgument(I32, {N});
    int32_t *a = some(I32, N), *b = mem(4 * N);
    Buffer c = mkbuf(I32, {N}, a);
    Buffer d = mkbuf(I32, {N}, a);

    store(z, add(x, y));
    for (int s = 0; s < N; s++)
        b[s] = (int32_t)(2 * (uint32_t)a[s]);

    CHECK(!k.launch({c, d, c}));
    CHECK(strstr(getLastError(), "stores into buffer 2"));
    CHECK(!k.launch({c, d, d}));
    if (EXPECT(d, I32, N, a) && RUN(k, c, c, d))
        EXPECT(d, I32, N, b);
}

MAIN(TEST(inplace), TEST(shifts), TEST(turn), TEST(swap), TEST(rotate),
     TEST(copies), TEST(sequence), TEST(twice))
