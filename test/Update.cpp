/* Updates of places that several indices may lead to.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Count N numbers of type T into BINS bins.  */
static void histogram(ElementType t, int64_t n, int64_t bins)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(t, {n});
    Tensor y = k.addArgument(I32, {bins});
    Tensor i = k.createAxis(n), at = cast(x(i), Index);
    void *a = mem(bytes(t, n));
    int32_t *want = mem(4 * (size_t)bins);
    Buffer b;

    for (int64_t j = 0; j < bins; j++)
        want[j] = (int32_t)j;
    b = mkbuf(I32, {bins}, want);

    update(BinaryOp::Add, y(at), y.getInt(1));
    for (int64_t j = 0; j < n; j++) {
        int64_t bin = between(0, bins - 1);

        save(a, t, j, num{(uint64_t)bin, 0});
        want[bin]++;
    }

    if (!RUN(k, mkbuf(t, {n}, a), b) || !EXPECT(b, I32, bins, want))
        printf("  %lld numbers in %lld bins\n", (long long)n, (long long)bins);
}

static void histograms(void)
{
    histogram(U8, 1, 256);
    histogram(U8, 1000, 256);
    histogram(U8, 1000003, 256);
    histogram(I32, 300000, 1);
    histogram(I32, 300000, 100000);
    histogram(Bool, 100001, 2);
}

/* All operations and types, with a value for each index.  */
static void kind(BinaryOp op, ElementType t, int64_t n)
{
    enum { BINS = 17 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(t, {n}), y = k.addArgument(t, {BINS});
    Tensor p = k.addArgument(U8, {n}), i = k.createAxis(n);
    void *a = some(t, n), *want = some(t, BINS);
    uint8_t *place = mem((size_t)n);
    Buffer b = mkbuf(t, {BINS}, want);

    update(op, y(cast(p(i), Index)), x(i));
    for (int64_t j = 0; j < n; j++) {
        num old, v = load(a, t, j);

        /* Products of floats need few digits.  */
        if (op == BinaryOp::Mul) {
            v.f = between(0, 1) ? 1 : between(0, 1) ? -2 : 0.5;
            save(a, t, j, v);
        }
        place[j] = (uint8_t)between(0, BINS - 1);
        old = load(want, t, place[j]);
        save(want, t, place[j], refbin(op, t, old, v));
    }

    if (!RUN(k, mkbuf(t, {n}, a), b,
             mkbuf(U8, {n}, place)) ||
        !NEAR(b, t, BINS, want, isreal(t) ? 1e-300 : 0))
        printf("  operation %d with %lld elements of type 0x%x\n", op,
               (long long)n, t.getRaw());
}

static void kinds(void)
{
    static const ElementType types[] = {Bool, getUnsigned(4), I8, U8, I16,
                                     I32, U32, U64, F16, F32,
                                     F64};

    for (int number = int(BinaryOp::Add); number <= int(BinaryOp::Xor); number++) {
        BinaryOp op = BinaryOp(number);

        for (size_t i = 0; i < std::size(types); i++) {
            if (!isreal(types[i]) || op < BinaryOp::And)
                kind(op, types[i], 100);
        }
    }
}

/* Enough for several threads.  */
static void large(void)
{
    static const ElementType types[] = {getUnsigned(4), I16, I64, F64};

    for (size_t i = 0; i < std::size(types); i++) {
        kind(BinaryOp::Add, types[i], 200001);
        kind(BinaryOp::Max, types[i], 200001);
    }
}

/* Each index has a place of its own, or all have the same one.  */
static void plain(void)
{
    enum { M = 13, N = 40 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F32, {M, N});
    Tensor y = k.addArgument(F32, {M, N});
    Tensor z = k.addArgument(F32, {M});
    Tensor w = k.addArgument(F32, {});
    Tensor i = k.createAxis(M), j = k.createAxis(N), v = x(i, j);
    float(*a)[N] = some(F32, M * N), (*b)[N] = some(F32, M * N);
    float *c = some(F32, M), d = 3;
    Buffer e[4] = {
        mkbuf(F32, {M, N}, a), mkbuf(F32, {M, N}, b),
        mkbuf(F32, {M}, c), mkbuf(F32, {}, &d)};

    update(BinaryOp::Mul, y(i, j), v);
    update(BinaryOp::Add, z(i), v);
    update(BinaryOp::Add, w, v);

    for (int p = 0; p < M * N; p++) {
        b[p / N][p % N] *= a[p / N][p % N];
        c[p / N] += a[p / N][p % N];
        d += a[p / N][p % N];
    }

    if (RUN(k, e[0], e[1], e[2], e[3])) {
        NEAR(e[1], F32, M * N, b, 1e-300);
        NEAR(e[2], F32, M, c, 1e-300);
        NEAR(e[3], F32, 1, &d, 1e-300);
    }
}

/* Positions from two axes, as in a transposed convolution.  */
static void overlap(void)
{
    enum { M = 90, N = 5 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {M});
    Tensor f = k.addArgument(I32, {N});
    Tensor y = k.addArgument(I32, {M + N - 1});
    Tensor i = k.createAxis(M), j = k.createAxis(N);
    uint32_t *a = some(I32, M), *b = some(I32, N), c[M + N - 1] = {0};
    Buffer d = mkbuf(I32, {M + N - 1}, nullptr);

    store(y, y.getInt(0));
    update(BinaryOp::Add, y(add(i, j)), mul(x(i), f(j)));
    for (int p = 0; p < M * N; p++)
        c[p / N + p % N] += a[p / N] * b[p % N];

    if (RUN(k, mkbuf(I32, {M}, a), mkbuf(I32, {N}, b), d))
        EXPECT(d, I32, M + N - 1, c);
}

/* Without an operation, one of the values stays.  */
static void collide(void)
{
    enum { N = 1000, BINS = 7 };
    Kernel k = ctx->createKernel();
    Tensor y = k.addArgument(I32, {BINS + 1}), i = k.createAxis(N);
    int32_t have[BINS + 1] = {0};
    Buffer b = mkbuf(I32, {BINS + 1}, have);

    store(y(rem(i, i.getInt(BINS))), add(cast(i, I32), y.getInt(BINS)));
    if (!RUN(k, b))
        return;

    CHECK(b.read(have));
    CHECK(have[BINS] == 0);
    for (int j = 0; j < BINS; j++)
        CHECK(have[j] >= BINS && have[j] < N + BINS && have[j] % BINS == j);
}

/* An update that reads what it changes sees only old elements.  */
static void readold(void)
{
    enum { N = 64 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N}), i = k.createAxis(N);
    Tensor half = div(i, i.getInt(2));
    uint32_t *a = some(I32, N), b[N];
    Buffer c = mkbuf(I32, {N}, a);

    update(BinaryOp::Add, x(half), x(i));
    memcpy(b, a, sizeof b);
    for (int e = 0; e < N; e++)
        b[e / 2] += a[e];

    if (RUN(k, c))
        EXPECT(c, I32, N, b);
}

/* Types between the powers of two wrap around at their own width.  */
static void narrow(void)
{
    static const ElementType types[] = {getSigned(3), getUnsigned(3), getSigned(12), getUnsigned(12),
                                     getSigned(17), getUnsigned(33)};
    enum { N = 41 };

    for (size_t e = 0; e < std::size(types); e++) {
        ElementType t = types[e];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(t, {N}), y = k.addArgument(t, {N});
        Tensor i = k.createAxis(N), at = x(rem(i, i.getInt(N)));
        void *a = some(t, N), *b = some(t, N);
        Buffer c = mkbuf(t, {N}, a);

        update(BinaryOp::Add, at, y(i));
        update(BinaryOp::Min, at, x.getInt(1));
        for (int64_t j = 0; j < N; j++) {
            num v = refbin(BinaryOp::Add, t, load(a, t, j), load(b, t, j));

            save(a, t, j, refbin(BinaryOp::Min, t, v, num{1, 1}));
        }

        if (!RUN(k, c, mkbuf(t, {N}, b)) || !EXPECT(c, t, N, a))
            printf("  type 0x%x\n", t.getRaw());
    }
}

/* A part of one tensor fills another, which an update changes after that.  */
static void partcopy(void)
{
    enum { N = 9 };
    Kernel k = ctx->createKernel();
    Tensor a = k.addArgument(I32, {2 * N});
    Tensor x = k.addArgument(I32, {N}), i = k.createAxis(N);
    int32_t *b = some(I32, 2 * N), c[N];
    Buffer d = mkbuf(I32, {N}, nullptr);

    store(x(i), a(add(i, i.getInt(4))));
    update(BinaryOp::Max, x(div(i, i.getInt(2))), x.getInt(0));

    for (int e = 0; e < N; e++)
        c[e] = e <= (N - 1) / 2 && b[e + 4] < 0 ? 0 : b[e + 4];
    if (RUN(k, mkbuf(I32, {2 * N}, b), d))
        EXPECT(d, I32, N, c);
}

MAIN(TEST(histograms), TEST(kinds), TEST(large), TEST(plain), TEST(overlap),
     TEST(collide), TEST(readold), TEST(narrow), TEST(partcopy))
