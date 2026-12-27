/* Packed types with less than 8 bits.
   SPDX-License-Identifier: MIT  */

#include "test.h"

static const ElementType types[] = {Bool, getSigned(1), getUnsigned(2), getSigned(2), getUnsigned(3),
                                 getSigned(3), getUnsigned(4), getSigned(4)};
static const int64_t sizes[] = {1, 2, 3, 5, 7, 8, 9, 15, 17, 31, 33, 63, 65,
                                127, 130, 1001};

/* Return N random elements, and random bits behind them up to the end of the
   last byte.  */
static void *anybits(ElementType t, int64_t n)
{
    unsigned char *p = mem(bytes(t, n));

    for (size_t i = 0; i < bytes(t, n); i++)
        p[i] = (unsigned char)rnd();

    return p;
}

/* z = x + y for all types and many sizes.  */
static void sums(void)
{
    for (size_t i = 0; i < std::size(types) * std::size(sizes); i++) {
        ElementType t = types[i % std::size(types)];
        int64_t n = sizes[i / std::size(types)];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(t, {n}), y = k.addArgument(t, {n});
        Tensor z = k.addArgument(t, {n});
        void *a = some(t, n), *b = some(t, n), *want = mem(bytes(t, n));
        Buffer c = mkbuf(t, {n}, nullptr);

        store(z, add(x, y));
        for (int64_t j = 0; j < n; j++)
            save(want, t, j, refbin(BinaryOp::Add, t, load(a, t, j), load(b, t, j)));

        if (!RUN(k, mkbuf(t, {n}, a), mkbuf(t, {n}, b), c) ||
            !EXPECT(c, t, n, want))
            printf("  %lld elements of type 0x%x\n", (long long)n, t.getRaw());
    }
}

/* From packed to wide elements, and back.  */
static void widen(void)
{
    for (size_t i = 0; i < std::size(types); i++) {
        enum { N = 133 };
        ElementType t = types[i];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(t, {N}), n = k.createAxis(N);
        Tensor y = k.addArgument(I32, {N});
        Tensor z = k.addArgument(t, {N});
        void *a = some(t, N), *wide = mem(4 * N), *want = mem(bytes(t, N));
        Buffer b = mkbuf(I32, {N}, nullptr);
        Buffer c = mkbuf(t, {N}, nullptr);

        store(y(n), cast(x(n), I32));
        store(z, cast(mul(y, y.getInt(3)), t));

        for (int64_t j = 0; j < N; j++) {
            num v = refcast(t, I32, load(a, t, j));

            save(wide, I32, j, v);
            v.i *= 3;
            save(want, t, j, refcast(I32, t, v));
        }

        if (!RUN(k, mkbuf(t, {N}, a), b, c) ||
            !EXPECT(b, I32, N, wide) || !EXPECT(c, t, N, want))
            printf("  type 0x%x\n", t.getRaw());
    }
}

/* Store N numbers from position FIRST on in a row of SIZE, and check that
   nothing around them changes.  */
static void part(ElementType t, int64_t first, int64_t n, int64_t size)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(t, {size}), y = k.addArgument(t, {n});
    Tensor i = k.createAxis(n);
    void *a = anybits(t, size), *b = some(t, n);
    Buffer c = mkbuf(t, {size}, a);

    store(x(add(i, i.getInt(first))), y(i));
    for (int64_t j = 0; j < n; j++)
        save(a, t, first + j, load(b, t, j));

    if (!RUN(k, c, mkbuf(t, {n}, b)) || !EXPECT(c, t, size, a))
        printf("  type 0x%x, %lld elements from %lld of %lld\n", t.getRaw(),
               (long long)n, (long long)first, (long long)size);
}

static void parts(void)
{
    static const int64_t where[][3] = {
        {0, 1, 9},   {1, 1, 9},   {8, 1, 9},   {3, 5, 11},   {1, 7, 8},
        {5, 64, 77}, {8, 64, 80}, {7, 65, 90}, {0, 100, 101}};

    for (size_t i = 0; i < std::size(where); i++) {
        for (size_t j = 0; j < std::size(types); j += 2)
            part(types[j], where[i][0], where[i][1], where[i][2]);
    }
}

/* A column of a matrix shares its bytes with the columns beside it.  */
static void column(void)
{
    enum { R = 301, C = 7 };

    for (size_t i = 0; i < std::size(types); i++) {
        ElementType t = types[i];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(t, {R, C}), n = k.createAxis(R);
        Tensor at = x(n, n.getInt(3));
        void *a = some(t, R * C);
        Buffer b = mkbuf(t, {R, C}, a);

        store(at, bitNot(at));
        for (int64_t j = 3; j < R * C; j += C)
            save(a, t, j, refun(UnaryOp::Not, t, load(a, t, j)));

        if (!RUN(k, b) || !EXPECT(b, t, R * C, a))
            printf("  type 0x%x\n", t.getRaw());
    }
}

/* Threads that write to neighbors must not lose anything.  */
static void large(void)
{
    enum { N = 1000003 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N}), n = k.createAxis(N);
    Tensor y = k.addArgument(Bool, {N + 5});
    Tensor at = y(add(n, n.getInt(3)));
    int32_t *a = some(I32, N);
    void *want = anybits(Bool, N + 5);
    Buffer b = mkbuf(Bool, {N + 5}, want);

    store(at, lt(x(n), x.getInt(0)));
    for (int64_t i = 0; i < N; i++)
        save(want, Bool, i + 3, num{a[i] < 0, 0});

    if (RUN(k, mkbuf(I32, {N}, a), b))
        EXPECT(b, Bool, N + 5, want);
}

/* Single bits at positions from memory.  */
static void dynamic(void)
{
    enum { N = 77, M = 203 };

    for (size_t i = 0; i < std::size(types); i++) {
        ElementType t = types[i];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(t, {M}), y = k.addArgument(t, {N});
        Tensor z = k.addArgument(t, {M}), n = k.createAxis(N);
        Tensor p = k.addArgument(U8, {N});
        Tensor at = cast(p(n), Index);
        void *a = some(t, M), *read = mem(bytes(t, N)), *put = some(t, M);
        uint8_t place[N];
        Buffer b[] = {mkbuf(t, {M}, a), mkbuf(t, {N}, nullptr),
                       mkbuf(t, {M}, put), Buffer()};

        store(y(n), x(at));
        store(z(at), x(n));

        /* Places of their own, as 5 and 203 have no common factor.  */
        for (int j = 0; j < N; j++) {
            place[j] = (uint8_t)(j * 5 % M);
            save(read, t, j, load(a, t, place[j]));
            save(put, t, place[j], load(a, t, j));
        }

        b[3] = mkbuf(U8, {N}, place);
        if (!RUN(k, b[0], b[1], b[2], b[3]) || !EXPECT(b[1], t, N, read) ||
            !EXPECT(b[2], t, M, put))
            printf("  type 0x%x\n", t.getRaw());
    }
}

/* Constants and variables are packed too.  */
static void constant(void)
{
    static const unsigned char data[2] = {0xa6, 0x05};
    static const int32_t want[11] = {0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1};
    static const int32_t pairs[8] = {2, 1, -2, -2, 1, 1, 0, 0};
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {11});
    Tensor y = k.addArgument(I32, {8});
    Tensor v = k.createVariable(getUnsigned(3), {11});
    Tensor c = k.createConstant(Bool, {11}, data);
    Tensor d = k.createConstant(getSigned(2), {8}, data);
    Buffer a = mkbuf(I32, {11}, nullptr);
    Buffer b = mkbuf(I32, {8}, nullptr);
    int32_t signs[8];

    store(v, cast(c, getUnsigned(3)));
    store(x, cast(v, I32));
    store(y, cast(d, I32));

    /* 0xa6 is 2, 1, 2, 2 from the lowest bits, and 2 is -2 with a sign.  */
    memcpy(signs, pairs, sizeof signs);
    signs[0] = -2;

    if (RUN(k, a, b)) {
        EXPECT(a, I32, 11, want);
        EXPECT(b, I32, 8, signs);
    }
}

/* The sum of many small numbers in a wide type.  */
static void counts(void)
{
    enum { N = 4099 };

    for (size_t i = 0; i < std::size(types); i++) {
        ElementType t = types[i];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(t, {N}), n = k.createAxis(N);
        Tensor y = k.addArgument(I32, {});
        Tensor z = k.addArgument(t, {});
        void *a = some(t, N), *most = mem(1);
        int32_t sum = 0;
        num best = load(a, t, 0);
        Buffer b = mkbuf(I32, {}, nullptr);
        Buffer c = mkbuf(t, {}, nullptr);

        store(y, reduce(BinaryOp::Add, cast(x(n), I32), {n}));
        store(z, reduce(BinaryOp::Max, x(n), {n}));

        for (int64_t j = 0; j < N; j++) {
            sum += (int32_t)load(a, t, j).i;
            best = refbin(BinaryOp::Max, t, best, load(a, t, j));
        }
        save(most, t, 0, best);

        if (!RUN(k, mkbuf(t, {N}, a), b, c) ||
            !EXPECT(b, I32, 1, &sum) || !EXPECT(c, t, 1, most))
            printf("  type 0x%x\n", t.getRaw());
    }
}

MAIN(TEST(sums), TEST(widen), TEST(parts), TEST(column), TEST(large),
     TEST(dynamic), TEST(constant), TEST(counts))
