/* Positions: transposition, shifts, broadcasts, and positions from memory.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* Return the axis I plus X.  */
static Tensor plus(Tensor i, int64_t x)
{
    return add(i, i.getInt(x));
}

/* Transpose matrices of type T.  */
static void transpose(ElementType t, int64_t m, int64_t n)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(t, {m, n}), y = k.addArgument(t, {n, m});
    Tensor i = k.createAxis(m), j = k.createAxis(n);
    void *a = some(t, m * n), *want = mem(bytes(t, m * n));
    Buffer b = mkbuf(t, {n, m}, nullptr);

    store(y(j, i), x(i, j));
    for (int64_t p = 0; p < m * n; p++)
        save(want, t, p % n * m + p / n, load(a, t, p));

    if (!RUN(k, mkbuf(t, {m, n}, a), b) || !EXPECT(b, t, m * n, want))
        printf("  %lld x %lld of type 0x%x\n", (long long)m, (long long)n, t.getRaw());
}

static void transposes(void)
{
    static const ElementType types[] = {U8, F16, F32, F64, getUnsigned(4)};
    static const int64_t shapes[][2] = {{1, 1}, {1, 9}, {8, 8}, {17, 3},
                                        {33, 70}, {300, 301}};

    for (size_t i = 0; i < std::size(types); i++) {
        for (size_t j = 0; j < std::size(shapes); j++)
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

    for (size_t o = 0; o < std::size(orders); o++) {
        const int *p = orders[o];
        const int64_t to[3] = {dims[p[0]], dims[p[1]], dims[p[2]]};
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(F32, dims), y = k.addArgument(F32, to);
        Tensor i[3];
        float *a = some(F32, N), want[N];
        Buffer b = mkbuf(F32, to, nullptr);

        for (int d = 0; d < 3; d++)
            i[d] = k.createAxis(dims[d]);
        store(y(i[p[0]], i[p[1]], i[p[2]]), x(i[0], i[1], i[2]));

        for (int64_t e = 0; e < N; e++) {
            int64_t at[3] = {e / 162, e / 18 % 9, e % 18};

            want[(at[p[0]] * to[1] + at[p[1]]) * to[2] + at[p[2]]] = a[e];
        }

        if (!RUN(k, mkbuf(F32, dims, a), b) ||
            !EXPECT(b, F32, N, want))
            printf("  order %d %d %d\n", p[0], p[1], p[2]);
    }
}

/* Sums of neighbors inside of the edge, which keeps its elements.  */
static void shifts(void)
{
    enum { M = 21, N = 50 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {M, N});
    Tensor y = k.addArgument(I32, {M, N});
    Tensor i = plus(k.createAxis(M - 2), 1), j = plus(k.createAxis(N - 2), 1);
    Tensor up = x(sub(i, i.getInt(1)), j);
    Tensor down = x(plus(i, 1), j);
    Tensor left = x(i, plus(j, -1)), right = x(i, plus(j, 1));
    int32_t(*a)[N] = some(I32, M * N), (*b)[N] = some(I32, M * N);
    Buffer c = mkbuf(I32, {M, N}, b);

    store(y(i, j), add(add(up, down), sub(left, right)));
    for (int p = 1; p < M - 1; p++) {
        for (int q = 1; q < N - 1; q++)
            b[p][q] = (int32_t)((uint32_t)a[p - 1][q] + (uint32_t)a[p + 1][q] +
                                (uint32_t)a[p][q - 1] - (uint32_t)a[p][q + 1]);
    }

    if (RUN(k, mkbuf(I32, {M, N}, a), c))
        EXPECT(c, I32, M * N, b);
}

/* Rows, columns, scalars and constants in the shape of a matrix.  */
static void broadcast(void)
{
    enum { M = 19, N = 35 };
    static const float three[3] = {10, 20, 30};
    Kernel k = ctx->createKernel();
    Tensor row = k.addArgument(F32, {N});
    Tensor column = k.addArgument(F32, {M});
    Tensor one = k.addArgument(F32, {});
    Tensor y = k.addArgument(F32, {M, N, 3});
    Tensor i = k.createAxis(M), j = k.createAxis(N), l = k.createAxis(3);
    Tensor c = k.createConstant(F32, {3}, three);
    Tensor sum = add(row(j), mul(column(i), one));
    float *a = some(F32, N), *b = some(F32, M), s = 4;
    float want[M][N][3];
    Buffer d = mkbuf(F32, {M, N, 3}, nullptr);

    store(y(i, j, l), add(sum, c(l)));
    for (int p = 0; p < M * N * 3; p++)
        (&want[0][0][0])[p] = a[p / 3 % N] + b[p / 3 / N] * s + three[p % 3];

    if (RUN(k, mkbuf(F32, {N}, a), mkbuf(F32, {M}, b),
            mkbuf(F32, {}, &s), d))
        EXPECT(d, F32, M * N * 3, want);
}

/* One number in all elements, from memory and from a constant.  */
static void fill(void)
{
    enum { N = 71 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I16, {});
    Tensor y = k.addArgument(I16, {N});
    Tensor z = k.addArgument(I16, {N, 2});
    int16_t five = 5, a[N], b[2 * N];
    Buffer c = mkbuf(I16, {N}, nullptr);
    Buffer d = mkbuf(I16, {N, 2}, nullptr);

    store(y, x);
    store(z, x.getInt(-7));
    for (int i = 0; i < 2 * N; i++)
        a[i / 2] = 5, b[i] = -7;

    if (RUN(k, mkbuf(I16, {}, &five), c, d)) {
        EXPECT(c, I16, N, a);
        EXPECT(d, I16, 2 * N, b);
    }
}

/* y[i][j] = x[p[i]][j], and y[i] = x[i][q[i]].  */
static void gather(void)
{
    enum { M = 40, N = 33 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F32, {M, N});
    Tensor p = k.addArgument(I32, {M});
    Tensor q = k.addArgument(U8, {M});
    Tensor y = k.addArgument(F32, {M, N});
    Tensor z = k.addArgument(F32, {M});
    Tensor i = k.createAxis(M), j = k.createAxis(N);
    float(*a)[N] = some(F32, M * N), rows[M][N], ones[M];
    int32_t r[M];
    uint8_t c[M];
    Buffer b = mkbuf(F32, {M, N}, nullptr);
    Buffer d = mkbuf(F32, {M}, nullptr);

    store(y(i, j), x(cast(p(i), Index), j));
    store(z(i), x(i, cast(q(i), Index)));

    for (int e = 0; e < M; e++) {
        r[e] = (int32_t)between(0, M - 1);
        c[e] = (uint8_t)between(0, N - 1);
        memcpy(rows[e], a[r[e]], sizeof rows[e]);
        ones[e] = a[e][c[e]];
    }

    if (RUN(k, mkbuf(F32, {M, N}, a), mkbuf(I32, {M}, r),
            mkbuf(U8, {M}, c), b, d)) {
        EXPECT(b, F32, M * N, rows);
        EXPECT(d, F32, M, ones);
    }
}

/* Products and remainders of axes as positions: a reversed row, each second
   element, a turned row, a diagonal, and a flat view.  */
static void computed(void)
{
    enum { N = 48 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N, N}), y[5], at[5][2];
    Tensor i = k.createAxis(N), zero = i.getInt(0), n = i.getInt(N);
    Tensor two = i.getInt(2);
    int32_t(*a)[N] = some(I32, N * N), want[5][N];
    Buffer b[6] = {mkbuf(I32, {N, N}, a)};

    for (int e = 0; e < 5; e++) {
        y[e] = k.addArgument(I32, {N});
        b[e + 1] = mkbuf(I32, {N}, nullptr);
        at[e][0] = zero;
    }
    at[0][1] = sub(i.getInt(N - 1), i);
    at[1][1] = rem(mul(i, two), n);
    at[2][1] = rem(plus(i, 7), n);
    at[3][0] = at[3][1] = i;
    at[4][0] = div(i, two);
    at[4][1] = rem(i, two);

    for (int e = 0; e < 5; e++)
        store(y[e](i), x(at[e][0], at[e][1]));

    for (int e = 0; e < N; e++) {
        want[0][e] = a[0][N - 1 - e];
        want[1][e] = a[0][2 * e % N];
        want[2][e] = a[0][(e + 7) % N];
        want[3][e] = a[e][e];
        want[4][e] = a[e / 2][e % 2];
    }

    if (run(__FILE__, __LINE__, k, b)) {
        for (int e = 0; e < 5; e++) {
            if (!EXPECT(b[e + 1], I32, N, want[e]))
                printf("  position %d\n", e);
        }
    }
}

/* Stores into a row, a column, a block, one element, and each third.  */
static void parts(void)
{
    enum { M = 23, N = 37 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F64, {M, N});
    Tensor i = k.createAxis(M), j = k.createAxis(N), l = k.createAxis(11);
    Tensor three = i.getInt(3);
    double(*a)[N] = some(F64, M * N);
    Buffer b = mkbuf(F64, {M, N}, a);

    store(x(three, j), x.getInt(100));
    store(x(i, three), cast(i, F64));
    store(x(plus(l, 5), plus(j, 0)), cast(j, F64));
    store(x(i.getInt(M - 1), i.getInt(N - 1)), x.getInt(-1));
    store(x(i.getInt(0), mul(l, three)), x.getInt(9));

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
        EXPECT(b, F64, M * N, a);
}

/* A part of one matrix fills another, of which a part changes after that.  */
static void partcopy(void)
{
    enum { M = 40, N = 9 };
    Kernel k = ctx->createKernel();
    Tensor a = k.addArgument(I32, {M, N});
    Tensor x = k.addArgument(I32, {N, N}), at;
    Tensor i = k.createAxis(N), j = k.createAxis(N);
    int32_t(*b)[N] = some(I32, M * N), c[N][N];
    Buffer d = mkbuf(I32, {N, N}, nullptr);

    store(x(i, j), a(plus(i, 21), j));
    at = x(k.createAxis(5), plus(k.createAxis(6), 3));
    store(at, bitNot(at));

    for (int p = 0; p < N; p++) {
        for (int q = 0; q < N; q++)
            c[p][q] = p < 5 && q >= 3 ? ~b[p + 21][q] : b[p + 21][q];
    }

    if (RUN(k, mkbuf(I32, {M, N}, b), d))
        EXPECT(d, I32, N * N, c);
}

/* Axes as numbers in several types.  */
static void value(void)
{
    enum { M = 9, N = 300 };
    static const ElementType types[] = {U8, I32, U64, F32, F16,
                                     Bool, Index};

    for (size_t e = 0; e < std::size(types); e++) {
        ElementType t = types[e];
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(t, {M, N});
        Tensor i = k.createAxis(M), j = k.createAxis(N);
        Tensor sum = add(mul(i, i.getInt(7)), j);
        void *want = mem(bytes(t, M * N));
        Buffer b = mkbuf(t, {M, N}, nullptr);

        store(x(i, j), cast(sum, t));
        for (int64_t p = 0; p < M * N; p++) {
            num v = {(uint64_t)(p / N * 7 + p % N), 0};

            save(want, t, p, refcast(Index, t, v));
        }

        if (!RUN(k, b) || !EXPECT(b, t, M * N, want))
            printf("  type 0x%x\n", t.getRaw());
    }
}

/* yo_bind makes a tensor, which can be used in several ways.  */
static void bind(void)
{
    enum { M = 12, N = 26 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {M, N});
    Tensor y = k.addArgument(I32, {N, M});
    Tensor z = k.addArgument(I32, {N});
    Tensor i = k.createAxis(M), j = k.createAxis(N);
    Tensor turned = bind(mul(x(i, j), x.getInt(3)), {j, i});
    int32_t(*a)[N] = some(I32, M * N), first[N][M], last[N];
    Buffer b = mkbuf(I32, {N, M}, nullptr);
    Buffer c = mkbuf(I32, {N}, nullptr);

    store(y, add(turned, x.getInt(1)));
    store(z(j), turned(j, i.getInt(5)));

    for (int p = 0; p < N * M; p++)
        first[p / M][p % M] = (int32_t)((uint32_t)a[p % M][p / M] * 3 + 1);
    for (int p = 0; p < N; p++)
        last[p] = (int32_t)((uint32_t)a[5][p] * 3);

    if (RUN(k, mkbuf(I32, {M, N}, a), b, c)) {
        EXPECT(b, I32, N * M, first);
        EXPECT(c, I32, N, last);
    }
}

/* The most dimensions, some of length 1.  */
static void rank8(void)
{
    static const int64_t shape[8] = {2, 1, 3, 2, 1, 2, 3, 5};
    enum { N = 360 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F32, shape), y = k.addArgument(F32, shape);
    Tensor i[8];
    float *a = some(F32, N), want[N];
    Buffer b = mkbuf(F32, shape, nullptr);

    for (int d = 0; d < 8; d++)
        i[d] = k.createAxis(shape[d]);
    store(y.at({i, size_t(8)}), neg(x.at({i, size_t(8)})));
    for (int e = 0; e < N; e++)
        want[e] = -a[e];

    if (RUN(k, mkbuf(F32, shape, a), b))
        EXPECT(b, F32, N, want);
}

/* A value that was read before a store keeps the old elements.  */
static void before(void)
{
    enum { N = 100 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {N});
    Tensor y = k.addArgument(I32, {N});
    Tensor i = k.createAxis(N), old = x(i);
    int32_t *a = some(I32, N), first[N], last[N];
    Buffer b = mkbuf(I32, {N}, a);
    Buffer c = mkbuf(I32, {N}, nullptr);

    store(old, x.getInt(6));
    store(y(i), sub(x(i), old));
    for (int e = 0; e < N; e++) {
        first[e] = 6;
        last[e] = (int32_t)(6 - (uint32_t)a[e]);
    }

    if (RUN(k, b, c)) {
        EXPECT(b, I32, N, first);
        EXPECT(c, I32, N, last);
    }
}

MAIN(TEST(transposes), TEST(permute), TEST(shifts), TEST(broadcast), TEST(fill),
     TEST(gather), TEST(computed), TEST(parts), TEST(partcopy), TEST(value),
     TEST(bind), TEST(rank8), TEST(before))
