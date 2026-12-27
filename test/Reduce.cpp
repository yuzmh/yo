/* Reductions.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* An operation and a type that go together.  */
static bool goes(BinaryOp op, ElementType t)
{
    return !isreal(t) || op < BinaryOp::And;
}

/* Return N elements for a reduction with OP that floats do without
   rounding.  */
static void *input(BinaryOp op, ElementType t, int64_t n)
{
    void *p = some(t, n);

    for (int64_t i = 0; i < n && isreal(t); i++) {
        num v = {0, between(0, 1)};

        /* Large products and sums of small floats have too many digits.  */
        if (op == BinaryOp::Mul)
            v.f = between(0, 20) ? 1 : between(0, 1) ? 2 : -0.5;
        if (op < BinaryOp::Min)
            save(p, t, i, v);
    }

    return p;
}

/* All elements of a row become one.  */
static void whole(BinaryOp op, ElementType t, int64_t n)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(t, {n}), y = k.addArgument(t, {});
    Tensor i = k.createAxis(n);
    void *a = input(op, t, n), *want = mem(bytes(t, 1));
    Buffer b = mkbuf(t, {}, nullptr), c = mkbuf(t, {n}, a);
    num sum = load(a, t, 0);

    store(y, reduce(op, x(i), {i}));
    for (int64_t j = 1; j < n; j++)
        sum = refbin(op, t, sum, load(a, t, j));
    save(want, t, 0, sum);

    /* The order of the two zeros is not defined.  */
    if (!RUN(k, c, b) || !NEAR(b, t, 1, want, isreal(t) ? 1e-300 : 0))
        printf("  operation %d of %lld elements of type 0x%x\n", op,
               (long long)n, t.getRaw());
    b.release();
    c.release();
}

static void kinds(void)
{
    static const ElementType types[] = {Bool, I8, U8, I16, I32,
                                     U32, I64, F16, F32, F64};

    for (int number = int(BinaryOp::Add); number <= int(BinaryOp::Xor); number++) {
        BinaryOp op = BinaryOp(number);

        for (size_t i = 0; i < std::size(types); i++) {
            if (goes(op, types[i]))
                whole(op, types[i], types[i] == F16 ? 203 : 1003);
        }
    }
}

static void sizes(void)
{
    static const int64_t all[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 64, 65,
                                  127, 129, 255, 4095, 4097};

    for (size_t i = 0; i < std::size(all); i++) {
        whole(BinaryOp::Add, F32, all[i]);
        whole(BinaryOp::Min, I16, all[i]);
    }
}

/* Large ones run on several threads.  */
static void large(void)
{
    static const int64_t all[] = {(1 << 17) - 1, 1 << 17, (1 << 17) + 1,
                                  1000003};

    for (size_t i = 0; i < std::size(all); i++) {
        whole(BinaryOp::Add, F32, all[i]);
        whole(BinaryOp::Add, I64, all[i]);
        whole(BinaryOp::Xor, U8, all[i]);
        whole(BinaryOp::Max, F64, all[i]);
    }
}

/* Each set of the axes of a tensor with three dimensions.  */
static void axes(int set, const int64_t dims[3])
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F32, {dims, 3}), i[3], in[3], out[3], v, y;
    int64_t n = product({dims, 3}), kept[3], m;
    int ins = 0, outs = 0;
    float *a = some(F32, n), *want;
    Buffer b;

    for (int d = 0; d < 3; d++) {
        i[d] = k.createAxis(dims[d]);
        if (set >> d & 1) {
            in[ins++] = i[d];
        } else {
            kept[outs] = dims[d];
            out[outs++] = i[d];
        }
    }
    m = product({kept, size_t(outs)});
    want = mem(bytes(F32, m));

    y = k.addArgument(F32, {kept, size_t(outs)});
    b = mkbuf(F32, {kept, size_t(outs)}, nullptr);
    v = reduce(BinaryOp::Add, x(i[0], i[1], i[2]), {in, size_t(ins)});
    store(outs ? y.at({out, size_t(outs)}) : y, v);

    for (int64_t e = 0; e < n; e++) {
        int64_t at[3] = {e / dims[2] / dims[1], e / dims[2] % dims[1],
                         e % dims[2]};
        int64_t place = 0;

        for (int d = 0; d < 3; d++)
            place = set >> d & 1 ? place : place * dims[d] + at[d];
        want[place] += a[e];
    }

    if (!RUN(k, mkbuf(F32, {dims, 3}, a), b) ||
        !NEAR(b, F32, m, want, 1e-300))
        printf("  axes %d of %lld x %lld x %lld\n", set, (long long)dims[0],
               (long long)dims[1], (long long)dims[2]);
}

static void several(void)
{
    static const int64_t shapes[][3] = {{3, 5, 7}, {16, 8, 32}, {33, 1, 17},
                                        {61, 40, 53}};

    for (size_t s = 0; s < std::size(shapes); s++) {
        for (int set = 1; set < 8; set++)
            axes(set, shapes[s]);
    }
}

/* A reduction inside of another, used twice: the variance of rows.  */
static void nested(void)
{
    enum { M = 14, N = 64 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F64, {M, N});
    Tensor y = k.addArgument(F64, {M});
    Tensor i = k.createAxis(M), j = k.createAxis(N), v = x(i, j);
    Tensor n = x.getInt(N), mean = div(reduce(BinaryOp::Add, v, {j}), n);
    Tensor far = sub(v, mean);
    double(*a)[N] = some(F64, M * N), want[M];
    Buffer b = mkbuf(F64, {M}, nullptr);

    store(y(i), div(reduce(BinaryOp::Add, mul(far, far), {j}), n));

    for (int p = 0; p < M; p++) {
        double sum = 0, squares = 0;

        for (int q = 0; q < N; q++)
            sum += a[p][q];
        for (int q = 0; q < N; q++)
            squares += (a[p][q] - sum / N) * (a[p][q] - sum / N);
        want[p] = squares / N;
    }

    if (RUN(k, mkbuf(F64, {M, N}, a), b))
        NEAR(b, F64, M, want, 1e-14);
}

/* A number that does not depend on the axis counts for each index.  */
static void unused(void)
{
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(I32, {6});
    Tensor y = k.addArgument(I32, {});
    Tensor z = k.addArgument(I32, {6}), i = k.createAxis(6);
    Tensor j = k.createAxis(10);
    int32_t a[6] = {1, -2, 3, 4, 5, 6}, all = 0, each[6];
    Buffer b = mkbuf(I32, {}, nullptr);
    Buffer c = mkbuf(I32, {6}, nullptr);

    store(y, reduce(BinaryOp::Add, x(i), {i, j}));
    store(z(i), reduce(BinaryOp::Add, x(i), {j}));
    for (int e = 0; e < 6; e++) {
        all += 10 * a[e];
        each[e] = 10 * a[e];
    }

    if (RUN(k, mkbuf(I32, {6}, a), b, c)) {
        EXPECT(b, I32, 1, &all);
        EXPECT(c, I32, 6, each);
    }
}

/* NaN in one element goes to the minimum and the maximum.  */
static void nans(void)
{
    enum { N = 77 };

    for (int at = 0; at < N; at += 19) {
        Kernel k = ctx->createKernel();
        Tensor x = k.addArgument(F32, {N}), i = k.createAxis(N);
        Tensor y = k.addArgument(F32, {});
        Tensor z = k.addArgument(F32, {});
        float *a = some(F32, N), want = NAN;
        Buffer b = mkbuf(F32, {}, nullptr);
        Buffer c = mkbuf(F32, {}, nullptr);

        a[at] = NAN;
        store(y, reduce(BinaryOp::Min, x(i), {i}));
        store(z, reduce(BinaryOp::Max, x(i), {i}));

        if (RUN(k, mkbuf(F32, {N}, a), b, c)) {
            EXPECT(b, F32, 1, &want);
            EXPECT(c, F32, 1, &want);
        }
    }
}

/* The position of the largest element, by two reductions.  */
static void argmax(void)
{
    enum { N = 501 };
    Kernel k = ctx->createKernel();
    Tensor x = k.addArgument(F32, {N}), i = k.createAxis(N);
    Tensor y = k.addArgument(Index, {}), v = x(i);
    Tensor most = reduce(BinaryOp::Max, v, {i}), n = cast(i, I64);
    Tensor at = select(eq(v, most), n, n.getInt(N));
    float *a = some(F32, N);
    int64_t want = 0;
    Buffer b = mkbuf(Index, {}, nullptr);

    store(y, cast(reduce(BinaryOp::Min, at, {i}), Index));
    for (int e = 0; e < N; e++)
        want = a[e] > a[want] ? e : want;

    if (RUN(k, mkbuf(F32, {N}, a), b))
        EXPECT(b, Index, 1, &want);
}

MAIN(TEST(kinds), TEST(sizes), TEST(large), TEST(several), TEST(nested),
     TEST(unused), TEST(nans), TEST(argmax))
