/* Matrix products.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* A product of an M x K and a K x N matrix, or of BATCH of them.  */
struct shape {
    int64_t batch, m, k, n;
    bool turna, turnb;
};

/* Return the matrix X, whose rows I and columns J may be swapped by TURN.  */
static Tensor at(Tensor x, Tensor b, Tensor i, Tensor j, bool turn)
{
    return turn ? x(b, j, i) : x(b, i, j);
}

static Tensor mkarg(Kernel k, ElementType t, int64_t b, int64_t m, int64_t n,
                     bool turn)
{
    return turn ? k.addArgument(t, {b, n, m})
                : k.addArgument(t, {b, m, n});
}

/* Return the M x N matrix number C of X without a turn.  */
static num *straight(ElementType t, const void *x, int64_t c, int64_t m, int64_t n,
                     bool turn)
{
    num *y = mem(sizeof *y * (size_t)(m * n));

    for (int64_t e = 0; e < m * n; e++)
        y[e] = load(x, t, c * m * n + (turn ? e % n * m + e / n : e));

    return y;
}

/* Compute the product WANT of A and B in the type TO.  Integers wrap
   around.  */
static void reference(const struct shape *s, ElementType t, ElementType to,
                      const void *a, const void *b, void *want)
{
    for (int64_t c = 0; c < s->batch; c++) {
        num *x = straight(t, a, c, s->m, s->k, s->turna);
        num *y = straight(t, b, c, s->k, s->n, s->turnb);

        for (int64_t e = 0; e < s->m * s->n; e++) {
            const num *p = x + e / s->n * s->k, *q = y + e % s->n;
            double sum = 0;
            uint64_t bits = 0;

            for (int64_t k = 0; k < s->k && isreal(t); k++)
                sum += (double)p[k].f * (double)q[k * s->n].f;
            for (int64_t k = 0; k < s->k && !isreal(t); k++)
                bits += p[k].i * q[k * s->n].i;
            save(want, to, c * s->m * s->n + e, num{wrap(to, bits), sum});
        }
    }
}

/* Multiply matrices of type T, with the sum in the type TO.  */
static void multiply(shape s, ElementType t, ElementType to)
{
    int64_t na = s.batch * s.m * s.k, nb = s.batch * s.k * s.n;
    int64_t nc = s.batch * s.m * s.n;
    Kernel k = ctx->createKernel();
    Tensor x = mkarg(k, t, s.batch, s.m, s.k, s.turna);
    Tensor y = mkarg(k, t, s.batch, s.k, s.n, s.turnb);
    Tensor z = k.addArgument(to, {s.batch, s.m, s.n});
    Tensor b = k.createAxis(s.batch), i = k.createAxis(s.m);
    Tensor j = k.createAxis(s.n), l = k.createAxis(s.k);
    Tensor p = cast(at(x, b, i, l, s.turna), to);
    Tensor q = cast(at(y, b, l, j, s.turnb), to);
    void *da = some(t, na), *db = some(t, nb), *want = mem(bytes(to, nc));
    const int64_t sa[3] = {s.batch, x.getDim(1), x.getDim(2)};
    const int64_t sb[3] = {s.batch, y.getDim(1), y.getDim(2)};
    Buffer c[3] = {mkbuf(t, sa, da), mkbuf(t, sb, db),
                    mkbuf(to, {s.batch, s.m, s.n}, nullptr)};

    store(z(b, i, j), reduce(BinaryOp::Add, mul(p, q), {l}));
    reference(&s, t, to, da, db, want);

    if (!RUN(k, c[0], c[1], c[2]) || !NEAR(c[2], to, nc, want, 1e-300))
        printf("  %lld times %lld x %lld x %lld, turned %d %d, 0x%x to 0x%x\n",
               (long long)s.batch, (long long)s.m, (long long)s.k,
               (long long)s.n, s.turna, s.turnb, t.getRaw(), to.getRaw());
    for (int e = 0; e < 3; e++)
        c[e].release();
}

static void squares(void)
{
    for (int64_t n = 1; n <= 20; n++)
        multiply(shape{1, n, n, n, false, false}, F32, F32);
    multiply(shape{1, 31, 31, 31, false, false}, F32, F32);
    multiply(shape{1, 64, 64, 64, false, false}, F32, F32);
    multiply(shape{1, 100, 100, 100, false, false}, F32, F32);
}

static void oblong(void)
{
    static const struct shape shapes[] = {
        {1, 257, 129, 77, false, false}, {1, 1, 100, 1, false, false},
        {1, 1, 33, 65, false, false},    {1, 65, 33, 1, false, false},
        {1, 40, 1, 40, false, false},    {1, 3, 500, 7, false, false},
        {1, 6, 9, 300, false, false},    {1, 300, 9, 6, false, false}};

    for (size_t i = 0; i < std::size(shapes); i++)
        multiply(shapes[i], F32, F32);
}

/* Large enough for all levels of the cache, and for threads.  */
static void large(void)
{
    multiply(shape{1, 390, 410, 371, false, false}, F32, F32);
}

static void turned(void)
{
    for (int i = 1; i < 4; i++) {
        multiply(shape{1, 9, 13, 21, (i & 1) != 0, (i & 2) != 0}, F32, F32);
        multiply(shape{1, 70, 90, 50, (i & 1) != 0, (i & 2) != 0}, F32, F32);
    }
}

static void batches(void)
{
    multiply(shape{5, 7, 11, 13, false, false}, F32, F32);
    multiply(shape{3, 50, 60, 70, false, true}, F32, F32);
    multiply(shape{200, 4, 4, 4, false, false}, F32, F32);
}

static void types(void)
{
    static const ElementType pairs[][2] = {
        {F64, F64}, {U8, I32},  {I8, I32},
        {I32, I32}, {F16, F32}, {BF16, F32},
        {F16, F16}, {I16, I64}};

    for (size_t i = 0; i < std::size(pairs); i++) {
        multiply(shape{1, 5, 6, 7, false, false}, pairs[i][0],
                 pairs[i][1]);
        multiply(shape{1, 45, 38, 51, false, false}, pairs[i][0],
                 pairs[i][1]);
    }
}

/* z = max (a b + bias, 0) + z, with a view of a larger matrix as a.  */
static void joined(void)
{
    enum { M = 37, K = 24, N = 53 };
    Kernel k = ctx->createKernel();
    Tensor a = k.addArgument(F32, {M + 2, K + 3});
    Tensor b = k.addArgument(F32, {K, N});
    Tensor bias = k.addArgument(F32, {N});
    Tensor z = k.addArgument(F32, {M, N});
    Tensor i = k.createAxis(M), j = k.createAxis(N), l = k.createAxis(K);
    Tensor part = a(add(i, i.getInt(2)), add(l, l.getInt(1)));
    Tensor sum = reduce(BinaryOp::Add, mul(part, b(l, j)), {l});
    float(*x)[K + 3] = some(F32, (M + 2) * (K + 3));
    float(*y)[N] = some(F32, K * N), *w = some(F32, N);
    float(*c)[N] = some(F32, M * N);
    Buffer out = mkbuf(F32, {M, N}, c);

    sum = max(add(sum, bias(j)), sum.getInt(0));
    store(z(i, j), add(sum, z(i, j)));

    for (int e = 0; e < M * N; e++) {
        float s = w[e % N];

        for (int p = 0; p < K; p++)
            s += x[e / N + 2][p + 1] * y[p][e % N];
        c[e / N][e % N] += s > 0 ? s : 0;
    }

    if (RUN(k, mkbuf(F32, {M + 2, K + 3}, x),
            mkbuf(F32, {K, N}, y), mkbuf(F32, {N}, w),
            out))
        NEAR(out, F32, M * N, c, 1e-300);
}

/* a b c, with the first product only inside of the kernel, and a square, whose
   operands are the same memory.  */
static void chain(void)
{
    enum { N = 34 };
    Kernel k = ctx->createKernel();
    Tensor a = k.addArgument(F64, {N, N});
    Tensor z = k.addArgument(F64, {N, N});
    Tensor i = k.createAxis(N), j = k.createAxis(N), l = k.createAxis(N);
    Tensor two = bind(reduce(BinaryOp::Add, mul(a(i, l), a(l, j)), {l}), {i, j});
    struct shape s = {1, N, N, N, false, false};
    void *x = some(F64, N * N), *y = mem(8 * N * N), *w = mem(8 * N * N);
    Buffer out = mkbuf(F64, {N, N}, nullptr);

    store(z(i, j), reduce(BinaryOp::Add, mul(two(i, l), a(l, j)), {l}));
    reference(&s, F64, F64, x, x, y);
    reference(&s, F64, F64, y, x, w);

    if (RUN(k, mkbuf(F64, {N, N}, x), out))
        NEAR(out, F64, N * N, w, 1e-300);
}

/* A matrix and a vector.  */
static void vector(void)
{
    enum { M = 129, N = 67 };
    Kernel k = ctx->createKernel();
    Tensor a = k.addArgument(F32, {M, N});
    Tensor x = k.addArgument(F32, {N});
    Tensor y = k.addArgument(F32, {M});
    Tensor i = k.createAxis(M), j = k.createAxis(N);
    float(*p)[N] = some(F32, M * N), *q = some(F32, N), want[M] = {0};
    Buffer out = mkbuf(F32, {M}, nullptr);

    store(y(i), reduce(BinaryOp::Add, mul(a(i, j), x(j)), {j}));
    for (int e = 0; e < M * N; e++)
        want[e / N] += p[e / N][e % N] * q[e % N];

    if (RUN(k, mkbuf(F32, {M, N}, p), mkbuf(F32, {N}, q),
            out))
        NEAR(out, F32, M, want, 1e-300);
}

MAIN(TEST(squares), TEST(oblong), TEST(large), TEST(turned), TEST(batches),
     TEST(types), TEST(joined), TEST(chain), TEST(vector))
