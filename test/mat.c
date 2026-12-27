/* Matrix products.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* A product of an M x K and a K x N matrix, or of BATCH of them.  */
struct shape {
    int64_t batch, m, k, n;
    bool turna, turnb;
};

/* Return the matrix X, whose rows I and columns J may be swapped by TURN.  */
static yo_ten *at(yo_ten *x, yo_ten *b, yo_ten *i, yo_ten *j, bool turn)
{
    return turn ? yo_at(x, b, j, i) : yo_at(x, b, i, j);
}

static yo_ten *mkarg(yo_kern *k, yo_dtype t, int64_t b, int64_t m, int64_t n,
                     bool turn)
{
    return turn ? yo_arg(k, t, YO_SHAPE(b, n, m))
                : yo_arg(k, t, YO_SHAPE(b, m, n));
}

/* Return the M x N matrix number C of X without a turn.  */
static num *straight(yo_dtype t, const void *x, int64_t c, int64_t m, int64_t n,
                     bool turn)
{
    num *y = mem(sizeof *y * (size_t)(m * n));

    for (int64_t e = 0; e < m * n; e++)
        y[e] = load(x, t, c * m * n + (turn ? e % n * m + e / n : e));

    return y;
}

/* Compute the product WANT of A and B in the type TO.  Integers wrap
   around.  */
static void reference(const struct shape *s, yo_dtype t, yo_dtype to,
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
            save(want, to, c * s->m * s->n + e, (num){wrap(to, bits), sum});
        }
    }
}

/* Multiply matrices of type T, with the sum in the type TO.  */
static void multiply(const struct shape *s, yo_dtype t, yo_dtype to)
{
    int64_t na = s->batch * s->m * s->k, nb = s->batch * s->k * s->n;
    int64_t nc = s->batch * s->m * s->n;
    yo_kern *k = yo_newkern(ctx);
    yo_ten *x = mkarg(k, t, s->batch, s->m, s->k, s->turna);
    yo_ten *y = mkarg(k, t, s->batch, s->k, s->n, s->turnb);
    yo_ten *z = yo_arg(k, to, YO_SHAPE(s->batch, s->m, s->n));
    yo_ten *b = yo_axis(k, s->batch), *i = yo_axis(k, s->m);
    yo_ten *j = yo_axis(k, s->n), *l = yo_axis(k, s->k);
    yo_ten *p = yo_cast(at(x, b, i, l, s->turna), to);
    yo_ten *q = yo_cast(at(y, b, l, j, s->turnb), to);
    void *da = some(t, na), *db = some(t, nb), *want = mem(bytes(to, nc));
    const int64_t sa[3] = {s->batch, yo_dim(x, 1), yo_dim(x, 2)};
    const int64_t sb[3] = {s->batch, yo_dim(y, 1), yo_dim(y, 2)};
    yo_buf *c[3] = {mkbuf(t, 3, sa, da), mkbuf(t, 3, sb, db),
                    mkbuf(to, YO_SHAPE(s->batch, s->m, s->n), NULL)};

    yo_store(yo_at(z, b, i, j), yo_reduce(YO_ADD, yo_mul(p, q), l));
    reference(s, t, to, da, db, want);

    if (!RUN(k, c[0], c[1], c[2]) || !NEAR(c[2], to, nc, want, 1e-300))
        printf("  %lld times %lld x %lld x %lld, turned %d %d, 0x%x to 0x%x\n",
               (long long)s->batch, (long long)s->m, (long long)s->k,
               (long long)s->n, s->turna, s->turnb, t, to);
    for (int e = 0; e < 3; e++)
        yo_freebuf(c[e]);
}

static void squares(void)
{
    for (int64_t n = 1; n <= 20; n++)
        multiply(&(struct shape){1, n, n, n, false, false}, YO_F32, YO_F32);
    multiply(&(struct shape){1, 31, 31, 31, false, false}, YO_F32, YO_F32);
    multiply(&(struct shape){1, 64, 64, 64, false, false}, YO_F32, YO_F32);
    multiply(&(struct shape){1, 100, 100, 100, false, false}, YO_F32, YO_F32);
}

static void oblong(void)
{
    static const struct shape shapes[] = {
        {1, 257, 129, 77, false, false}, {1, 1, 100, 1, false, false},
        {1, 1, 33, 65, false, false},    {1, 65, 33, 1, false, false},
        {1, 40, 1, 40, false, false},    {1, 3, 500, 7, false, false},
        {1, 6, 9, 300, false, false},    {1, 300, 9, 6, false, false}};

    for (size_t i = 0; i < COUNT(shapes); i++)
        multiply(&shapes[i], YO_F32, YO_F32);
}

/* Large enough for all levels of the cache, and for threads.  */
static void large(void)
{
    multiply(&(struct shape){1, 390, 410, 371, false, false}, YO_F32, YO_F32);
}

static void turned(void)
{
    for (int i = 1; i < 4; i++) {
        multiply(&(struct shape){1, 9, 13, 21, i & 1, i & 2}, YO_F32, YO_F32);
        multiply(&(struct shape){1, 70, 90, 50, i & 1, i & 2}, YO_F32, YO_F32);
    }
}

static void batches(void)
{
    multiply(&(struct shape){5, 7, 11, 13, false, false}, YO_F32, YO_F32);
    multiply(&(struct shape){3, 50, 60, 70, false, true}, YO_F32, YO_F32);
    multiply(&(struct shape){200, 4, 4, 4, false, false}, YO_F32, YO_F32);
}

static void types(void)
{
    static const yo_dtype pairs[][2] = {
        {YO_F64, YO_F64}, {YO_U8, YO_I32},  {YO_I8, YO_I32},
        {YO_I32, YO_I32}, {YO_F16, YO_F32}, {YO_BF16, YO_F32},
        {YO_F16, YO_F16}, {YO_I16, YO_I64}};

    for (size_t i = 0; i < COUNT(pairs); i++) {
        multiply(&(struct shape){1, 5, 6, 7, false, false}, pairs[i][0],
                 pairs[i][1]);
        multiply(&(struct shape){1, 45, 38, 51, false, false}, pairs[i][0],
                 pairs[i][1]);
    }
}

/* z = max (a b + bias, 0) + z, with a view of a larger matrix as a.  */
static void joined(void)
{
    enum { M = 37, K = 24, N = 53 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *a = yo_arg(k, YO_F32, YO_SHAPE(M + 2, K + 3));
    yo_ten *b = yo_arg(k, YO_F32, YO_SHAPE(K, N));
    yo_ten *bias = yo_arg(k, YO_F32, YO_SHAPE(N));
    yo_ten *z = yo_arg(k, YO_F32, YO_SHAPE(M, N));
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N), *l = yo_axis(k, K);
    yo_ten *part = yo_at(a, yo_add(i, yo_int(i, 2)), yo_add(l, yo_int(l, 1)));
    yo_ten *sum = yo_reduce(YO_ADD, yo_mul(part, yo_at(b, l, j)), l);
    float(*x)[K + 3] = some(YO_F32, (M + 2) * (K + 3));
    float(*y)[N] = some(YO_F32, K * N), *w = some(YO_F32, N);
    float(*c)[N] = some(YO_F32, M * N);
    yo_buf *out = mkbuf(YO_F32, YO_SHAPE(M, N), c);

    sum = yo_max(yo_add(sum, yo_at(bias, j)), yo_int(sum, 0));
    yo_store(yo_at(z, i, j), yo_add(sum, yo_at(z, i, j)));

    for (int e = 0; e < M * N; e++) {
        float s = w[e % N];

        for (int p = 0; p < K; p++)
            s += x[e / N + 2][p + 1] * y[p][e % N];
        c[e / N][e % N] += s > 0 ? s : 0;
    }

    if (RUN(k, mkbuf(YO_F32, YO_SHAPE(M + 2, K + 3), x),
            mkbuf(YO_F32, YO_SHAPE(K, N), y), mkbuf(YO_F32, YO_SHAPE(N), w),
            out))
        NEAR(out, YO_F32, M * N, c, 1e-300);
}

/* a b c, with the first product only inside of the kernel, and a square, whose
   operands are the same memory.  */
static void chain(void)
{
    enum { N = 34 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *a = yo_arg(k, YO_F64, YO_SHAPE(N, N));
    yo_ten *z = yo_arg(k, YO_F64, YO_SHAPE(N, N));
    yo_ten *i = yo_axis(k, N), *j = yo_axis(k, N), *l = yo_axis(k, N);
    yo_ten *two = yo_bind(
        yo_reduce(YO_ADD, yo_mul(yo_at(a, i, l), yo_at(a, l, j)), l), i, j);
    struct shape s = {1, N, N, N, false, false};
    void *x = some(YO_F64, N * N), *y = mem(8 * N * N), *w = mem(8 * N * N);
    yo_buf *out = mkbuf(YO_F64, YO_SHAPE(N, N), NULL);

    yo_store(yo_at(z, i, j),
             yo_reduce(YO_ADD, yo_mul(yo_at(two, i, l), yo_at(a, l, j)), l));
    reference(&s, YO_F64, YO_F64, x, x, y);
    reference(&s, YO_F64, YO_F64, y, x, w);

    if (RUN(k, mkbuf(YO_F64, YO_SHAPE(N, N), x), out))
        NEAR(out, YO_F64, N * N, w, 1e-300);
}

/* A matrix and a vector.  */
static void vector(void)
{
    enum { M = 129, N = 67 };
    yo_kern *k = yo_newkern(ctx);
    yo_ten *a = yo_arg(k, YO_F32, YO_SHAPE(M, N));
    yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(N));
    yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(M));
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N);
    float(*p)[N] = some(YO_F32, M * N), *q = some(YO_F32, N), want[M] = {0};
    yo_buf *out = mkbuf(YO_F32, YO_SHAPE(M), NULL);

    yo_store(yo_at(y, i),
             yo_reduce(YO_ADD, yo_mul(yo_at(a, i, j), yo_at(x, j)), j));
    for (int e = 0; e < M * N; e++)
        want[e / N] += p[e / N][e % N] * q[e % N];

    if (RUN(k, mkbuf(YO_F32, YO_SHAPE(M, N), p), mkbuf(YO_F32, YO_SHAPE(N), q),
            out))
        NEAR(out, YO_F32, M, want, 1e-300);
}

MAIN(TEST(squares), TEST(oblong), TEST(large), TEST(turned), TEST(batches),
     TEST(types), TEST(joined), TEST(chain), TEST(vector))
