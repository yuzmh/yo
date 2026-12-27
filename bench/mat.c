/* Matrix products, and products of a matrix and a vector.
   SPDX-License-Identifier: MIT  */

#include "bench.h"

/* The product of an M x K and a K x N matrix of type T, with the sum in TO.  */
static void product(const char *name, const char *ref, yo_dtype t, yo_dtype to,
                    int64_t m, int64_t k, int64_t n)
{
    struct job j;

    if (!begin(&j, name, ref, "%lldx%lldx%lld", (long long)m, (long long)k,
               (long long)n))
        return;

    yo_ten *a = IN(&j, t, m, k), *b = IN(&j, t, k, n), *c = OUT(&j, to, m, n);
    yo_ten *x = yo_axis(j.kern, m), *y = yo_axis(j.kern, n);
    yo_ten *z = yo_axis(j.kern, k);
    yo_ten *p = yo_cast(yo_at(a, x, z), to), *q = yo_cast(yo_at(b, z, y), to);

    yo_store(yo_at(c, x, y), yo_reduce(YO_ADD, yo_mul(p, q), z));

    j.n[0] = m, j.n[1] = k, j.n[2] = n;
    j.ops = 2.0 * (double)(m * k * n);
    j.bytes = (double)(m * k + k * n + m * n) * 4;
    j.noloops = YO_KINDOF(t) == YO_KIND_FLOAT && m * k * n > 1 << 28;
    finish(&j);
}

/* The same with rows in both matrices.  */
static void turned(int64_t n)
{
    struct job j;

    if (!begin(&j, "mat-turned", "matturn", "%lld", (long long)n))
        return;

    yo_ten *a = IN(&j, YO_F32, n, n), *b = IN(&j, YO_F32, n, n);
    yo_ten *c = OUT(&j, YO_F32, n, n);
    yo_ten *x = yo_axis(j.kern, n), *y = yo_axis(j.kern, n);
    yo_ten *z = yo_axis(j.kern, n);
    yo_ten *p = yo_mul(yo_at(a, x, z), yo_at(b, y, z));

    yo_store(yo_at(c, x, y), yo_reduce(YO_ADD, p, z));

    j.n[0] = j.n[1] = j.n[2] = n;
    j.ops = 2.0 * (double)(n * n * n);
    finish(&j);
}

/* max (a b + bias, 0)  */
static void relu(int64_t n)
{
    struct job j;

    if (!begin(&j, "mat-relu", "matrelu", "%lld", (long long)n))
        return;

    yo_ten *a = IN(&j, YO_F32, n, n), *b = IN(&j, YO_F32, n, n);
    yo_ten *bias = IN(&j, YO_F32, n), *c = OUT(&j, YO_F32, n, n);
    yo_ten *x = yo_axis(j.kern, n), *y = yo_axis(j.kern, n);
    yo_ten *z = yo_axis(j.kern, n);
    yo_ten *p = yo_mul(yo_at(a, x, z), yo_at(b, z, y));
    yo_ten *s = yo_add(yo_reduce(YO_ADD, p, z), yo_at(bias, y));

    yo_store(yo_at(c, x, y), yo_max(s, yo_float(s, 0)));

    j.n[0] = j.n[1] = j.n[2] = n;
    j.ops = 2.0 * (double)(n * n * n);
    finish(&j);
}

/* COUNT products of N x N matrices.  */
static void many(int64_t count, int64_t n)
{
    struct job j;

    if (!begin(&j, "mat-many", "matmany", "%lldx%lld", (long long)count,
               (long long)n))
        return;

    yo_ten *a = IN(&j, YO_F32, count, n, n), *b = IN(&j, YO_F32, count, n, n);
    yo_ten *c = OUT(&j, YO_F32, count, n, n), *t = yo_axis(j.kern, count);
    yo_ten *x = yo_axis(j.kern, n), *y = yo_axis(j.kern, n);
    yo_ten *z = yo_axis(j.kern, n);
    yo_ten *p = yo_mul(yo_at(a, t, x, z), yo_at(b, t, z, y));

    yo_store(yo_at(c, t, x, y), yo_reduce(YO_ADD, p, z));

    j.n[0] = count, j.n[1] = j.n[2] = j.n[3] = n;
    j.ops = 2.0 * (double)(count * n * n * n);
    j.bytes = 12.0 * (double)(count * n * n);
    finish(&j);
}

/* Products of N x N matrices with bits for 1 and -1: the number of equal bits
   in rows of words.  An operation is one bit.  */
static void words(int64_t n)
{
    struct job j;

    if (!begin(&j, "mat-words", "matbit", "%lld", (long long)n))
        return;

    int64_t w = n / 64;
    yo_ten *a = IN(&j, YO_U64, n, w), *b = IN(&j, YO_U64, n, w);
    yo_ten *c = OUT(&j, YO_U32, n, n);
    yo_ten *x = yo_axis(j.kern, n), *y = yo_axis(j.kern, n);
    yo_ten *z = yo_axis(j.kern, w);
    yo_ten *same = yo_not(yo_xor(yo_at(a, x, z), yo_at(b, y, z)));
    yo_ten *bits = yo_cast(yo_popcnt(same), YO_U32);

    yo_store(yo_at(c, x, y), yo_reduce(YO_ADD, bits, z));

    j.n[0] = n, j.n[1] = w, j.n[2] = n;
    j.ops = (double)(n * n * n);
    finish(&j);
}

/* y = A x, or A^T x with TURN, for an M x N matrix.  */
static void vector(bool turn, int64_t m, int64_t n)
{
    struct job j;

    if (!begin(&j, turn ? "matvec-turned" : "matvec", turn ? "gemvt" : "gemv",
               "%lldx%lld", (long long)m, (long long)n))
        return;

    yo_ten *a = IN(&j, YO_F32, m, n), *v = IN(&j, YO_F32, turn ? m : n);
    yo_ten *r = OUT(&j, YO_F32, turn ? n : m);
    yo_ten *x = yo_axis(j.kern, m), *y = yo_axis(j.kern, n);
    yo_ten *p = yo_mul(yo_at(a, x, y), yo_at(v, turn ? x : y));

    yo_store(yo_at(r, turn ? y : x), yo_reduce(YO_ADD, p, turn ? x : y));

    j.n[0] = m, j.n[1] = n;
    j.ops = 2.0 * (double)(m * n);
    j.bytes = 4.0 * (double)(m * n);
    finish(&j);
}

static void all(void)
{
    for (int64_t n = 16; n <= 2048; n *= 2)
        product("mat-f32", "mat32", YO_F32, YO_F32, n, n, n);
    for (int64_t n = 16; n <= 1024; n *= 4)
        product("mat-f64", "mat64", YO_F64, YO_F64, n, n, n);
    for (int64_t n = 64; n <= 1024; n *= 4)
        product("mat-i8", "mat8", YO_I8, YO_I32, n, n, n);
    for (int64_t n = 64; n <= 256; n *= 4)
        product("mat-u4", "mat4", YO_U(4), YO_I32, n, n, n);
    product("mat-u1", "mat1", YO_BOOL, YO_U32, 256, 256, 256);
    words(256);
    words(2048);

    product("mat-f32", "mat32", YO_F32, YO_F32, 64, 2048, 64);
    product("mat-f32", "mat32", YO_F32, YO_F32, 1024, 32, 1024);
    product("mat-f32", "mat32", YO_F32, YO_F32, 333, 77, 501);
    product("mat-f32", "mat32", YO_F32, YO_F32, 1, 768, 3072);
    many(4096, 4);
    turned(512);
    relu(64);
    relu(512);

    vector(false, 256, 256);
    vector(false, 4096, 4096);
    vector(true, 256, 256);
    vector(true, 4096, 4096);
}

int main(int argc, char **argv)
{
    return bench(argc, argv, all);
}
