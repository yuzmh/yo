/* matrix.c - Matrix products.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "bench.h"

/* The product of an M x K and a K x N matrix of type T, with the sum in the
   type TO.  */
static void
product (const char *name, const char *loop, yo_type_t t, yo_type_t to,
         int64_t m, int64_t k, int64_t n)
{
    bench_t c;

    if (!begin (&c, name, loop, m, k, n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t a = in (&c, t, m, k), b = in (&c, t, k, n);
    yo_val_t r = out (&c, to, m, n);
    yo_val_t x = yo_axis (f, m), y = yo_axis (f, n);
    yo_val_t z = yo_axis (f, k);
    yo_val_t p = yo_cast (f, yo_load (f, a, x, z), to);
    yo_val_t q = yo_cast (f, yo_load (f, b, z, y), to);
    bool isfloat = t == yo_f32 || t == yo_f64;

    yo_store (f, r, yo_sum (f, yo_mul (f, p, q), z), x, y);
    c.ops = 2.0 * m * k * n;
    c.bytes = 4.0 * (m * k + k * n + m * n);
    c.onlyblas = isfloat && m * k * n > 1 << 28;
    finish (&c);
}

/* The same with rows in both matrices.  */
static void
turned (int64_t n)
{
    bench_t c;

    if (!begin (&c, "mat-turned", "matturned", n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t a = in (&c, yo_f32, n, n), b = in (&c, yo_f32, n, n);
    yo_val_t r = out (&c, yo_f32, n, n);
    yo_val_t x = yo_axis (f, n), y = yo_axis (f, n);
    yo_val_t z = yo_axis (f, n);
    yo_val_t p = yo_mul (f, yo_load (f, a, x, z), yo_load (f, b, y, z));

    yo_store (f, r, yo_sum (f, p, z), x, y);
    c.n[1] = c.n[2] = n;
    c.ops = 2.0 * n * n * n;
    finish (&c);
}

/* max (a b + bias, 0).  */
static void
relu (int64_t n)
{
    bench_t c;

    if (!begin (&c, "mat-relu", "matrelu", n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t a = in (&c, yo_f32, n, n), b = in (&c, yo_f32, n, n);
    yo_val_t bias = in (&c, yo_f32, n), r = out (&c, yo_f32, n, n);
    yo_val_t x = yo_axis (f, n), y = yo_axis (f, n);
    yo_val_t z = yo_axis (f, n);
    yo_val_t p = yo_mul (f, yo_load (f, a, x, z), yo_load (f, b, z, y));
    yo_val_t s = yo_add (f, yo_sum (f, p, z), yo_load (f, bias, y));

    yo_store (f, r, yo_max (f, s, yo_num (f, s, 0)), x, y);
    c.n[1] = c.n[2] = n;
    c.ops = 2.0 * n * n * n;
    finish (&c);
}

/* COUNT products of N x N matrices.  */
static void
many (int64_t count, int64_t n)
{
    bench_t c;

    if (!begin (&c, "mat-many", "matmany", count, n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t a = in (&c, yo_f32, count, n, n);
    yo_val_t b = in (&c, yo_f32, count, n, n);
    yo_val_t r = out (&c, yo_f32, count, n, n);
    yo_val_t t = yo_axis (f, count);
    yo_val_t x = yo_axis (f, n), y = yo_axis (f, n);
    yo_val_t z = yo_axis (f, n);
    yo_val_t p = yo_mul (f, yo_load (f, a, t, x, z), yo_load (f, b, t, z, y));

    yo_store (f, r, yo_sum (f, p, z), t, x, y);
    c.n[2] = c.n[3] = n;
    c.ops = 2.0 * count * n * n * n;
    c.bytes = 12.0 * count * n * n;
    finish (&c);
}

/* Products of N x N matrices with bits for 1 and -1: the number of equal
   bits in rows of words.  An operation is one bit.  */
static void
words (int64_t n)
{
    bench_t c;

    if (!begin (&c, "mat-words", "matbits", n))
        return;

    yo_kern_t *f = c.f;
    int64_t w = n / 64;
    yo_val_t a = in (&c, yo_u64, n, w), b = in (&c, yo_u64, n, w);
    yo_val_t r = out (&c, yo_u32, n, n);
    yo_val_t x = yo_axis (f, n), y = yo_axis (f, n);
    yo_val_t z = yo_axis (f, w);
    yo_val_t differ = yo_xor (f, yo_load (f, a, x, z), yo_load (f, b, y, z));
    yo_val_t same = yo_popcount (f, yo_not (f, differ));

    yo_store (f, r, yo_sum (f, yo_cast (f, same, yo_u32), z), x, y);
    c.n[1] = w;
    c.n[2] = n;
    c.ops = 1.0 * n * n * n;
    finish (&c);
}

/* y = A x, or A^T x with TURN, for an M x N matrix.  */
static void
matvec (bool turn, int64_t m, int64_t n)
{
    bench_t c;

    if (!begin (&c, turn ? "matvec-turned" : "matvec",
                turn ? "gemvturned" : "gemv", m, n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t a = in (&c, yo_f32, m, n), v = in (&c, yo_f32, turn ? m : n);
    yo_val_t r = out (&c, yo_f32, turn ? n : m);
    yo_val_t x = yo_axis (f, m), y = yo_axis (f, n);
    yo_val_t p = yo_mul (f, yo_load (f, a, x, y), yo_load (f, v, turn ? x : y));

    yo_store (f, r, yo_sum (f, p, turn ? x : y), turn ? y : x);
    c.ops = 2.0 * m * n;
    c.bytes = 4.0 * m * n;
    finish (&c);
}

/* All cases of this program.  */
static void
all (void)
{
    for (int64_t n = 16; n <= 2048; n *= 2)
        product ("mat-f32", "mat32", yo_f32, yo_f32, n, n, n);

    for (int64_t n = 16; n <= 1024; n *= 4)
        product ("mat-f64", "mat64", yo_f64, yo_f64, n, n, n);

    for (int64_t n = 64; n <= 1024; n *= 4)
        product ("mat-i8", "mat8", yo_i8, yo_i32, n, n, n);

    for (int64_t n = 64; n <= 256; n *= 4)
        product ("mat-u4", "mat4", yo_uint (4), yo_i32, n, n, n);

    product ("mat-u1", "mat1", yo_bool, yo_u32, 256, 256, 256);
    words (256);
    words (2048);

    product ("mat-f32", "mat32", yo_f32, yo_f32, 64, 2048, 64);
    product ("mat-f32", "mat32", yo_f32, yo_f32, 1024, 32, 1024);
    product ("mat-f32", "mat32", yo_f32, yo_f32, 333, 77, 501);
    product ("mat-f32", "mat32", yo_f32, yo_f32, 1, 768, 3072);
    many (4096, 4);
    turned (512);
    relu (64);
    relu (512);

    matvec (false, 256, 256);
    matvec (false, 4096, 4096);
    matvec (true, 256, 256);
    matvec (true, 4096, 4096);
}

/* Run the cases as the arguments say.  */
int
main (int argc, char **argv)
{
    return runbench (argc, argv, all);
}
