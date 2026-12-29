/* bits.c - Counts, distances and masks of bits.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "bench.h"

/* The number of bits in N words.  */
static void
popcount (int64_t n)
{
    bench_t c;

    if (!begin (&c, "popcount", "popcnt", n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_u64, n), r = out (&c, yo_u64);
    yo_val_t i = yo_axis (f, n);

    yo_store (f, r, yo_sum (f, yo_popcount (f, yo_load (f, x, i)), i));
    c.bytes = 8.0 * n;
    finish (&c);
}

/* The distance of a row of N words from M others.  */
static void
hamming (int64_t m, int64_t n)
{
    bench_t c;

    if (!begin (&c, "hamming", "hamming", m, n))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_u64, m, n), y = in (&c, yo_u64, n);
    yo_val_t d = out (&c, yo_u32, m);
    yo_val_t a = yo_axis (f, m), b = yo_axis (f, n);
    yo_val_t differ = yo_xor (f, yo_load (f, x, a, b), yo_load (f, y, b));
    yo_val_t count = yo_cast (f, yo_popcount (f, differ), yo_u32);

    yo_store (f, d, yo_sum (f, count, b), a);
    c.bytes = 8.0 * m * n;
    finish (&c);
}

/* The exclusive or of N words, as words or as single BITS.  */
static void
exclusive (bool bits, int64_t n)
{
    bench_t c;

    if (!begin (&c, bits ? "xor-bits" : "xor", "bitxor", n))
        return;

    yo_type_t t = bits ? yo_bool : yo_u64;
    int64_t count = bits ? n * 64 : n;
    yo_val_t x = in (&c, t, count), y = in (&c, t, count);
    yo_val_t z = out (&c, t, count);

    yo_store (c.f, z, yo_xor (c.f, x, y));
    c.bytes = 24.0 * n;
    finish (&c);
}

/* Compare floats, with one bit for each result.  */
static void
compare (int64_t n)
{
    bench_t c;

    if (!begin (&c, "compare", "mask", n))
        return;

    yo_val_t x = in (&c, yo_f32, n), y = in (&c, yo_f32, n);
    yo_val_t z = out (&c, yo_bool, n);

    yo_store (c.f, z, yo_lt (c.f, x, y));
    c.bytes = 8.125 * n;
    finish (&c);
}

/* Choose between floats by such bits.  */
static void
choose (int64_t n)
{
    bench_t c;

    if (!begin (&c, "select", "choose", n))
        return;

    yo_val_t m = in (&c, yo_bool, n);
    yo_val_t x = in (&c, yo_f32, n), y = in (&c, yo_f32, n);
    yo_val_t z = out (&c, yo_f32, n);

    yo_store (c.f, z, yo_select (c.f, m, x, y));
    c.bytes = 12.125 * n;
    finish (&c);
}

/* All cases of this program.  */
static void
all (void)
{
    popcount (1 << 11);
    popcount (1 << 21);
    hamming (1 << 16, 4);
    hamming (1 << 12, 64);
    exclusive (false, 1 << 11);
    exclusive (false, 1 << 21);
    exclusive (true, 1 << 11);
    compare (1 << 12);
    compare (1 << 20);
    choose (1 << 12);
    choose (1 << 20);
}

/* Run the cases as the arguments say.  */
int
main (int argc, char **argv)
{
    return runbench (argc, argv, all);
}
