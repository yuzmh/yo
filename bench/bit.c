/* Bits: counts, distances, masks.
   SPDX-License-Identifier: MIT  */

#include "bench.h"

/* The number of bits in N words.  */
static void popcnt(int64_t n)
{
    struct job j;

    if (!begin(&j, "popcount", "popcnt", "%lld", (long long)n))
        return;

    yo_ten *x = IN(&j, YO_U64, n), *r = add(&j, true, YO_U64, YO_SCALAR);
    yo_ten *i = yo_axis(j.kern, n);

    yo_store(r, yo_reduce(YO_ADD, yo_popcnt(yo_at(x, i)), i));

    j.n[0] = n;
    j.bytes = 8.0 * (double)n;
    finish(&j);
}

/* The distance of a row of N words from M others.  */
static void hamming(int64_t m, int64_t n)
{
    struct job j;

    if (!begin(&j, "hamming", "hamming", "%lldx%lld", (long long)m,
               (long long)n))
        return;

    yo_ten *x = IN(&j, YO_U64, m, n), *y = IN(&j, YO_U64, n);
    yo_ten *d = OUT(&j, YO_U32, m);
    yo_ten *a = yo_axis(j.kern, m), *b = yo_axis(j.kern, n);
    yo_ten *bits = yo_popcnt(yo_xor(yo_at(x, a, b), yo_at(y, b)));

    yo_store(yo_at(d, a), yo_reduce(YO_ADD, yo_cast(bits, YO_U32), b));

    j.n[0] = m, j.n[1] = n;
    j.bytes = 8.0 * (double)(m * n);
    finish(&j);
}

/* The exclusive or of N words, as words or as single BITS.  */
static void bxor(bool bits, int64_t n)
{
    struct job j;

    if (!begin(&j, bits ? "xor-bits" : "xor", "bxor", "%lld", (long long)n))
        return;

    yo_dtype t = bits ? YO_BOOL : YO_U64;
    int64_t count = bits ? n * 64 : n;
    yo_ten *x = IN(&j, t, count), *y = IN(&j, t, count);

    yo_store(OUT(&j, t, count), yo_xor(x, y));

    j.n[0] = n;
    j.bytes = 24.0 * (double)n;
    finish(&j);
}

/* Compare floats, with one bit for each result.  */
static void mask(int64_t n)
{
    struct job j;

    if (!begin(&j, "compare", "mask", "%lld", (long long)n))
        return;

    yo_ten *x = IN(&j, YO_F32, n), *y = IN(&j, YO_F32, n);

    yo_store(OUT(&j, YO_BOOL, n), yo_lt(x, y));

    j.n[0] = n;
    j.bytes = 8.125 * (double)n;
    finish(&j);
}

/* Choose between floats by such bits.  */
static void choose(int64_t n)
{
    struct job j;

    if (!begin(&j, "select", "choose", "%lld", (long long)n))
        return;

    yo_ten *m = IN(&j, YO_BOOL, n);
    yo_ten *x = IN(&j, YO_F32, n), *y = IN(&j, YO_F32, n);

    yo_store(OUT(&j, YO_F32, n), yo_select(m, x, y));

    j.n[0] = n;
    j.bytes = 12.125 * (double)n;
    finish(&j);
}

static void all(void)
{
    popcnt(1 << 11);
    popcnt(1 << 21);
    hamming(1 << 16, 4);
    hamming(1 << 12, 64);
    bxor(false, 1 << 11);
    bxor(false, 1 << 21);
    bxor(true, 1 << 11);
    mask(1 << 12);
    mask(1 << 20);
    choose(1 << 12);
    choose(1 << 20);
}

int main(int argc, char **argv)
{
    return bench(argc, argv, all);
}
