/* condition.cc - Conditions and loops with an unknown end.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

/* Double all numbers while their sum is below a limit.  */
static void
whiles ()
{
    constexpr int n = 1000;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n }), limit = arg (f, yo_i32);
    val_t count = arg (f, yo_i32), i = axis (f, n);

    store (count, count.num (0));

    val_t step = whilst (sum (x (i), { i }) < limit);

    store (x, x + x);
    store (count, cast (step + step.num (1), yo_i32));
    yo_endloop (f);

    for (int32_t top : { 0, 1000, 1001, 5000, 1 << 20 })
    {
        int32_t a[n], runs = 0, factor = 1;

        for (int32_t &v : a)
            v = 1;

        for (; factor * n < top; factor *= 2)
            runs++;

        yo_buf_t *b = newbuf (yo_i32, { n }, a), *c = newbuf (yo_i32, {});

        for (int32_t &v : a)
            v = factor;

        if (!RUN (f, b, newbuf (yo_i32, {}, &top), c)
            || !EXPECT (b, yo_i32, n, a) || !EXPECT (c, yo_i32, 1, &runs))
            printf ("  up to %d\n", top);
    }
}

/* The root of numbers by the method of Newton, until it stands still.  The
   loop tests after each iteration, and exchanges its variables.  */
static void
converges ()
{
    constexpr int n = 300;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t a = arg (f, yo_f64, { n }), out = arg (f, yo_f64, { n });

    val_t runs = arg (f, yo_i32), i = axis (f, n);
    val_t now = var (f, yo_f64, { n });

    store (now, a);

    val_t step = loop (f, 100);
    val_t next = (now + a / now) * a.num (0.5);
    val_t change = reduce (yo_op_max, abs (next - now) (i), { i });

    store (now, next);
    store (runs, cast (step, yo_i32));
    yo_endwhile (f, (change > change.num (1e-12)).v);
    store (out, now);

    double in[n], want[n];

    for (int p = 0; p < n; p++)
    {
        in[p] = 1 + p;
        want[p] = std::sqrt (in[p]);
    }

    yo_buf_t *b = newbuf (yo_f64, { n }), *c = newbuf (yo_i32, {});

    int32_t number = 0;

    RUN (f, newbuf (yo_f64, { n }, in), b, c);
    NEAR (b, yo_f64, n, want, 1e-10);
    CHECK (bufget (c, &number) && number > 5 && number < 20);
}

/* Check blocks that change memory in one case, in both, or exchange it, for
   the conditions FIRST and SECOND.  */
static void
cases (int32_t first, int32_t second)
{
    constexpr int n = 77;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n }), y = arg (f, yo_i32, { n });

    val_t p = arg (f, yo_i32), q = arg (f, yo_i32);
    val_t i = axis (f, n), zero = p.num (0);
    val_t last = i.num (n - 1);

    yo_if (f, (p > zero).v);

    val_t old = x + zero;

    store (x, y);
    store (y, old);
    yo_if (f, (q > zero).v);
    store (x (i), y (last - i) + x (i));
    yo_else (f);
    store (y, x * y);
    yo_endif (f);
    yo_endif (f);

    yo_if (f, eq (p, q).v);
    yo_else (f);
    store (y (i), y (last - i) - q);
    yo_endif (f);
    store (x (i), x (i) + y (last - i));

    int32_t a[n], b[n], c[n];

    for (int j = 0; j < n; j++)
    {
        a[j] = 3 * j + 1;
        b[j] = 100 - j * j;
    }

    yo_buf_t *in = newbuf (yo_i32, { n }, a), *out = newbuf (yo_i32, { n }, b);

    if (first > 0)
    {
        std::swap (a, b);

        for (int j = 0; j < n; j++)
        {
            if (second > 0)
                a[j] += b[n - 1 - j];
            else
                b[j] *= a[j];
        }
    }

    if (first != second)
    {
        memcpy (c, b, sizeof c);

        for (int j = 0; j < n; j++)
            b[j] = c[n - 1 - j] - second;
    }

    for (int j = 0; j < n; j++)
        a[j] += b[n - 1 - j];

    /* Twice, as a launch must leave the memory in its places.  */
    if (!RUN (f, in, out, newbuf (yo_i32, {}, &first),
              newbuf (yo_i32, {}, &second))
        || !EXPECT (in, yo_i32, n, a) || !EXPECT (out, yo_i32, n, b))
        printf ("  with %d and %d\n", first, second);
}

/* Check the blocks with each kind of condition.  */
static void
branches ()
{
    for (int32_t first : { 0, 1, 5 })
    {
        for (int32_t second : { 0, 1 })
            cases (first, second);
    }
}

/* Conditions in loops, loops in conditions, and loops in loops.  The
   numbers of Collatz need as many iterations as the data says.  */
static void
nested ()
{
    constexpr int n = 40;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i64, { n }), out = arg (f, yo_i64, { n });

    val_t v = var (f, yo_i64), count = var (f, yo_i64);
    val_t one = v.num (1), two = v.num (2);
    val_t j = loop (f, n);

    store (v, x (j));
    store (count, v.num (0));
    whilst (ne (v, one));
    yo_if (f, eq (v % two, one).v);
    store (v, v * v.num (3) + one);
    yo_else (f);
    store (v, v / two);
    yo_endif (f);
    store (count, count + one);
    yo_endloop (f);

    yo_if (f, (count > v.num (10)).v);
    loop (f, 3);
    store (count, count + count);
    yo_endloop (f);
    yo_endif (f);

    store (out (j), count);
    yo_endloop (f);

    int64_t a[n], want[n];

    for (int64_t k = 0; k < n; k++)
    {
        a[k] = k + 1;
        want[k] = 0;

        for (int64_t m = a[k]; m != 1; want[k]++)
            m = m % 2 ? 3 * m + 1 : m / 2;

        if (want[k] > 10)
            want[k] *= 8;
    }

    yo_buf_t *b = newbuf (yo_i64, { n });

    RUN (f, newbuf (yo_i64, { n }, a), b);
    EXPECT (b, yo_i64, n, want);

    /* A saved kernel has its conditions too.  */
    std::string all = tobytes (f);
    yo_kern_t *again = yo_kload (ctx, all.data (), all.size ());

    yo_buffill (b, 0);
    RUN (again, newbuf (yo_i64, { n }, a), b);
    EXPECT (b, yo_i64, n, want);
}

/* Stores and updates for some indices only.  */
static void
masks ()
{
    constexpr int n = 5000, bins = 16;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { n }), y = arg (f, yo_i32, { n });

    val_t sums = arg (f, yo_i32, { bins }), last = arg (f, yo_i32, { bins });

    val_t top = arg (f, yo_i32), i = axis (f, n);
    val_t v = x (i), zero = v.num (0), at = cast (v, yo_index);
    val_t inside = (v >= zero) & (v < v.num (bins));

    storeif (x > zero, y, x + y);
    storeif (v < zero, y (i), y (i) - v.num (7));
    updateif (yo_op_add, inside, sums (at), y (i));
    storeif (inside, last (at), v);
    updateif (yo_op_max, v < zero, top, v);
    updateif (yo_op_add, inside, y (i), v.num (100));

    int32_t a[n], b[n], wantsums[bins], wantlast[bins], most = -1000;

    for (int j = 0; j < bins; j++)
        wantsums[j] = wantlast[j] = -j;

    for (int j = 0; j < n; j++)
    {
        /* Far outside of the bins, too.  */
        a[j] = between (0, 3) ? between (-20, 30)
                              : between (-1000000000, 1000000000);

        b[j] = j;
    }

    yo_buf_t *ys = newbuf (yo_i32, { n }, b);
    yo_buf_t *sumbuf = newbuf (yo_i32, { bins }, wantsums);
    yo_buf_t *lastbuf = newbuf (yo_i32, { bins }, wantlast);
    yo_buf_t *topbuf = newbuf (yo_i32, {}, &most);

    for (int j = 0; j < n; j++)
    {
        int32_t m = a[j];

        b[j] += m > 0 ? m : m < 0 ? -7 : 0;

        if (m < 0)
            most = m > most ? m : most;

        if (m < 0 || m >= bins)
            continue;

        wantsums[m] += b[j];
        wantlast[m] = m;
        b[j] += 100;
    }

    RUN (f, newbuf (yo_i32, { n }, a), ys, sumbuf, lastbuf, topbuf);
    EXPECT (ys, yo_i32, n, b);
    EXPECT (sumbuf, yo_i32, bins, wantsums);
    EXPECT (lastbuf, yo_i32, bins, wantlast);
    EXPECT (topbuf, yo_i32, 1, &most);
}

/* A wrong use of blocks in F, with an argument X and an axis I.  */
typedef void mistake_t (yo_kern_t *f, val_t x, val_t i);

/* Check that BUILD is refused with an error that has TEXT in it.  */
static void
refused (const char *text, mistake_t *build)
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { 8 });

    build (f, x, axis (f, 8));

    if (!CHECK (yo_compile (f)) || !CHECK (strstr (yo_lasterr (), text)))
        printf ("  %s\n", yo_lasterr ());
}

/* A condition with a bool for each index.  */
static void
manybools (yo_kern_t *f, val_t x, val_t i)
{
    yo_if (f, eq (x (i), x (i)).v);
}

/* A condition that is a number.  */
static void
nobool (yo_kern_t *f, val_t x, val_t)
{
    yo_if (f, x.num (1).v);
}

/* A loop whose condition is a constant.  */
static void
endless (yo_kern_t *, val_t x, val_t)
{
    whilst (x.num (0) < x.num (1));
}

/* A loop whose condition is from before it.  */
static void
stale (yo_kern_t *, val_t x, val_t i)
{
    val_t old = sum (x (i), { i });

    store (x, x.num (0));
    whilst (old < x.num (1));
}

/* The end of a condition that is none.  */
static void
noif (yo_kern_t *f, val_t, val_t)
{
    loop (f, 2);
    yo_endif (f);
}

/* The end of a loop that is none.  */
static void
noloop (yo_kern_t *f, val_t x, val_t i)
{
    yo_if (f, (sum (x (i), { i }) > x.num (1)).v);
    yo_endloop (f);
}

/* A condition without an end.  */
static void
noend (yo_kern_t *f, val_t x, val_t i)
{
    yo_if (f, (sum (x (i), { i }) > x.num (1)).v);
}

/* A value of a block that has ended.  */
static void
ended (yo_kern_t *f, val_t x, val_t i)
{
    yo_if (f, (sum (x (i), { i }) > x.num (1)).v);

    val_t v = x + x;

    yo_else (f);
    store (x, v);
    yo_endif (f);
}

/* A condition without a value.  */
static void
missing (yo_kern_t *f, val_t, val_t)
{
    yo_if (f, {});
}

/* Check that wrong blocks are refused.  */
static void
mistakes ()
{
    refused ("single bool", manybools);
    refused ("single bool", nobool);
    refused ("does not depend", endless);
    refused ("does not depend", stale);
    refused ("no condition", noif);
    refused ("no loop", noloop);
    refused ("no end", noend);
    refused ("after its end", ended);
    refused ("missing", missing);
}

MAIN (TEST (whiles), TEST (converges), TEST (branches), TEST (nested),
      TEST (masks), TEST (mistakes))
