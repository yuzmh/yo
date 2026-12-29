/* network.c - A block of a transformer.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "bench.h"

/* Normalize the rows of the T x D tensor X of F, and return the element at I
   and E.  */
static yo_val_t
norm (yo_kern_t *f, yo_val_t x, yo_val_t i, yo_val_t e)
{
    yo_val_t v = yo_load (f, x, i, e);
    yo_val_t n = yo_num (f, v, yo_dim (f, x, 1));
    yo_val_t d = yo_sub (f, v, yo_div (f, yo_sum (f, v, e), n));
    yo_val_t var = yo_div (f, yo_sum (f, yo_mul (f, d, d), e), n);
    yo_val_t least = yo_num (f, v, 1e-5);

    return yo_div (f, d, yo_sqrt (f, yo_add (f, var, least)));
}

/* Return the T x H x E tensor IN W, for a T x D and a D x H x E one.  */
static yo_val_t
heads (yo_kern_t *f, yo_val_t in, yo_val_t w)
{
    yo_val_t i = yo_axis (f, yo_dim (f, in, 0));
    yo_val_t d = yo_axis (f, yo_dim (f, in, 1));
    yo_val_t h = yo_axis (f, yo_dim (f, w, 1));
    yo_val_t e = yo_axis (f, yo_dim (f, w, 2));
    yo_val_t p = yo_mul (f, yo_load (f, in, i, d), yo_load (f, w, d, h, e));

    return yo_bind (f, yo_sum (f, p, d), i, h, e);
}

/* Return the T x H x E results of the attention with the queries Q, the keys
   KEY and the values V.  */
static yo_val_t
attend (yo_kern_t *f, yo_val_t q, yo_val_t key, yo_val_t v)
{
    int64_t t = yo_dim (f, q, 0), width = yo_dim (f, q, 2);
    yo_val_t i = yo_axis (f, t), j = yo_axis (f, t);
    yo_val_t h = yo_axis (f, yo_dim (f, q, 1)), e = yo_axis (f, width);
    yo_val_t p = yo_mul (f, yo_load (f, q, i, h, e), yo_load (f, key, j, h, e));

    yo_val_t s = yo_sum (f, p, e);

    s = yo_div (f, s, yo_num (f, s, sqrt (width)));

    yo_val_t x = yo_exp (f, yo_sub (f, s, yo_maxof (f, s, j)));
    yo_val_t share = yo_div (f, x, yo_sum (f, x, j));
    yo_val_t w = yo_load (f, yo_bind (f, share, h, i, j), h, i, j);

    p = yo_mul (f, w, yo_load (f, v, j, h, e));

    return yo_bind (f, yo_sum (f, p, j), i, h, e);
}

/* A block for T tokens of D numbers, with H heads.  */
static void
block (int64_t t, int64_t d, int64_t h)
{
    bench_t c;

    if (!begin (&c, "transformer", "net", t, d, h))
        return;

    yo_kern_t *f = c.f;
    yo_val_t x = in (&c, yo_f32, t, d), wq = in (&c, yo_f32, d, h, d / h);
    yo_val_t wk = in (&c, yo_f32, d, h, d / h);
    yo_val_t wv = in (&c, yo_f32, d, h, d / h);
    yo_val_t wo = in (&c, yo_f32, h, d / h, d);
    yo_val_t up = in (&c, yo_f32, d, 4 * d);
    yo_val_t down = in (&c, yo_f32, 4 * d, d), y = out (&c, yo_f32, t, d);
    yo_val_t i = yo_axis (f, t), a = yo_axis (f, d), b = yo_axis (f, d);
    yo_val_t m = yo_axis (f, 4 * d), g = yo_axis (f, h);
    yo_val_t e = yo_axis (f, d / h);
    yo_val_t first = yo_bind (f, norm (f, x, i, a), i, a);
    yo_val_t z = attend (f, heads (f, first, wq), heads (f, first, wk),
                         heads (f, first, wv));

    yo_val_t p = yo_mul (f, yo_load (f, z, i, g, e), yo_load (f, wo, g, e, a));

    yo_val_t mid = yo_add (f, yo_sum (f, p, g, e), yo_load (f, x, i, a));

    mid = yo_bind (f, mid, i, a);

    yo_val_t second = yo_bind (f, norm (f, mid, i, a), i, a);

    p = yo_mul (f, yo_load (f, second, i, a), yo_load (f, up, a, m));
    p = yo_sum (f, p, a);
    p = yo_bind (f, yo_max (f, p, yo_num (f, p, 0)), i, m);
    p = yo_mul (f, yo_load (f, p, i, m), yo_load (f, down, m, b));
    p = yo_add (f, yo_sum (f, p, m), yo_load (f, mid, i, b));
    yo_store (f, y, p, i, b);

    c.tol = 1e-3;
    c.ops = 2.0 * (12 * t * d * d + 2 * t * t * d);
    finish (&c);
}

/* All cases of this program.  */
static void
all (void)
{
    block (16, 64, 4);
    block (128, 256, 4);
    block (256, 768, 12);
}

/* Run the cases as the arguments say.  */
int
main (int argc, char **argv)
{
    return runbench (argc, argv, all);
}
