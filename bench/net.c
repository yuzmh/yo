/* A block of a transformer: attention with several heads and two layers.
   SPDX-License-Identifier: MIT  */

#include "bench.h"

static yo_kern *k;

/* Normalize the rows of the T x D tensor X, and return the element at I and
   E.  */
static yo_ten *norm(yo_ten *x, yo_ten *i, yo_ten *e)
{
    yo_ten *v = yo_at(x, i, e), *n = yo_float(v, (double)yo_dim(x, 1));
    yo_ten *d = yo_sub(v, yo_div(yo_reduce(YO_ADD, v, e), n));
    yo_ten *var = yo_div(yo_reduce(YO_ADD, yo_mul(d, d), e), n);

    return yo_div(d, yo_sqrt(yo_add(var, yo_float(v, 1e-5))));
}

/* Return the T x H x E tensor IN W, for a T x D and a D x H x E one.  */
static yo_ten *heads(yo_ten *in, yo_ten *w)
{
    yo_ten *i = yo_axis(k, yo_dim(in, 0)), *d = yo_axis(k, yo_dim(in, 1));
    yo_ten *h = yo_axis(k, yo_dim(w, 1)), *e = yo_axis(k, yo_dim(w, 2));
    yo_ten *p = yo_mul(yo_at(in, i, d), yo_at(w, d, h, e));

    return yo_bind(yo_reduce(YO_ADD, p, d), i, h, e);
}

/* Return the T x H x E results of the attention.  */
static yo_ten *attend(yo_ten *q, yo_ten *key, yo_ten *v)
{
    int64_t t = yo_dim(q, 0), width = yo_dim(q, 2);
    yo_ten *i = yo_axis(k, t), *j = yo_axis(k, t);
    yo_ten *h = yo_axis(k, yo_dim(q, 1)), *e = yo_axis(k, width);
    yo_ten *p = yo_mul(yo_at(q, i, h, e), yo_at(key, j, h, e));
    yo_ten *s = yo_reduce(YO_ADD, p, e);

    s = yo_div(s, yo_float(s, sqrt((double)width)));

    yo_ten *x = yo_exp(yo_sub(s, yo_reduce(YO_MAX, s, j)));
    yo_ten *w = yo_at(yo_bind(yo_div(x, yo_reduce(YO_ADD, x, j)), h, i, j), h, i,
                      j);

    p = yo_mul(w, yo_at(v, j, h, e));

    return yo_bind(yo_reduce(YO_ADD, p, j), i, h, e);
}

/* A block for T tokens of D numbers, with H heads.  */
static void block(int64_t t, int64_t d, int64_t h)
{
    struct job j;

    if (!begin(&j, "transformer", "net", "%lldx%lldx%lld", (long long)t,
               (long long)d, (long long)h))
        return;
    k = j.kern;

    yo_ten *x = IN(&j, YO_F32, t, d), *wq = IN(&j, YO_F32, d, h, d / h);
    yo_ten *wk = IN(&j, YO_F32, d, h, d / h), *wv = IN(&j, YO_F32, d, h, d / h);
    yo_ten *wo = IN(&j, YO_F32, h, d / h, d), *up = IN(&j, YO_F32, d, 4 * d);
    yo_ten *down = IN(&j, YO_F32, 4 * d, d), *out = OUT(&j, YO_F32, t, d);
    yo_ten *i = yo_axis(k, t), *a = yo_axis(k, d), *b = yo_axis(k, d);
    yo_ten *m = yo_axis(k, 4 * d), *g = yo_axis(k, h), *e = yo_axis(k, d / h);

    yo_ten *in = yo_bind(norm(x, i, a), i, a);
    yo_ten *z = attend(heads(in, wq), heads(in, wk), heads(in, wv));
    yo_ten *p = yo_mul(yo_at(z, i, g, e), yo_at(wo, g, e, a));
    yo_ten *mid = yo_add(yo_reduce(YO_ADD, p, g, e), yo_at(x, i, a));

    mid = yo_bind(mid, i, a);
    in = yo_bind(norm(mid, i, a), i, a);
    p = yo_reduce(YO_ADD, yo_mul(yo_at(in, i, a), yo_at(up, a, m)), a);
    p = yo_bind(yo_max(p, yo_float(p, 0)), i, m);
    p = yo_mul(yo_at(p, i, m), yo_at(down, m, b));
    yo_store(yo_at(out, i, b),
             yo_add(yo_reduce(YO_ADD, p, m), yo_at(mid, i, b)));

    j.n[0] = t, j.n[1] = d, j.n[2] = h;
    j.tol = 1e-3;
    j.ops = 2.0 * (double)(12 * t * d * d + 2 * t * t * d);
    finish(&j);
}

static void all(void)
{
    block(16, 64, 4);
    block(128, 256, 4);
    block(256, 768, 12);
}

int main(int argc, char **argv)
{
    return bench(argc, argv, all);
}
