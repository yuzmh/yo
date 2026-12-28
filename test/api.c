/* api.c - The interface as a program in C uses it.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   The other tests are in C++, where the macros with lists do not exist.  So
   this one calls each of them.  */

#include "yo.h"
#include <stdio.h>
#include <string.h>

static int failures;

#define check(x)                                                               \
    do                                                                         \
    {                                                                          \
        if (!(x))                                                              \
        {                                                                      \
            printf ("%s:%d: failed: %s (%s)\n", __FILE__, __LINE__, #x,        \
                    yo_error ());                                              \
            failures++;                                                        \
        }                                                                      \
    } while (0)

/* y[i] = the sum over j of 4 * a[i][j] * x[j] + 1, by a function, a loop and a
   variable.  */
static void
product (yo_ctx_t *c)
{
    enum
    {
        m = 5,
        n = 7
    };

    const float ones[n] = { 1, 1, 1, 1, 1, 1, 1 };
    float adata[m * n], xdata[n], out[m];

    yo_fn_t *twice = yo_func (c, "twice");
    yo_val_t arg = yo_arg (twice, yo_f32);

    yo_return (twice, yo_mul (twice, arg, yo_num (twice, arg, 2)));

    yo_fn_t *f = yo_kernel (c, "product");
    yo_val_t a = yo_arg (f, yo_f32, m, n), x = yo_arg (f, yo_f32, n);
    yo_val_t y = yo_arg (f, yo_f32, m), v = yo_var (f, yo_f32, m);
    yo_val_t one = yo_data (f, ones, yo_f32, n);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n);
    yo_val_t ax = yo_mul (f, yo_load (f, a, i, j), yo_load (f, x, j));

    ax = yo_call (f, twice, ax);
    ax = yo_fma (f, ax, yo_load (f, one, j), yo_num (f, ax, 0));

    /* The kernel already has its copy.  */
    yo_fnfree (twice);

    yo_store (f, v, yo_num (f, v, 1));
    yo_loop (f, 2);
    yo_update (f, yo_op_add, v, yo_sum (f, ax, j), i);
    yo_endloop (f);
    yo_store (f, y, yo_load (f, v));

    check (yo_typeof (f, a) == yo_f32 && yo_rank (f, a) == 2);
    check (yo_dim (f, a, 1) == n && yo_dim (f, a, 2) == -1);

    for (int e = 0; e < m * n; e++)
        adata[e] = (float)(e % 5 - 2);

    for (int e = 0; e < n; e++)
        xdata[e] = (float)(e - 3);

    yo_buf_t *ab = yo_bufnew (c, yo_f32, m, n), *xb = yo_bufnew (c, yo_f32, n);
    yo_buf_t *yb = yo_bufnew (c, yo_f32, m);

    check (!yo_bufwrite (ab, 0, adata, sizeof adata));
    check (!yo_bufwrite (xb, 0, xdata, sizeof xdata));
    check (!yo_launch (f, ab, xb, yb));
    check (!yo_bufread (yb, 0, out, sizeof out));

    for (int p = 0; p < m; p++)
    {
        float want = 1;

        for (int q = 0; q < n; q++)
            want += 4 * adata[p * n + q] * xdata[q];

        check (out[p] == want);
    }

    if (yo_bufdata (yb))
        check (!memcmp (yo_bufdata (yb), out, sizeof out));

    yo_buffree (ab);
    yo_buffree (xb);
    yo_buffree (yb);
    yo_fnfree (f);
}

/* All reductions, the bounds of a value, and stores with a condition.  */
static void
reductions (yo_ctx_t *c)
{
    enum
    {
        n = 9
    };

    int32_t data[n], out[8], zero = 0;
    yo_fn_t *f = yo_kernel (c, NULL);
    yo_val_t x = yo_arg (f, yo_i32, n), y = yo_arg (f, yo_i32, 8);
    yo_val_t i = yo_axis (f, n), v = yo_load (f, x, i);

    yo_val_t even
        = yo_eq (f, yo_and (f, v, yo_num (f, v, 1)), yo_num (f, v, 0));

    yo_val_t low = yo_num (f, v, -2), high = yo_num (f, v, 2);
    yo_val_t inside = yo_clamp (f, v, low, high);
    yo_val_t list[] = { yo_sum (f, v, i),
                        yo_prod (f, v, i),
                        yo_minof (f, v, i),
                        yo_maxof (f, v, i),
                        yo_cast (f, yo_allof (f, even, i), yo_i32),
                        yo_cast (f, yo_anyof (f, even, i), yo_i32),
                        yo_reduce (f, yo_op_xor, inside, i) };

    for (int e = 0; e < 7; e++)
        yo_store (f, y, list[e], yo_int (f, yo_index, e));

    yo_updateif (f, yo_op_add, even, y, yo_num (f, v, 1),
                 yo_int (f, yo_index, 7));

    yo_storeif (f, yo_gt (f, v, high), x, high, i);

    int32_t want[8] = { 0, 1, INT32_MAX, INT32_MIN, 1, 0, 0, 0 };

    for (int e = 0; e < n; e++)
    {
        int32_t d = data[e] = e * 3 - 11, near = d < -2 ? -2 : d > 2 ? 2 : d;

        want[0] += d;
        want[1] = (int32_t)((uint32_t)want[1] * (uint32_t)d);
        want[2] = d < want[2] ? d : want[2];
        want[3] = d > want[3] ? d : want[3];
        want[4] &= !(d & 1);
        want[5] |= !(d & 1);
        want[6] ^= near;
        want[7] += !(d & 1);
    }

    yo_buf_t *xb = yo_bufnew (c, yo_i32, n), *yb = yo_bufnew (c, yo_i32, 8);

    check (!yo_buffill (yb, 0) && !yo_bufwrite (xb, 0, data, sizeof data));
    check (!yo_launch (f, xb, yb));
    check (!yo_bufread (yb, 0, out, sizeof out));
    check (!yo_bufread (xb, 0, data, sizeof data));

    for (int e = 0; e < 8; e++)
        check (out[e] == want[e]);

    for (int e = 0; e < n; e++)
        check (data[e] == (e * 3 - 11 > 2 ? 2 : e * 3 - 11));

    yo_buf_t *all = yo_bufnew (c, yo_i32);

    check (yo_bufrank (all) == 0 && yo_bufcount (all) == 1);
    check (!yo_bufwrite (all, 0, &zero, sizeof zero) && yo_bufctx (all) == c);
}

/* One kernel for any length: it doubles small numbers until the first is at
   least 100, and then counts the small ones.  */
static void
dynamic (yo_ctx_t *c)
{
    yo_fn_t *f = yo_kernel (c, "dynamic");
    int64_t n = yo_dyn (f);

    check (yo_isdyn (n) && yo_isdyn (n - 2) && !yo_isdyn (7));

    yo_val_t x = yo_arg (f, yo_i32, n), count = yo_arg (f, yo_i32);
    yo_val_t i = yo_axis (f, n), first = yo_int (f, yo_index, 0);
    yo_val_t v = yo_load (f, x, i), most = yo_num (f, v, 100);

    yo_while (f, yo_lt (f, yo_load (f, x, first), most), 1000);
    v = yo_load (f, x, i);
    yo_storeif (f, yo_lt (f, v, most), x, yo_add (f, v, v), i);
    yo_endloop (f);

    yo_if (f, yo_ge (f, yo_load (f, x, first), most));
    yo_store (f, count, yo_cast (f, yo_len (f, n), yo_i32));
    yo_updateif (f, yo_op_add, yo_ge (f, yo_load (f, x, i), most), count,
                 yo_num (f, most, -1));

    yo_else (f);
    yo_store (f, count, yo_num (f, most, -1));
    yo_endif (f);

    yo_buf_t *out = yo_bufnew (c, yo_i32);

    for (int size = 1; size < 3000; size = size * 3 + 1)
    {
        int32_t data[3000], have = 0, want = 0;

        for (int e = 0; e < size; e++)
            data[e] = e % 7 == 3 ? -1 : e % 7 + 3;

        yo_buf_t *b = yo_bufnew (c, yo_i32, size);

        check (!yo_bufwrite (b, 0, data, yo_bufsize (b)));
        check (!yo_launch (f, b, out));
        check (!yo_bufread (b, 0, data, yo_bufsize (b)));
        check (!yo_bufread (out, 0, &have, sizeof have));

        for (int e = 0; e < size; e++)
            want += data[e] < 100;

        check (data[0] == 192 && have == want && (size < 4 || data[3] < 0));
        yo_buffree (b);
    }
}

int
main (int argc, char **argv)
{
    yo_ctx_t *c = yo_open (argc > 1 ? argv[1] : "cpu");

    check (c);

    if (c)
    {
        product (c);
        reductions (c);
        dynamic (c);
        check (yo_memused (c) > 0 && yo_version () >= 300);
        yo_close (c);
    }

    check (!yo_open ("toaster"));

    return failures != 0;
}
