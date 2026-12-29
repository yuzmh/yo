/* check.c - The device "cuda" with the driver of cuda.c.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Its GPU computes nothing, so this only tests that memory is copied, that LLVM
   has code for all operations, and that Yo uses the driver as it has to.  */

#include "yo.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define check(x)                                                               \
    do                                                                         \
    {                                                                          \
        if (!(x))                                                              \
        {                                                                      \
            printf ("%s:%d: failed: %s (%s)\n", __FILE__, __LINE__, #x,        \
                    yo_lasterr ());                                            \
            failures++;                                                        \
        }                                                                      \
    } while (0)

enum
{
    n = 5000,
    large = 3 << 20
};

static int failures;

/* Launch F with one buffer for each argument, and free it.  */
static void
launch (yo_ctx_t *c, yo_kern_t *f, int count, yo_type_t t)
{
    yo_buf_t *bufs[3] = { NULL };

    for (int i = 0; i < count; i++)
        check ((bufs[i] = yo_bufnew (c, t, n)));

    check (!yo_compile (f));
    check (!yo_launchv (f, count, bufs));
    check (!yo_sync (c));

    for (int i = 0; i < count; i++)
        yo_buffree (bufs[i]);

    yo_kfree (f);
}

/* Copies of all sizes, also of more than all pieces of the ring.  */
static void
copies (yo_ctx_t *c)
{
    size_t sizes[] = { 1, 63, large, 5 * large };

    for (int i = 0; i < 4; i++)
    {
        size_t size = sizes[i];
        unsigned char *from = malloc (size), *to = calloc (1, size);
        yo_buf_t *a = yo_bufnew (c, yo_u8, (long long)size);
        yo_buf_t *b = yo_bufnew (c, yo_u8, (long long)size);

        for (size_t k = 0; k < size; k++)
            from[k] = (unsigned char)(k * 7 + k / 251);

        check (a && b && !yo_bufwrite (a, 0, from, size));
        check (!yo_bufcopy (b, 0, a, 0, size) && !yo_bufread (b, 0, to, size));
        check (!memcmp (from, to, size));
        check (!yo_buffill (b, 3) && !yo_bufread (b, 0, to, size));
        check (to[0] == 3 && to[size - 1] == 3);

        yo_buffree (a);
        yo_buffree (b);
        free (from);
        free (to);
    }
}

/* All operations on the type T.  An error may only say that there are none for
   it.  */
static void
operations (yo_ctx_t *c, yo_type_t t)
{
    for (int op = 0; op <= yo_op_isfinite + yo_op_le + 1; op++)
    {
        yo_kern_t *f = yo_kernel (c, "operation");
        yo_val_t x = yo_arg (f, t, n), y = yo_arg (f, t, n);
        yo_val_t i = yo_axis (f, n), a = yo_load (f, x, i);
        yo_val_t b = yo_load (f, y, i);

        a = op <= yo_op_isfinite
                ? yo_unary (f, (yo_unop_t)op, a)
                : yo_binary (f, (yo_binop_t)(op - yo_op_isfinite - 1), a, b);

        yo_store (f, y, yo_cast (f, a, t), i);

        if (yo_compile (f))
        {
            check (strstr (yo_lasterr (), "integer")
                   || strstr (yo_lasterr (), "float")
                   || strstr (yo_lasterr (), "F64"));

            yo_kfree (f);
        }
        else
        {
            launch (c, f, 2, t);
        }
    }
}

/* Reductions, products and updates with each operation.  The updates of a few
   elements use memory that a group shares.  */
static void
reductions (yo_ctx_t *c, yo_type_t t, yo_binop_t op)
{
    yo_kern_t *f = yo_kernel (c, "reduction");
    yo_val_t x = yo_arg (f, t, n), y = yo_arg (f, t, n);
    yo_val_t i = yo_axis (f, n);

    yo_store (f, y, yo_reduce (f, op, yo_load (f, x, i), i),
              yo_int (f, yo_index, 0));

    launch (c, f, 2, t);

    for (int few = 0; few < 2; few++)
    {
        f = yo_kernel (c, "update");
        x = yo_arg (f, t, n);
        y = yo_arg (f, t, n);

        yo_val_t k = yo_axis (f, 1000), j = yo_axis (f, n);
        yo_val_t to
            = yo_rem (f, yo_mul (f, k, j), yo_int (f, yo_index, few ? 16 : n));

        yo_update (f, op, y, yo_load (f, x, j), to);
        launch (c, f, 2, t);
    }
}

/* A product of matrices, saved and loaded again.  */
static void
product (yo_ctx_t *c)
{
    enum
    {
        m = 64
    };

    yo_kern_t *f = yo_kernel (c, "product");
    yo_val_t a = yo_arg (f, yo_f32, m, m), b = yo_arg (f, yo_f32, m, m);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, m), k = yo_axis (f, m);
    yo_val_t all = yo_mul (f, yo_load (f, a, i, k), yo_load (f, a, k, j));
    yo_buf_t *x = yo_bufnew (c, yo_f32, m, m), *y = yo_bufnew (c, yo_f32, m, m);

    yo_store (f, b, yo_reduce (f, yo_op_add, all, k), i, j);
    check (!yo_launch (f, x, y));

    for (int again = 0; again < 100 && !yo_idle (c); again++)
        ;

    check (!yo_sync (c));
    yo_kfree (f);
    yo_buffree (x);
    yo_buffree (y);
}

int
main (void)
{
    static const yo_type_t floats[] = { yo_f16, yo_bf16, yo_f32, yo_f64 };
    static const yo_type_t ints[] = { yo_u8, yo_i16, yo_i32, yo_u64 };
    const char *chip = getenv ("FAKE_CHIP");

    check (yo_count ("cuda") == 1);

    yo_ctx_t *c = yo_openx ("cuda:0", 0, yo_nocache);

    /* These are too old.  */
    if (chip && atoi (chip) < 60)
    {
        check (!c && strstr (yo_lasterr (), "sm_60"));

        return failures > 0;
    }

    check (c);

    if (!c)
        return 1;

    check (yo_device (c)->isgpu && yo_device (c)->cores == 40);
    check (!yo_open ("cuda:1") && strstr (yo_lasterr (), "GPU number 1"));

    copies (c);
    product (c);

    for (int i = 0; i < 4; i++)
    {
        operations (c, floats[i]);
        operations (c, ints[i]);
    }

    for (int op = yo_op_add; op <= yo_op_max; op++)
    {
        reductions (c, yo_f32, (yo_binop_t)op);
        reductions (c, yo_f16, (yo_binop_t)op);
        reductions (c, yo_f64, (yo_binop_t)op);
    }

    for (int op = yo_op_add; op <= yo_op_xor; op++)
    {
        reductions (c, yo_i32, (yo_binop_t)op);
        reductions (c, yo_u8, (yo_binop_t)op);
    }

    yo_close (c);

    return failures > 0;
}
