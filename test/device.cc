/* device.cc - Contexts, buffers and saved kernels.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

/* Return a kernel of C that computes x[i] = x[i] * 3 + 1 for N numbers.  */
static yo_kern_t *
scale (yo_ctx_t *c, int64_t n)
{
    yo_kern_t *f = yo_kernel (c, nullptr);
    val_t x = arg (f, yo_i32, { n }), i = axis (f, n);

    store (x (i), x (i) * 3 + 1);

    return f;
}

/* What a device tells about itself.  */
static void
info ()
{
    const yo_info_t *d = yo_device (ctx);

    CHECK (*d->name && *d->chip);
    CHECK (d->isgpu == isgpu () && d->cores > 0 && d->vector > 0);
    CHECK (d->memory > size_t (64) << 20);
    CHECK (isgpu () == (yo_queue (ctx) != nullptr));

    CHECK (yo_count ("cpu") == 1 && !yo_count ("toaster"));
    CHECK (yo_count (std::string (device, strcspn (device, ":")).c_str ()) > 0);

    CHECK (yo_supports (ctx, yo_f32) && yo_supports (ctx, yo_i64)
           && yo_supports (ctx, yo_bool));

    CHECK (!yo_supports (ctx, yo_f128) && !yo_supports (ctx, 0));
}

/* Any number of threads computes the same.  */
static void
threads ()
{
    constexpr int n = 300'000;

    std::vector<int32_t> want (n), got (n);

    for (int i = 0; i < n; i++)
        want[i] = 3 * i + 1;

    for (unsigned count : { 1u, 2u, 3u, 1000u })
    {
        yo_ctx_t *c = yo_openx (device, count, yo_nocache);

        if (!CHECK (c))
            return;

        if (!isgpu ())
            CHECK (yo_device (c)->cores <= count);

        yo_kern_t *f = scale (c, n);
        yo_buf_t *b = bufnew (c, yo_i32, { n });

        for (int time = 0; time < 20; time++)
        {
            for (int i = 0; i < n; i++)
                got[i] = i;

            CHECK (bufput (b, got.data ()) && launch (f, { b })
                   && bufget (b, got.data ()));

            CHECK (got == want);
        }

        CHECK (!yo_sync (c) && yo_idle (c));
        yo_close (c);
    }
}

/* Writes, reads and copies of parts of buffers.  */
static void
parts ()
{
    int32_t data[6][16], out[6][16];

    for (int i = 0; i < 96; i++)
        data[i / 16][i % 16] = i;

    yo_buf_t *a = newbuf (yo_i32, { 6, 16 }, data);
    yo_buf_t *b = newbuf (yo_i32, { 6, 16 });

    CHECK (yo_buftype (a) == yo_i32 && yo_bufrank (a) == 2
           && yo_bufdim (a, 1) == 16);

    CHECK (yo_bufdim (a, 2) == -1 && yo_bufdim (a, -1) == -1);
    CHECK (yo_bufptr (a) && (isgpu () || yo_bufdata (a) == yo_bufptr (a)));

    CHECK (!yo_buffill (b, 0xff) && bufget (b, out));
    CHECK (out[0][0] == -1 && out[5][15] == -1);
    CHECK (!yo_bufcopy (b, 0, a, 0, bufsize (b)) && bufget (b, out)
           && !memcmp (data, out, sizeof data));

    /* Rows 1 and 2 of A become rows 3 and 4 of B.  */
    CHECK (!yo_bufcopy (b, 3 * 64, a, 64, 2 * 64));

    int32_t few[2] = { 70, 80 };

    CHECK (!yo_bufwrite (b, 5 * 64 + 8, few, sizeof few));
    CHECK (!yo_bufread (b, 3 * 64, out, 3 * 64));
    CHECK (out[0][0] == 16 && out[1][15] == 47);
    CHECK (out[2][1] == 81 && out[2][2] == 70 && out[2][3] == 80);

    /* Mistakes.  */
    CHECK (yo_bufwrite (b, sizeof data - 4, few, sizeof few));
    CHECK (yo_bufread (b, sizeof data + 1, out, 0));
    CHECK (yo_bufread (b, 8, out, SIZE_MAX));
    CHECK (!bufput (b, nullptr) && yo_buffill (nullptr, 0)
           && yo_bufcopy (b, 0, nullptr, 0, bufsize (b)));

    CHECK (yo_bufcopy (a, 32, a, 0, 64));
    CHECK (!yo_bufcopy (a, 64, a, 0, 64) && bufget (a, out) && out[1][3] == 3);
    yo_buffree (a);
    yo_buffree (b);
}

/* Parts of buffers that share their memory.  */
static void
slices ()
{
    constexpr int n = 64;
    int32_t data[4 * n];

    for (int i = 0; i < 4 * n; i++)
        data[i] = i;

    yo_buf_t *all = newbuf (yo_i32, { 4, n }, data);
    yo_buf_t *part = yo_bufsub (all, 1, 2);

    if (!CHECK (part))
        return;

    CHECK (yo_bufdim (part, 0) == 2 && yo_bufdim (part, 1) == n
           && bufsize (part) == 8 * n);

    /* A kernel changes only the part.  */
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i32, { 2, n });

    store (x, -x);
    RUN (f, part);

    for (int i = n; i < 3 * n; i++)
        data[i] = -i;

    EXPECT (all, yo_i32, 4 * n, data);

    /* Two parts may be arguments of one launch, unless they overlap.  */
    yo_kern_t *copy = yo_kernel (ctx, nullptr);
    val_t from = arg (copy, yo_i32, { 2, n }),
          to = arg (copy, yo_i32, { 2, n });

    store (to, from);

    yo_buf_t *last = yo_bufsub (all, 2, 2), *first = yo_bufsub (all, 0, 2);

    RUN (copy, first, last);
    CHECK (!launch (copy, { part, last }));

    for (int i = 0; i < 2 * n; i++)
        data[i + 2 * n] = data[i];

    EXPECT (all, yo_i32, 4 * n, data);

    CHECK (!yo_bufsub (all, 3, 2) && !yo_bufsub (all, -1, 1)
           && !yo_bufsub (all, 0, 0));

    CHECK (!yo_bufsub (all, 1, INT64_MAX));

    yo_buf_t *small = newbuf (yo_u8, { 100 });

    CHECK (!yo_bufsub (small, 1, 5) && yo_bufsub (small, 64, 36));

    yo_buf_t *bits = newbuf (yo_bool, { 1024 });

    CHECK (!yo_bufsub (bits, 8, 8) && bufsize (yo_bufsub (bits, 512, 8)) == 1);
    yo_buffree (part);
    EXPECT (all, yo_i32, 4 * n, data);
}

/* Return a buffer of N numbers at PTR, or nullptr.  */
static yo_buf_t *
bufwrap (void *ptr, int64_t n)
{
    return yo_bufwrapv (ctx, ptr, yo_i32, 1, &n);
}

/* Buffers in memory of the caller.  */
static void
wrapped ()
{
    constexpr int n = 1000;

    /* The memory of another buffer stands for that of the caller.  */
    yo_buf_t *owner = newbuf (yo_i32, { n });

    yo_buf_t *b = bufwrap (yo_bufptr (owner), n);

    std::vector<int32_t> data (n, 5), want (n, 16);

    CHECK (b && bufput (owner, data.data ()));
    RUN (scale (ctx, n), b);
    yo_buffree (b);
    EXPECT (owner, yo_i32, n, want.data ());

    char *odd = static_cast<char *> (yo_bufptr (owner)) + 4;

    CHECK (!bufwrap (odd, n) && !bufwrap (nullptr, n));
}

/* A kernel as bytes, and what damage does to them.  */
static void
saved ()
{
    /* This one has a constant, temporary memory, a loop and several steps.  */
    constexpr int n = 500;
    float weights[n], in[n], have[n], loaded[n];

    for (int i = 0; i < n; i++)
    {
        weights[i] = i % 5;
        in[i] = i;
    }

    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_f32, { n }), y = arg (f, yo_f32, { n });

    val_t w = data (f, yo_f32, { n }, weights);
    val_t v = var (f, yo_f32, { n });

    store (v, x * w);
    loop (f, 3);

    val_t i = axis (f, n);

    store (v (i), v (i) + v (num (f, yo_index, n - 1) - i));
    yo_endloop (f);
    store (y, v + num (f, yo_f32, 0.5));

    std::string text;

    CHECK (!yo_ktext (f, append, &text));
    CHECK (!yo_ksteps (f) && text.find ("yo.") != std::string::npos);

    CHECK (yo_kasm (f, append, &text));

    std::string all = tobytes (f);

    text.clear ();
    CHECK (!yo_kasm (f, append, &text));
    CHECK (text.find ("step0") != std::string::npos);

    if (!CHECK (!all.empty ()))
        return;

    CHECK (yo_ksteps (f) > 1 && yo_ktmp (f) >= sizeof weights);

    yo_buf_t *a = newbuf (yo_f32, { n }, in), *b = newbuf (yo_f32, { n });

    RUN (f, a, b);
    CHECK (bufget (b, have));

    yo_ctx_t *other = yo_open (device);
    yo_kern_t *again = yo_kload (other, all.data (), all.size ());

    if (!CHECK (again))
    {
        printf ("%s\n", yo_lasterr ());

        return;
    }

    CHECK (yo_ksteps (again) == yo_ksteps (f) && tobytes (again) == all);

    a = bufnew (other, yo_f32, { n });

    b = bufnew (other, yo_f32, { n });

    CHECK (bufput (a, in) && launch (again, { a, b }) && bufget (b, loaded));
    CHECK (!memcmp (loaded, have, sizeof have));
    CHECK (!launch (again, { a }) && !launch (again, { b, b }));
    CHECK (!axis (again, 3));

    /* Any damage is found.  */
    for (size_t at = 0; at < all.size (); at += all.size () / 97 + 1)
    {
        std::string bad = all;

        bad[at] ^= 4;
        CHECK (!yo_kload (other, bad.data (), bad.size ()));
        bad.resize (at);
        CHECK (!yo_kload (other, bad.data (), bad.size ()));
    }

    yo_close (other);
}

/* Check the name of the type T.  */
static void
named (yo_type_t t, const char *want)
{
    char text[16];

    CHECK (!strcmp (yo_typename (t, text), want));
    CHECK (yo_typeby (text) == t);
}

/* What objects tell about themselves.  */
static void
queries ()
{
    yo_kern_t *f = yo_kernel (ctx, nullptr);

    CHECK (!*yo_kname (f) && !yo_kargs (f) && !yo_argtype (f, 0));

    val_t a = arg (f, yo_i32, { 3, 5 }), b = arg (f, yo_f32);

    CHECK (yo_kargs (f) == 2 && yo_argtype (f, 1) == yo_f32);
    CHECK (yo_argrank (f, 0) == 2 && yo_argdim (f, 0, 1) == 5);
    CHECK (yo_argrank (f, 2) == -1 && yo_argdim (f, 0, 2) == -1);
    CHECK (a.count () == 15 && b.count () == 1);
    CHECK (!val_t ().count ());

    yo_buf_t *bits = newbuf (yo_bool, { 4, 9 });

    CHECK (yo_bufcount (bits) == 36 && yo_bufdim (bits, 0) == 4);

    store (a, num (f, yo_i32, 7));
    CHECK (yo_argisout (f, 0) && !yo_argisout (f, 1));

    std::vector<int32_t> want (15, 7);
    yo_buf_t *out = newbuf (yo_i32, { 3, 5 });

    RUN (f, out, newbuf (yo_f32, {}, want.data ()));
    EXPECT (out, yo_i32, 15, want.data ());

    yo_kern_t *bad = yo_kernel (ctx, "scale");

    store (arg (bad, yo_f32, { 2 }), num (bad, yo_i32, 1));
    CHECK (yo_compile (bad) && !strcmp (yo_kname (bad), "scale"));
    CHECK (!strncmp (yo_lasterr (), "scale: a value has", 18));

    named (yo_i32, "i32");
    named (yo_bool, "bool");
    named (yo_bf16, "bf16");
    named (yo_index, "index");
    named (0, "invalid");
    named (yo_uint (7), "u7");
    named (yo_f8e4m3fn, "f8e4m3fn");
    CHECK (!yo_typeby ("u007") && !yo_typeby ("i") && !yo_typeby (nullptr));
}

/* Memory that was given back is not used again.  */
static void
trimmed ()
{
    constexpr int n = 700'000;
    yo_kern_t *f = yo_kernel (ctx, nullptr);
    val_t x = arg (f, yo_i64, { n }), i = axis (f, n), j = axis (f, n);
    val_t v = bind (x (i) * 3, { i });

    store (x (j), v (j) + v (num (f, yo_index, n - 1) - j));

    std::vector<int64_t> data (n, 1), want (n, 6);

    for (int time = 0; time < 3; time++)
    {
        yo_buf_t *b = newbuf (yo_i64, { n }, data.data ());

        RUN (f, b);
        yo_trim (ctx);
        EXPECT (b, yo_i64, n, want.data ());
        CHECK (bufput (b, data.data ()));
        RUN (f, b);
        EXPECT (b, yo_i64, n, want.data ());
        yo_buffree (b);
        yo_trim (ctx);
    }
}

MAIN (TEST (info), TEST (threads), TEST (parts), TEST (slices), TEST (wrapped),
      TEST (saved), TEST (queries), TEST (trimmed))
