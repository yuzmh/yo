/* build.cc - Mistakes, which the compiler has to report.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#include "test.h"

/* A kernel with the usual arguments and an axis, for mistakes.  */
static yo_kern_t *f;
static val_t a, b, c, i;

/* Begin that kernel.  */
static void
begin ()
{
    f = yo_kernel (ctx, nullptr);
    a = arg (f, yo_f32, { 8 });

    b = arg (f, yo_f32, { 4, 8 });

    c = arg (f, yo_i32, { 8 });

    i = axis (f, 8);
}

/* Check that the kernel cannot be compiled, and that the text of the error
   contains WORD.  */
#define WRONG(word) wrong (__LINE__, word)

static void
wrong (int line, const char *word)
{
    bool good = !yo_compile (f);

    if (!good && strstr (yo_lasterr (), word))
        return;

    printf ("%s:%d: %s with the text \"%s\", which should have \"%s\"\n",
            __FILE__, line, good ? "no failure" : "failure", yo_lasterr (),
            word);

    failures++;
}

/* Nothing here has effects, but nothing may crash.  */
static void
null ()
{
    val_t none;
    yo_kern_t *nokern = nullptr;

    CHECK (!arg (nokern, yo_f32, { 3 }));
    CHECK (!var (nokern, yo_f32, { 3 }));
    CHECK (!data (nokern, yo_f32, { 3 }, "abcdabcdabcd"));
    CHECK (!axis (nokern, 3));
    CHECK (!loop (nokern, 3));
    yo_endloop (nokern);
    yo_return (nokern, {});

    store (none, none);
    update (yo_op_add, none, none);
    yo_buffree (nullptr);

    CHECK (!neg (none));
    CHECK (!(none + none));
    CHECK (!select (none, none, none));
    CHECK (!cast (none, yo_f32));
    CHECK (!bitcast (none, yo_f32));
    CHECK (!none.num (1));
    CHECK (!none (none));
    CHECK (!bind (none, { none }));
    CHECK (!reduce (yo_op_add, none, { none }));

    CHECK (!none.type ());
    CHECK (none.rank () == -1);
    CHECK (none.dim (0) == -1);

    CHECK (yo_compile (nokern));
    CHECK (!launch (nokern, {}));
}

/* A mistake whose result is null has to stop the compilation.  */
static void
nullvalue ()
{
    begin ();
    store (a, a + cast (c, 0));
    WRONG ("not a type");

    begin ();
    store (a (c (i)), a.num (1));
    WRONG ("type of an index");

    begin ();
    CHECK (!(a + val_t ()));
    CHECK (!select (val_t (), a, a));
    CHECK (!a (val_t ()));
}

/* Even without an earlier error, storing null is a mistake.  */
static void
storenull ()
{
    begin ();
    store (a, val_t ());
    CHECK (yo_compile (f));
}

/* The same for an update.  */
static void
updatenull ()
{
    begin ();
    update (yo_op_add, a (i), val_t ());
    CHECK (yo_compile (f));
}

/* Operands of wrong types, and types that are none.  */
static void
types ()
{
    begin ();
    CHECK (!(a + c));
    WRONG ("different types");

    begin ();
    CHECK (!sqrt (c));
    WRONG ("");

    begin ();
    CHECK (!(a & a));
    WRONG ("");

    begin ();
    CHECK (!select (c, a, a));
    WRONG ("needs a bool");

    begin ();
    CHECK (!bitcast (a, yo_f64));
    WRONG ("same width");

    begin ();
    CHECK (!c.num (0.5));
    WRONG ("fraction");

    begin ();
    store (a, c);
    WRONG ("cast");

    begin ();
    CHECK (!reduce (yo_op_xor, a (i), { i }));
    WRONG ("type");

    begin ();
    CHECK (!reduce (yo_op_sub, a (i), { i }));
    WRONG ("");

    begin ();
    CHECK (!arg (f, 3 << 24 | 24, { 2 }));
    WRONG ("not a type");

    begin ();
    CHECK (!cast (a, yo_sint (129)));
    CHECK (!cast (a, yo_uint (0)));
    WRONG ("not a type");
}

/* Wrong shapes and numbers of positions.  */
static void
ranks ()
{
    static const dims_t nine (9, 1);

    begin ();
    CHECK (!(a + b));
    WRONG ("different shapes");

    begin ();
    CHECK (!b (i));
    WRONG ("2 positions, not 1");

    begin ();
    CHECK (!(b + a (i)));
    WRONG ("element");

    begin ();
    CHECK (!bind (a, { i }));
    WRONG ("scalar");

    begin ();
    CHECK (!reduce (yo_op_add, a, { i }));
    WRONG ("element");

    begin ();
    store (b, a);
    WRONG ("shape");

    begin ();
    store (a (i), a);
    WRONG ("one element");

    begin ();
    CHECK (!arg (f, yo_f32, nine));
    WRONG ("9 dimensions");

    begin ();
    CHECK (!arg (f, yo_f32, { 4, 0 }));
    WRONG ("positive");

    begin ();
    CHECK (!arg (f, yo_f32, { INT64_MAX, 4 }));
    WRONG ("too large");

    /* A whole tensor is not an element.  */
    begin ();
    update (yo_op_add, b, b.num (1));
    WRONG ("position");
}

/* Wrong uses of axes.  */
static void
axes ()
{
    begin ();
    CHECK (!axis (f, 0));
    WRONG ("positive length");

    begin ();
    CHECK (!bind (a (i), { axis (f, 8) }));
    WRONG ("axis that is not bound");

    begin ();
    CHECK (!bind (b (axis (f, 4), i), { i, i }));
    WRONG ("");

    begin ();
    CHECK (!reduce (yo_op_add, a (i), { i, i }));
    WRONG ("twice");

    begin ();
    CHECK (!reduce (yo_op_add, a (i), { i + i.num (1) }));
    WRONG ("axes");

    begin ();
    store (a, a (i));
    WRONG ("axis");

    begin ();
    store (a (i), b (axis (f, 4), i));
    WRONG ("reduction");
}

/* Positions with a known range are checked when the kernel is built.  */
static void
positions ()
{
    begin ();
    CHECK (!a (i.num (8)));
    WRONG ("position 8");

    begin ();
    CHECK (!a (i.num (-1)));
    WRONG ("position -1");

    begin ();
    CHECK (!a (i + i.num (1)));
    WRONG ("position 8");

    begin ();
    CHECK (!a (i - i.num (1)));
    WRONG ("position -1");

    begin ();
    CHECK (!b (i, i));
    WRONG ("position 7");

    begin ();
    CHECK (a (i.num (7) - i));
    CHECK (a (axis (f, 4) + i.num (4)));
    CHECK (!yo_compile (f));
}

/* Wrong uses of loops and variables.  */
static void
loops ()
{
    begin ();
    CHECK (loop (f, 3));
    WRONG ("no end");

    begin ();
    yo_endloop (f);
    WRONG ("no loop to end");

    begin ();
    CHECK (!loop (f, -1));
    WRONG ("-1 times");

    begin ();
    CHECK (loop (f, 3));
    CHECK (!arg (f, yo_f32, { 1 }));
    WRONG ("before loops");

    begin ();
    CHECK (loop (f, 3));
    CHECK (!var (f, yo_f32, { 1 }));
    WRONG ("variables have to come before");

    begin ();
    CHECK (loop (f, 3));

    val_t old = neg (a);

    yo_endloop (f);
    store (a, old);
    WRONG ("after its end");

    begin ();
    CHECK (var (f, yo_f32, { 1 }));
    CHECK (!arg (f, yo_f32, { 1 }));
    WRONG ("before variables");
}

/* A kernel or definition is closed after its first use.  */
static void
closed ()
{
    yo_kern_t *d = yo_func (ctx, nullptr);
    val_t x = arg (d, yo_f32);

    begin ();
    store (a, a.num (1));
    CHECK (!yo_compile (f));
    CHECK (!axis (f, 2));
    CHECK (strstr (yo_lasterr (), "first use"));
    CHECK (!neg (a));
    CHECK (strstr (yo_lasterr (), "first use"));

    /* A call closes a definition too.  */
    yo_return (d, neg (x).v);
    begin ();
    CHECK (call (d, { a (i) }));
    CHECK (!neg (x));
    CHECK (strstr (yo_lasterr (), "first use"));
}

/* Wrong uses of definitions.  */
static void
defs ()
{
    yo_kern_t *d = yo_func (ctx, nullptr), *other = yo_func (ctx, nullptr);
    val_t x = arg (d, yo_f32, { 8 });

    /* What belongs to one definition does not work in another.  */
    begin ();
    CHECK (!(a + x));
    WRONG ("another function");

    /* The end is missing.  */
    begin ();
    CHECK (!call (d, { a }));
    WRONG ("no result");

    d = yo_func (ctx, nullptr);
    x = arg (d, yo_f32, { 8 });

    axis (d, 8);
    CHECK (!loop (d, 2));
    CHECK (!var (d, yo_f32, { 2 }));
    store (x, x);
    CHECK (yo_compile (d));
    CHECK (!launch (d, { nullptr }));

    x = arg (other, yo_f32, { 8 });

    val_t y = axis (other, 8);

    yo_return (other, x (y).v);
    begin ();
    CHECK (!call (other, { a }));
    WRONG ("bind the axis first");
}

/* Wrong calls.  */
static void
calls ()
{
    yo_kern_t *d = yo_func (ctx, nullptr);
    val_t x = arg (d, yo_f32, { 8 });

    yo_return (d, neg (x).v);

    begin ();
    CHECK (!call (d, { a, a }));
    WRONG ("1 arguments, not 2");

    begin ();
    CHECK (!call (d, { b }));
    WRONG ("argument 0");

    begin ();
    CHECK (!call (d, { c }));
    WRONG ("argument 0");

    begin ();
    CHECK (!call (nullptr, { a }));
    WRONG ("needs a function");

    begin ();
    CHECK (!call (f, { a }));
    WRONG ("itself");

    begin ();
    yo_return (f, a.v);
    WRONG ("store into");
}

/* A value of a loop that has ended cannot be an argument of a call.  */
static void
callended ()
{
    yo_kern_t *d = yo_func (ctx, nullptr);
    val_t x = arg (d, yo_f32, { 8 });

    yo_return (d, neg (x).v);

    begin ();
    CHECK (loop (f, 3));

    val_t old = neg (a);

    yo_endloop (f);
    CHECK (!call (d, { old }));
    WRONG ("after its end");
}

/* Wrong launches.  */
static void
launches ()
{
    yo_ctx_t *second = yo_open (device);
    float zeros[8] = { 0 };
    yo_buf_t *x = newbuf (yo_f32, { 8 }, zeros);

    f = yo_kernel (ctx, nullptr);
    a = arg (f, yo_f32, { 8 });

    store (a, a.num (1));

    CHECK (!launch (f, { x, x }));
    CHECK (strstr (yo_lasterr (), "1 arguments"));
    CHECK (!launch (f, { nullptr }));
    CHECK (strstr (yo_lasterr (), "null"));
    CHECK (!launch (f, { newbuf (yo_i32, { 8 }) }));
    CHECK (strstr (yo_lasterr (), "type"));
    CHECK (!launch (f, { newbuf (yo_f32, { 2, 4 }) }));
    CHECK (strstr (yo_lasterr (), "shape"));

    CHECK (!launch (f, { bufnew (second, yo_f32, { 8 }) }));
    CHECK (strstr (yo_lasterr (), "context"));
    yo_close (second);

    CHECK (launch (f, { x }));
}

/* Wrong buffers, and what a right one tells.  */
static void
buffers ()
{
    yo_buf_t *x = bufnew (ctx, yo_uint (3), { 5, 3 });

    CHECK (!bufnew (ctx, 0, { 1 }));
    CHECK (!bufnew (ctx, 3 << 24 | 8, { 1 }));
    CHECK (!bufnew (ctx, yo_sint (200), { 1 }));
    CHECK (!bufnew (ctx, yo_f32, { 0 }));
    CHECK (!bufnew (ctx, yo_f32, dims_t (9, 1)));
    CHECK (!bufnew (ctx, yo_f64, { INT64_MAX, INT64_MAX }));
    CHECK (*yo_lasterr ());

    /* 15 elements of 4 bits.  */
    CHECK (x && bufsize (x) == 8);
    CHECK (!bufput (x, nullptr));
    CHECK (!bufget (nullptr, &x));

    if (isgpu ())
    {
        skip ("getData");
    }
    else
    {
        uintptr_t address = reinterpret_cast<uintptr_t> (yo_bufdata (x));

        CHECK (address % 64 == 0 && address);
    }

    x = bufnew (ctx, yo_f64, {});

    CHECK (x && bufsize (x) == 8);
}

/* Devices that do not exist.  */
static void
devices ()
{
    CHECK (!yo_open (nullptr));
    CHECK (!yo_open ("toaster"));
    CHECK (strstr (yo_lasterr (), "toaster"));
    CHECK (!yo_open ("rocm:x"));
    CHECK (!yo_open ("rocm:-1"));
}

/* Questions about values.  */
static void
queries ()
{
    begin ();
    CHECK (a.type () == yo_f32 && a.rank () == 1 && a.dim (0) == 8);
    CHECK (b.rank () == 2 && b.dim (0) == 4 && b.dim (1) == 8);
    CHECK (b.dim (2) == -1 && b.dim (-1) == -1);
    CHECK (i.type () == yo_index && i.rank () == 0);
    CHECK ((a < a).type () == yo_bool);
    CHECK (b (axis (f, 4), i).rank () == 0);
    CHECK (bind (i, { i, axis (f, 3) }).rank () == 2);
    CHECK (bind (i, { axis (f, 3), i }).dim (0) == 3);
    CHECK (!yo_compile (f));
}

/* Only errors have a text.  */
static void
noerror ()
{
    CHECK (!*yo_lasterr ());
    begin ();
    store (a, neg (a));
    CHECK (!yo_compile (f));
    CHECK (!*yo_lasterr ());
}

MAIN (TEST (null), TEST (nullvalue), TEST (storenull), TEST (updatenull),
      TEST (types), TEST (ranks), TEST (axes), TEST (positions), TEST (loops),
      TEST (closed), TEST (defs), TEST (calls), TEST (callended),
      TEST (launches), TEST (buffers), TEST (devices), TEST (queries),
      TEST (noerror))
