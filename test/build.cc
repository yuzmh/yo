/* build.cc - Mistakes, which the compiler has to report.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* A kernel with the usual arguments, for mistakes.  */
static fn K;
static val A, B, C, N;

static void
begin ()
{
    K = Ctx->kernel ();
    A = K.arg (yo_f32, { 8 });

    B = K.arg (yo_f32, { 4, 8 });

    C = K.arg (yo_i32, { 8 });

    N = K.axis (8);
}

/* Check that K cannot be compiled, and that the text of the error contains
   WORD.  */
#define WRONG(word) wrong (__LINE__, word)

static void
wrong (int Line, const char *Word)
{
    bool Good = K.compile ();

    if (!Good && strstr (yo_error (), Word))
        return;

    printf ("%s:%d: %s with the text \"%s\", which should have \"%s\"\n",
            __FILE__, Line, Good ? "no failure" : "failure", yo_error (), Word);

    Failures++;
}

/* Nothing here has effects, but nothing may crash.  */
static void
null ()
{
    val None;
    fn F;
    fn G;
    buf D;

    CHECK (!F.arg (yo_f32, { 3 }));
    CHECK (!G.var (yo_f32, { 3 }));
    CHECK (!F.data (yo_f32, { 3 }, "abcdabcdabcd"));
    CHECK (!F.axis (3));
    CHECK (!G.loop (3));
    G.endloop ();
    F.ret (None);
    store (None, None);
    update (yo_op_add, None, None);
    D.free ();

    CHECK (!neg (None));
    CHECK (!add (None, None));
    CHECK (!select (None, None, None));
    CHECK (!cast (None, yo_f32));
    CHECK (!bitcast (None, yo_f32));
    CHECK (!None.num (1));
    CHECK (!None.num (1));
    CHECK (!None (None));
    CHECK (!bind (None, { None }));
    CHECK (!reduce (yo_op_add, None, { None }));

    CHECK (None.type () == yo_type_t (0));
    CHECK (None.rank () == -1);
    CHECK (None.dim (0) == -1);

    CHECK (!G.compile ());
    CHECK (!G.launch ({}));
}

/* A mistake whose result is nullptr has to stop the compilation.  */
static void
nullValue ()
{
    begin ();
    store (A, add (A, cast (C, yo_type_t (0))));
    WRONG ("not a type");

    begin ();
    store (A (C (N)), A.num (1));
    WRONG ("type of an index");

    begin ();
    CHECK (!add (A, val ()));
    CHECK (!select (val (), A, A));
    CHECK (!A (val ()));
}

/* Even without an earlier error, storing nullptr is a mistake.  */
static void
storeNull ()
{
    begin ();
    store (A, val ());
    CHECK (!K.compile ());
}

static void
updateNull ()
{
    begin ();
    update (yo_op_add, A (N), val ());
    CHECK (!K.compile ());
}

static void
types ()
{
    begin ();
    CHECK (!add (A, C));
    WRONG ("different types");

    begin ();
    CHECK (!sqrt (C));
    WRONG ("");

    begin ();
    CHECK (!band (A, A));
    WRONG ("");

    begin ();
    CHECK (!select (C, A, A));
    WRONG ("needs a bool");

    begin ();
    CHECK (!bitcast (A, yo_f64));
    WRONG ("same width");

    begin ();
    CHECK (!C.num (0.5));
    WRONG ("fraction");

    begin ();
    store (A, C);
    WRONG ("cast");

    begin ();
    CHECK (!reduce (yo_op_xor, A (N), { N }));
    WRONG ("type");

    begin ();
    CHECK (!reduce (yo_op_sub, A (N), { N }));
    WRONG ("");

    begin ();
    CHECK (!K.arg (yo_type_t (3 << 24 | 24), { 2 }));
    WRONG ("not a type");

    begin ();
    CHECK (!cast (A, yo_sint (129)));
    CHECK (!cast (A, yo_uint (0)));
    WRONG ("not a type");
}

static void
ranks ()
{
    static const int64_t Shape[9] = { 1, 1, 1, 1, 1, 1, 1, 1, 1 };

    begin ();
    CHECK (!add (A, B));
    WRONG ("different shapes");

    begin ();
    CHECK (!B (N));
    WRONG ("2 positions, not 1");

    begin ();
    CHECK (!add (B, A (N)));
    WRONG ("element");

    begin ();
    CHECK (!bind (A, { N }));
    WRONG ("scalar");

    begin ();
    CHECK (!reduce (yo_op_add, A, { N }));
    WRONG ("element");

    begin ();
    store (B, A);
    WRONG ("shape");

    begin ();
    store (A (N), A);
    WRONG ("one element");

    begin ();
    CHECK (!K.arg (yo_f32, Shape));
    WRONG ("9 dimensions");

    begin ();
    CHECK (!K.arg (yo_f32, { 4, 0 }));
    WRONG ("positive");

    begin ();
    CHECK (!K.arg (yo_f32, { INT64_MAX, 4 }));
    WRONG ("too large");

    /* A whole tensor is not an element.  */
    begin ();
    update (yo_op_add, B, B.num (1));
    WRONG ("position");
}

static void
axes ()
{
    begin ();
    CHECK (!K.axis (0));
    WRONG ("positive length");

    begin ();
    CHECK (!bind (A (N), { K.axis (8) }));
    WRONG ("axis that is not bound");

    begin ();
    CHECK (!bind (B (K.axis (4), N), { N, N }));
    WRONG ("");

    begin ();
    CHECK (!reduce (yo_op_add, A (N), { N, N }));
    WRONG ("twice");

    begin ();
    CHECK (!reduce (yo_op_add, A (N), { add (N, N.num (1)) }));
    WRONG ("axes");

    begin ();
    store (A, A (N));
    WRONG ("axis");

    begin ();
    store (A (N), B (K.axis (4), N));
    WRONG ("reduction");
}

/* Positions with a known range are checked when the kernel is built.  */
static void
positions ()
{
    begin ();
    CHECK (!A (N.num (8)));
    WRONG ("position 8");

    begin ();
    CHECK (!A (N.num (-1)));
    WRONG ("position -1");

    begin ();
    CHECK (!A (add (N, N.num (1))));
    WRONG ("position 8");

    begin ();
    CHECK (!A (sub (N, N.num (1))));
    WRONG ("position -1");

    begin ();
    CHECK (!B (N, N));
    WRONG ("position 7");

    begin ();
    CHECK (A (sub (N.num (7), N)));
    CHECK (A (add (K.axis (4), N.num (4))));
    CHECK (K.compile ());
}

static void
loops ()
{
    val Old;

    begin ();
    CHECK (K.loop (3));
    WRONG ("no end");

    begin ();
    K.endloop ();
    WRONG ("no loop to end");

    begin ();
    CHECK (!K.loop (-1));
    WRONG ("-1 times");

    begin ();
    CHECK (K.loop (3));
    CHECK (!K.arg (yo_f32, { 1 }));
    WRONG ("before loops");

    begin ();
    CHECK (K.loop (3));
    CHECK (!K.var (yo_f32, { 1 }));
    WRONG ("variables have to come before");

    begin ();
    CHECK (K.loop (3));
    Old = neg (A);
    K.endloop ();
    store (A, Old);
    WRONG ("after its end");

    begin ();
    CHECK (K.var (yo_f32, { 1 }));
    CHECK (!K.arg (yo_f32, { 1 }));
    WRONG ("before variables");
}

static void
closed ()
{
    fn D = Ctx->func ();
    val X = D.arg (yo_f32, {});

    begin ();
    store (A, A.num (1));
    CHECK (K.compile ());
    CHECK (!K.axis (2));
    CHECK (strstr (yo_error (), "first use"));
    CHECK (!neg (A));
    CHECK (strstr (yo_error (), "first use"));

    /* A call closes a definition too.  */
    D.ret (neg (X));
    begin ();
    CHECK (D (A (N)));
    CHECK (!neg (X));
    CHECK (strstr (yo_error (), "first use"));
}

static void
defs ()
{
    fn D = Ctx->func (), Other = Ctx->func ();
    fn WrongKind;
    val X = D.arg (yo_f32, { 8 }), Y;

    /* What belongs to one definition does not work in another.  */
    begin ();
    CHECK (!add (A, X));
    WRONG ("another function");

    /* The end is missing.  */
    begin ();
    CHECK (!D (A));
    WRONG ("no result");

    D = Ctx->func ();
    X = D.arg (yo_f32, { 8 });

    Y = D.axis (8);
    WrongKind = D;
    CHECK (!WrongKind.loop (2));
    CHECK (!WrongKind.var (yo_f32, { 2 }));
    store (X, X);
    CHECK (!WrongKind.compile ());
    CHECK (!WrongKind.launch ({ buf () }));

    X = Other.arg (yo_f32, { 8 });

    Y = Other.axis (8);
    Other.ret (X (Y));
    begin ();
    CHECK (!Other (A));
    WRONG ("bind the axis first");
}

static void
calls ()
{
    fn D = Ctx->func ();
    val X = D.arg (yo_f32, { 8 });

    D.ret (neg (X));

    begin ();
    CHECK (!D (A, A));
    WRONG ("1 arguments, not 2");

    begin ();
    CHECK (!D (B));
    WRONG ("argument 0");

    begin ();
    CHECK (!D (C));
    WRONG ("argument 0");

    begin ();
    CHECK (!fn () (A));
    WRONG ("needs a function");

    begin ();
    CHECK (!K.call ({ A }));
    WRONG ("itself");

    begin ();
    K.ret (A);
    WRONG ("store into");
}

/* A value of a loop that has ended cannot be an argument of a call.  */
static void
callEnded ()
{
    fn D = Ctx->func ();
    val X = D.arg (yo_f32, { 8 }), Old;

    D.ret (neg (X));

    begin ();
    CHECK (K.loop (3));
    Old = neg (A);
    K.endloop ();
    CHECK (!D (Old));
    WRONG ("after its end");
}

static void
launches ()
{
    std::unique_ptr<ctx> Second = ctx::open (Device);
    float Data[8] = { 0 };
    buf X = makeBuffer (yo_f32, { 8 }, Data), Y;

    K = Ctx->kernel ();
    A = K.arg (yo_f32, { 8 });

    store (A, A.num (1));

    CHECK (!K.launch ({ X, X }));
    CHECK (strstr (yo_error (), "1 arguments"));
    CHECK (!K.launch ({ buf () }));
    CHECK (strstr (yo_error (), "null"));
    CHECK (!K.launch ({ makeBuffer (yo_i32, { 8 }, nullptr) }));
    CHECK (strstr (yo_error (), "type"));
    CHECK (!K.launch ({ makeBuffer (yo_f32, { 2, 4 }, nullptr) }));
    CHECK (strstr (yo_error (), "shape"));

    Y = Second->bufnew (yo_f32, { 8 });

    CHECK (!K.launch ({ Y }));
    CHECK (strstr (yo_error (), "context"));
    Second.reset ();

    CHECK (K.launch ({ X }));
}

static void
buffers ()
{
    buf X = Ctx->bufnew (yo_uint (3), { 5, 3 });

    CHECK (!Ctx->bufnew (yo_type_t (0), { 1 }));
    CHECK (!Ctx->bufnew (yo_type_t (3 << 24 | 8), { 1 }));
    CHECK (!Ctx->bufnew (yo_sint (200), { 1 }));
    CHECK (!Ctx->bufnew (yo_f32, { 0 }));
    CHECK (!Ctx->bufnew (yo_f32, { 1, 1, 1, 1, 1, 1, 1, 1, 1 }));
    CHECK (!Ctx->bufnew (yo_f64, { INT64_MAX, INT64_MAX }));
    CHECK (*yo_error ());

    /* 15 elements of 4 bits.  */
    CHECK (X && X.size () == 8);
    CHECK (!X.write (nullptr));
    CHECK (!buf ().read (&X));
    CHECK (buf ().size () == 0);

    if (isGPU ())
        skip ("getData");
    else
        CHECK ((uintptr_t)X.data () % 64 == 0 && X.data ());

    X = Ctx->bufnew (yo_f64, {});

    CHECK (X && X.size () == 8);
}

static void
devices ()
{
    CHECK (!ctx::open (nullptr));
    CHECK (!ctx::open ("toaster"));
    CHECK (strstr (yo_error (), "toaster"));
    CHECK (!ctx::open ("rocm:x"));
    CHECK (!ctx::open ("rocm:-1"));
}

/* Questions about values.  */
static void
queries ()
{
    begin ();
    CHECK (A.type () == yo_f32 && A.rank () == 1 && A.dim (0) == 8);
    CHECK (B.rank () == 2 && B.dim (0) == 4 && B.dim (1) == 8);
    CHECK (B.dim (2) == -1 && B.dim (-1) == -1);
    CHECK (N.type () == yo_index && N.rank () == 0);
    CHECK (lt (A, A).type () == yo_bool);
    CHECK (B (K.axis (4), N).rank () == 0);
    CHECK (bind (N, { N, K.axis (3) }).rank () == 2);
    CHECK (bind (N, { K.axis (3), N }).dim (0) == 3);
    CHECK (K.compile ());
}

/* Only errors have a text.  */
static void
noError ()
{
    CHECK (!*yo_error ());
    begin ();
    store (A, neg (A));
    CHECK (K.compile ());
    CHECK (!*yo_error ());
}

MAIN (TEST (null), TEST (nullValue), TEST (storeNull), TEST (updateNull),
      TEST (types), TEST (ranks), TEST (axes), TEST (positions), TEST (loops),
      TEST (closed), TEST (defs), TEST (calls), TEST (callEnded),
      TEST (launches), TEST (buffers), TEST (devices), TEST (queries),
      TEST (noError))
