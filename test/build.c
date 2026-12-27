/* Mistakes in the use of the builder.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* A kernel with the usual arguments, for mistakes.  */
static yo_kern *k;
static yo_ten *a, *b, *c, *n;

static void begin(void)
{
    k = yo_newkern(ctx);
    a = yo_arg(k, YO_F32, YO_SHAPE(8));
    b = yo_arg(k, YO_F32, YO_SHAPE(4, 8));
    c = yo_arg(k, YO_I32, YO_SHAPE(8));
    n = yo_axis(k, 8);
}

/* Check that K cannot be compiled, and that the text of the error contains
   WORD.  */
#define WRONG(word) wrong(__LINE__, word)

static void wrong(int line, const char *word)
{
    int status = yo_compile(k);

    if (status == -1 && strstr(yo_error(), word))
        return;

    printf("%s:%d: status %d with the text \"%s\", which should have \"%s\"\n",
           __FILE__, line, status, yo_error(), word);
    failures++;
}

/* Nothing here has effects, but nothing may crash.  */
static void null(void)
{
    yo_ten *none = NULL;

    CHECK(!yo_newdef(NULL));
    CHECK(!yo_newkern(NULL));
    CHECK(!yo_arg(NULL, YO_F32, YO_SHAPE(3)));
    CHECK(!yo_var(NULL, YO_F32, YO_SHAPE(3)));
    CHECK(!yo_const(NULL, YO_F32, YO_SHAPE(3), "abcdabcdabcd"));
    CHECK(!yo_axis(NULL, 3));
    CHECK(!yo_for(NULL, 3));
    yo_end(NULL);
    yo_ret(NULL, NULL);
    yo_store(NULL, NULL);
    yo_update(YO_ADD, NULL, NULL);
    yo_close(NULL);
    yo_freebuf(NULL);

    CHECK(!yo_neg(none));
    CHECK(!yo_add(none, none));
    CHECK(!yo_select(none, none, none));
    CHECK(!yo_cast(none, YO_F32));
    CHECK(!yo_bits(none, YO_F32));
    CHECK(!yo_int(none, 1));
    CHECK(!yo_float(none, 1));
    CHECK(!yo_at(none, none));
    CHECK(!yo_bind(none, none));
    CHECK(!yo_reduce(YO_ADD, none, none));

    CHECK(yo_typeof(none) == 0);
    CHECK(yo_rank(none) == -1);
    CHECK(yo_dim(none, 0) == -1);

    CHECK(yo_compile(NULL) == -1);
    CHECK(yo_launchn(NULL, 0, NULL) == -1);
    CHECK(yo_wait(NULL) == -1);
}

/* A mistake whose result is NULL has to stop the compilation.  */
static void nullvalue(void)
{
    begin();
    yo_store(a, yo_add(a, yo_cast(c, 0)));
    WRONG("not a type");

    begin();
    yo_store(yo_at(a, yo_at(c, n)), yo_int(a, 1));
    WRONG("YO_INDEX");

    begin();
    CHECK(!yo_add(a, NULL));
    CHECK(!yo_select(NULL, a, a));
    CHECK(!yo_at(a, NULL));
}

/* Even without an earlier error, storing NULL is a mistake.  */
static void storenull(void)
{
    begin();
    yo_store(a, NULL);
    CHECK(yo_compile(k) == -1);
}

static void updatenull(void)
{
    begin();
    yo_update(YO_ADD, yo_at(a, n), NULL);
    CHECK(yo_compile(k) == -1);
}

static void types(void)
{
    begin();
    CHECK(!yo_add(a, c));
    WRONG("different types");

    begin();
    CHECK(!yo_sqrt(c));
    WRONG("");

    begin();
    CHECK(!yo_and(a, a));
    WRONG("");

    begin();
    CHECK(!yo_select(c, a, a));
    WRONG("YO_BOOL");

    begin();
    CHECK(!yo_bits(a, YO_F64));
    WRONG("same width");

    begin();
    CHECK(!yo_float(c, 0.5));
    WRONG("yo_float");

    begin();
    yo_store(a, c);
    WRONG("yo_cast");

    begin();
    CHECK(!yo_reduce(YO_XOR, yo_at(a, n), n));
    WRONG("type");

    begin();
    CHECK(!yo_reduce(YO_SUB, yo_at(a, n), n));
    WRONG("");

    begin();
    CHECK(!yo_arg(k, YO_DTYPE(YO_KIND_FLOAT, 24), YO_SHAPE(2)));
    WRONG("not a type");

    begin();
    CHECK(!yo_cast(a, YO_I(129)));
    CHECK(!yo_cast(a, YO_U(0)));
    WRONG("not a type");
}

static void ranks(void)
{
    static const int64_t shape[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};

    begin();
    CHECK(!yo_add(a, b));
    WRONG("different shapes");

    begin();
    CHECK(!yo_at(b, n));
    WRONG("2 positions, not 1");

    begin();
    CHECK(!yo_add(b, yo_at(a, n)));
    WRONG("yo_at");

    begin();
    CHECK(!yo_bind(a, n));
    WRONG("scalar");

    begin();
    CHECK(!yo_reduce(YO_ADD, a, n));
    WRONG("yo_at");

    begin();
    yo_store(b, a);
    WRONG("shape");

    begin();
    yo_store(yo_at(a, n), a);
    WRONG("one element");

    begin();
    CHECK(!yo_arg(k, YO_F32, 9, shape));
    WRONG("9 dimensions");

    begin();
    CHECK(!yo_arg(k, YO_F32, YO_SHAPE(4, 0)));
    WRONG("positive");

    begin();
    CHECK(!yo_arg(k, YO_F32, YO_SHAPE(INT64_MAX, 4)));
    WRONG("too large");

    /* A whole tensor is not an element.  */
    begin();
    yo_update(YO_ADD, b, yo_int(b, 1));
    WRONG("position");
}

static void axes(void)
{
    begin();
    CHECK(!yo_axis(k, 0));
    WRONG("positive length");

    begin();
    CHECK(!yo_bind(yo_at(a, n), yo_axis(k, 8)));
    WRONG("yo_bind");

    begin();
    CHECK(!yo_bind(yo_at(b, yo_axis(k, 4), n), n, n));
    WRONG("");

    begin();
    CHECK(!yo_reduce(YO_ADD, yo_at(a, n), n, n));
    WRONG("twice");

    begin();
    CHECK(!yo_reduce(YO_ADD, yo_at(a, n), yo_add(n, yo_int(n, 1))));
    WRONG("axes");

    begin();
    yo_store(a, yo_at(a, n));
    WRONG("axis");

    begin();
    yo_store(yo_at(a, n), yo_at(b, yo_axis(k, 4), n));
    WRONG("yo_reduce");
}

/* Positions with a known range are checked when the kernel is built.  */
static void positions(void)
{
    begin();
    CHECK(!yo_at(a, yo_int(n, 8)));
    WRONG("position 8");

    begin();
    CHECK(!yo_at(a, yo_int(n, -1)));
    WRONG("position -1");

    begin();
    CHECK(!yo_at(a, yo_add(n, yo_int(n, 1))));
    WRONG("position 8");

    begin();
    CHECK(!yo_at(a, yo_sub(n, yo_int(n, 1))));
    WRONG("position -1");

    begin();
    CHECK(!yo_at(b, n, n));
    WRONG("position 7");

    begin();
    CHECK(yo_at(a, yo_sub(yo_int(n, 7), n)));
    CHECK(yo_at(a, yo_add(yo_axis(k, 4), yo_int(n, 4))));
    CHECK(!yo_compile(k));
}

static void loops(void)
{
    yo_ten *old;

    begin();
    CHECK(yo_for(k, 3));
    WRONG("yo_end");

    begin();
    yo_end(k);
    WRONG("yo_for");

    begin();
    CHECK(!yo_for(k, -1));
    WRONG("-1 times");

    begin();
    CHECK(yo_for(k, 3));
    CHECK(!yo_arg(k, YO_F32, YO_SHAPE(1)));
    WRONG("before loops");

    begin();
    CHECK(yo_for(k, 3));
    CHECK(!yo_var(k, YO_F32, YO_SHAPE(1)));
    WRONG("yo_var has to come before");

    begin();
    CHECK(yo_for(k, 3));
    old = yo_neg(a);
    yo_end(k);
    yo_store(a, old);
    WRONG("after the end");

    begin();
    CHECK(yo_var(k, YO_F32, YO_SHAPE(1)));
    CHECK(!yo_arg(k, YO_F32, YO_SHAPE(1)));
    WRONG("before variables");
}

static void closed(void)
{
    yo_def *d = yo_newdef(ctx);
    yo_ten *x = yo_arg(d, YO_F32, YO_SCALAR);

    begin();
    yo_store(a, yo_int(a, 1));
    CHECK(!yo_compile(k));
    CHECK(!yo_axis(k, 2));
    CHECK(strstr(yo_error(), "first use"));
    CHECK(!yo_neg(a));
    CHECK(strstr(yo_error(), "first use"));

    /* A call closes a definition too.  */
    yo_ret(d, yo_neg(x));
    begin();
    CHECK(yo_call(d, yo_at(a, n)));
    CHECK(!yo_neg(x));
    CHECK(strstr(yo_error(), "first use"));
}

static void defs(void)
{
    yo_def *d = yo_newdef(ctx), *other = yo_newdef(ctx);
    yo_ten *x = yo_arg(d, YO_F32, YO_SHAPE(8)), *y;

    /* What belongs to one definition does not work in another.  */
    begin();
    CHECK(!yo_add(a, x));
    WRONG("another definition");

    /* The end is missing.  */
    begin();
    CHECK(!yo_call(d, a));
    WRONG("yo_ret");

    d = yo_newdef(ctx);
    x = yo_arg(d, YO_F32, YO_SHAPE(8));
    y = yo_axis(d, 8);
    CHECK(!yo_for(d, 2));
    CHECK(!yo_var(d, YO_F32, YO_SHAPE(2)));
    yo_store(x, x);
    CHECK(yo_compile(d) == -1);
    CHECK(yo_launch(d, NULL) == -1);

    x = yo_arg(other, YO_F32, YO_SHAPE(8));
    y = yo_axis(other, 8);
    yo_ret(other, yo_at(x, y));
    begin();
    CHECK(!yo_call(other, a));
    WRONG("yo_bind");
}

static void calls(void)
{
    yo_def *d = yo_newdef(ctx);
    yo_ten *x = yo_arg(d, YO_F32, YO_SHAPE(8));

    yo_ret(d, yo_neg(x));

    begin();
    CHECK(!yo_call(d, a, a));
    WRONG("1 arguments, not 2");

    begin();
    CHECK(!yo_call(d, b));
    WRONG("argument 0");

    begin();
    CHECK(!yo_call(d, c));
    WRONG("argument 0");

    begin();
    CHECK(!yo_call(NULL, a));
    WRONG("NULL");

    begin();
    CHECK(!yo_call(k, a));
    WRONG("itself");

    begin();
    yo_ret(k, a);
    WRONG("yo_store");
}

/* A value of a loop that has ended cannot be an argument of a call.  */
static void callended(void)
{
    yo_def *d = yo_newdef(ctx);
    yo_ten *x = yo_arg(d, YO_F32, YO_SHAPE(8)), *old;

    yo_ret(d, yo_neg(x));

    begin();
    CHECK(yo_for(k, 3));
    old = yo_neg(a);
    yo_end(k);
    CHECK(!yo_call(d, old));
    WRONG("after the end");
}

static void launches(void)
{
    yo_ctx *second = yo_open(device);
    float data[8] = {0};
    yo_buf *x = mkbuf(YO_F32, YO_SHAPE(8), data), *y;

    k = yo_newkern(ctx);
    a = yo_arg(k, YO_F32, YO_SHAPE(8));
    yo_store(a, yo_int(a, 1));

    CHECK(yo_launch(k, x, x) == -1);
    CHECK(strstr(yo_error(), "1 arguments"));
    CHECK(yo_launch(k, NULL) == -1);
    CHECK(strstr(yo_error(), "NULL"));
    CHECK(yo_launch(k, mkbuf(YO_I32, YO_SHAPE(8), NULL)) == -1);
    CHECK(strstr(yo_error(), "type"));
    CHECK(yo_launch(k, mkbuf(YO_F32, YO_SHAPE(2, 4), NULL)) == -1);
    CHECK(strstr(yo_error(), "shape"));

    y = yo_newbuf(second, YO_F32, YO_SHAPE(8));
    CHECK(yo_launch(k, y) == -1);
    CHECK(strstr(yo_error(), "context"));
    yo_close(second);

    CHECK(!yo_launch(k, x));
}

static void buffers(void)
{
    yo_buf *x = yo_newbuf(ctx, YO_U(3), YO_SHAPE(5, 3));

    CHECK(!yo_newbuf(NULL, YO_F32, YO_SHAPE(1)));
    CHECK(!yo_newbuf(ctx, 0, YO_SHAPE(1)));
    CHECK(!yo_newbuf(ctx, YO_DTYPE(YO_KIND_FLOAT, 8), YO_SHAPE(1)));
    CHECK(!yo_newbuf(ctx, YO_I(200), YO_SHAPE(1)));
    CHECK(!yo_newbuf(ctx, YO_F32, YO_SHAPE(0)));
    CHECK(!yo_newbuf(ctx, YO_F32, 9, (int64_t[9]){1}));
    CHECK(!yo_newbuf(ctx, YO_F64, YO_SHAPE(INT64_MAX, INT64_MAX)));
    CHECK(*yo_error());

    /* 15 elements of 4 bits.  */
    CHECK(x && yo_size(x) == 8);
    CHECK(yo_write(x, NULL) == -1);
    CHECK(yo_read(NULL, &x) == -1);
    CHECK(yo_size(NULL) == 0);

    if (isgpu())
        skip("yo_ptr");
    else
        CHECK((uintptr_t)yo_ptr(x) % 64 == 0 && yo_ptr(x));

    x = yo_newbuf(ctx, YO_F64, YO_SCALAR);
    CHECK(x && yo_size(x) == 8);
}

static void devices(void)
{
    CHECK(!yo_open(NULL));
    CHECK(!yo_open("toaster"));
    CHECK(strstr(yo_error(), "toaster"));
    CHECK(!yo_open("rocm:x"));
    CHECK(!yo_open("rocm:-1"));
}

/* Questions about values.  */
static void queries(void)
{
    begin();
    CHECK(yo_typeof(a) == YO_F32 && yo_rank(a) == 1 && yo_dim(a, 0) == 8);
    CHECK(yo_rank(b) == 2 && yo_dim(b, 0) == 4 && yo_dim(b, 1) == 8);
    CHECK(yo_dim(b, 2) == -1 && yo_dim(b, -1) == -1);
    CHECK(yo_typeof(n) == YO_INDEX && yo_rank(n) == 0);
    CHECK(yo_typeof(yo_lt(a, a)) == YO_BOOL);
    CHECK(yo_rank(yo_at(b, yo_axis(k, 4), n)) == 0);
    CHECK(yo_rank(yo_bind(n, n, yo_axis(k, 3))) == 2);
    CHECK(yo_dim(yo_bind(n, yo_axis(k, 3), n), 0) == 3);
    CHECK(!yo_compile(k));
}

/* Only errors have a text.  */
static void noerror(void)
{
    CHECK(!*yo_error());
    begin();
    yo_store(a, yo_neg(a));
    CHECK(!yo_compile(k));
    CHECK(!*yo_error());
}

MAIN(TEST(null), TEST(nullvalue), TEST(storenull), TEST(updatenull),
     TEST(types), TEST(ranks), TEST(axes), TEST(positions), TEST(loops),
     TEST(closed), TEST(defs), TEST(calls),
     TEST(callended),
     TEST(launches), TEST(buffers), TEST(devices), TEST(queries),
     TEST(noerror))
