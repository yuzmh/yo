/* Mistakes in the use of the builder.
   SPDX-License-Identifier: MIT  */

#include "test.h"

/* A kernel with the usual arguments, for mistakes.  */
static Kernel k;
static Tensor a, b, c, n;

static void begin(void)
{
    k = ctx->createKernel();
    a = k.addArgument(F32, {8});
    b = k.addArgument(F32, {4, 8});
    c = k.addArgument(I32, {8});
    n = k.createAxis(8);
}

/* Check that K cannot be compiled, and that the text of the error contains
   WORD.  */
#define WRONG(word) wrong(__LINE__, word)

static void wrong(int line, const char *word)
{
    int status = !k.compile();

    if (status == -1 && strstr(getLastError(), word))
        return;

    printf("%s:%d: status %d with the text \"%s\", which should have \"%s\"\n",
           __FILE__, line, status, getLastError(), word);
    failures++;
}

/* Nothing here has effects, but nothing may crash.  */
static void null(void)
{
    Tensor none;
    Function f;
    Kernel g;
    Buffer d;

    CHECK(!f.addArgument(F32, {3}));
    CHECK(!g.createVariable(F32, {3}));
    CHECK(!f.createConstant(F32, {3}, "abcdabcdabcd"));
    CHECK(!f.createAxis(3));
    CHECK(!g.beginLoop(3));
    g.endLoop();
    f.setResult(none);
    store(none, none);
    update(BinaryOp::Add, none, none);
    d.release();

    CHECK(!neg(none));
    CHECK(!add(none, none));
    CHECK(!select(none, none, none));
    CHECK(!cast(none, F32));
    CHECK(!bitCast(none, F32));
    CHECK(!none.getInt(1));
    CHECK(!none.getFloat(1));
    CHECK(!none(none));
    CHECK(!bind(none, {none}));
    CHECK(!reduce(BinaryOp::Add, none, {none}));

    CHECK(none.getType() == ElementType());
    CHECK(none.getRank() == -1);
    CHECK(none.getDim(0) == -1);

    CHECK(!g.compile());
    CHECK(!g.launch({}));
}

/* A mistake whose result is nullptr has to stop the compilation.  */
static void nullvalue(void)
{
    begin();
    store(a, add(a, cast(c, ElementType())));
    WRONG("not a type");

    begin();
    store(a(c(n)), a.getInt(1));
    WRONG("Index");

    begin();
    CHECK(!add(a, Tensor()));
    CHECK(!select(Tensor(), a, a));
    CHECK(!a(Tensor()));
}

/* Even without an earlier error, storing nullptr is a mistake.  */
static void storenull(void)
{
    begin();
    store(a, Tensor());
    CHECK(!k.compile());
}

static void updatenull(void)
{
    begin();
    update(BinaryOp::Add, a(n), Tensor());
    CHECK(!k.compile());
}

static void types(void)
{
    begin();
    CHECK(!add(a, c));
    WRONG("different types");

    begin();
    CHECK(!sqrt(c));
    WRONG("");

    begin();
    CHECK(!bitAnd(a, a));
    WRONG("");

    begin();
    CHECK(!select(c, a, a));
    WRONG("Bool");

    begin();
    CHECK(!bitCast(a, F64));
    WRONG("same width");

    begin();
    CHECK(!c.getFloat(0.5));
    WRONG("fraction");

    begin();
    store(a, c);
    WRONG("cast");

    begin();
    CHECK(!reduce(BinaryOp::Xor, a(n), {n}));
    WRONG("type");

    begin();
    CHECK(!reduce(BinaryOp::Sub, a(n), {n}));
    WRONG("");

    begin();
    CHECK(!k.addArgument(ElementType(ElementType::IEEE, 24), {2}));
    WRONG("not a type");

    begin();
    CHECK(!cast(a, getSigned(129)));
    CHECK(!cast(a, getUnsigned(0)));
    WRONG("not a type");
}

static void ranks(void)
{
    static const int64_t shape[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};

    begin();
    CHECK(!add(a, b));
    WRONG("different shapes");

    begin();
    CHECK(!b(n));
    WRONG("2 positions, not 1");

    begin();
    CHECK(!add(b, a(n)));
    WRONG("element");

    begin();
    CHECK(!bind(a, {n}));
    WRONG("scalar");

    begin();
    CHECK(!reduce(BinaryOp::Add, a, {n}));
    WRONG("element");

    begin();
    store(b, a);
    WRONG("shape");

    begin();
    store(a(n), a);
    WRONG("one element");

    begin();
    CHECK(!k.addArgument(F32, shape));
    WRONG("9 dimensions");

    begin();
    CHECK(!k.addArgument(F32, {4, 0}));
    WRONG("positive");

    begin();
    CHECK(!k.addArgument(F32, {INT64_MAX, 4}));
    WRONG("too large");

    /* A whole tensor is not an element.  */
    begin();
    update(BinaryOp::Add, b, b.getInt(1));
    WRONG("position");
}

static void axes(void)
{
    begin();
    CHECK(!k.createAxis(0));
    WRONG("positive length");

    begin();
    CHECK(!bind(a(n), {k.createAxis(8)}));
    WRONG("bound");

    begin();
    CHECK(!bind(b(k.createAxis(4), n), {n, n}));
    WRONG("");

    begin();
    CHECK(!reduce(BinaryOp::Add, a(n), {n, n}));
    WRONG("twice");

    begin();
    CHECK(!reduce(BinaryOp::Add, a(n), {add(n, n.getInt(1))}));
    WRONG("axes");

    begin();
    store(a, a(n));
    WRONG("axis");

    begin();
    store(a(n), b(k.createAxis(4), n));
    WRONG("reduction");
}

/* Positions with a known range are checked when the kernel is built.  */
static void positions(void)
{
    begin();
    CHECK(!a(n.getInt(8)));
    WRONG("position 8");

    begin();
    CHECK(!a(n.getInt(-1)));
    WRONG("position -1");

    begin();
    CHECK(!a(add(n, n.getInt(1))));
    WRONG("position 8");

    begin();
    CHECK(!a(sub(n, n.getInt(1))));
    WRONG("position -1");

    begin();
    CHECK(!b(n, n));
    WRONG("position 7");

    begin();
    CHECK(a(sub(n.getInt(7), n)));
    CHECK(a(add(k.createAxis(4), n.getInt(4))));
    CHECK(k.compile());
}

static void loops(void)
{
    Tensor old;

    begin();
    CHECK(k.beginLoop(3));
    WRONG("no end");

    begin();
    k.endLoop();
    WRONG("no loop to end");

    begin();
    CHECK(!k.beginLoop(-1));
    WRONG("-1 times");

    begin();
    CHECK(k.beginLoop(3));
    CHECK(!k.addArgument(F32, {1}));
    WRONG("before loops");

    begin();
    CHECK(k.beginLoop(3));
    CHECK(!k.createVariable(F32, {1}));
    WRONG("variables have to come before");

    begin();
    CHECK(k.beginLoop(3));
    old = neg(a);
    k.endLoop();
    store(a, old);
    WRONG("after the end");

    begin();
    CHECK(k.createVariable(F32, {1}));
    CHECK(!k.addArgument(F32, {1}));
    WRONG("before variables");
}

static void closed(void)
{
    Function d = ctx->createFunction();
    Tensor x = d.addArgument(F32, {});

    begin();
    store(a, a.getInt(1));
    CHECK(k.compile());
    CHECK(!k.createAxis(2));
    CHECK(strstr(getLastError(), "first use"));
    CHECK(!neg(a));
    CHECK(strstr(getLastError(), "first use"));

    /* A call closes a definition too.  */
    d.setResult(neg(x));
    begin();
    CHECK(d(a(n)));
    CHECK(!neg(x));
    CHECK(strstr(getLastError(), "first use"));
}

static void defs(void)
{
    Function d = ctx->createFunction(), other = ctx->createFunction();
    Kernel wrongkind;
    Tensor x = d.addArgument(F32, {8}), y;

    /* What belongs to one definition does not work in another.  */
    begin();
    CHECK(!add(a, x));
    WRONG("another function");

    /* The end is missing.  */
    begin();
    CHECK(!d(a));
    WRONG("no result");

    d = ctx->createFunction();
    x = d.addArgument(F32, {8});
    y = d.createAxis(8);
    wrongkind = Kernel(d.getImpl());
    CHECK(!wrongkind.beginLoop(2));
    CHECK(!wrongkind.createVariable(F32, {2}));
    store(x, x);
    CHECK(!wrongkind.compile());
    CHECK(!wrongkind.launch({Buffer()}));

    x = other.addArgument(F32, {8});
    y = other.createAxis(8);
    other.setResult(x(y));
    begin();
    CHECK(!other(a));
    WRONG("bound");
}

static void calls(void)
{
    Function d = ctx->createFunction();
    Tensor x = d.addArgument(F32, {8});

    d.setResult(neg(x));

    begin();
    CHECK(!d(a, a));
    WRONG("1 arguments, not 2");

    begin();
    CHECK(!d(b));
    WRONG("argument 0");

    begin();
    CHECK(!d(c));
    WRONG("argument 0");

    begin();
    CHECK(!Function()(a));
    WRONG("nullptr");

    begin();
    CHECK(!k.call({a}));
    WRONG("itself");

    begin();
    k.setResult(a);
    WRONG("store into");
}

/* A value of a loop that has ended cannot be an argument of a call.  */
static void callended(void)
{
    Function d = ctx->createFunction();
    Tensor x = d.addArgument(F32, {8}), old;

    d.setResult(neg(x));

    begin();
    CHECK(k.beginLoop(3));
    old = neg(a);
    k.endLoop();
    CHECK(!d(old));
    WRONG("after the end");
}

static void launches(void)
{
    std::unique_ptr<Context> second = Context::create(device);
    float data[8] = {0};
    Buffer x = mkbuf(F32, {8}, data), y;

    k = ctx->createKernel();
    a = k.addArgument(F32, {8});
    store(a, a.getInt(1));

    CHECK(!k.launch({x, x}));
    CHECK(strstr(getLastError(), "1 arguments"));
    CHECK(!k.launch({Buffer()}));
    CHECK(strstr(getLastError(), "nullptr"));
    CHECK(!k.launch({mkbuf(I32, {8}, nullptr)}));
    CHECK(strstr(getLastError(), "type"));
    CHECK(!k.launch({mkbuf(F32, {2, 4}, nullptr)}));
    CHECK(strstr(getLastError(), "shape"));

    y = second->createBuffer(F32, {8});
    CHECK(!k.launch({y}));
    CHECK(strstr(getLastError(), "context"));
    second.reset();

    CHECK(k.launch({x}));
}

static void buffers(void)
{
    Buffer x = ctx->createBuffer(getUnsigned(3), {5, 3});

    CHECK(!ctx->createBuffer(ElementType(), {1}));
    CHECK(!ctx->createBuffer(ElementType(ElementType::IEEE, 8), {1}));
    CHECK(!ctx->createBuffer(getSigned(200), {1}));
    CHECK(!ctx->createBuffer(F32, {0}));
    CHECK(!ctx->createBuffer(F32, {1, 1, 1, 1, 1, 1, 1, 1, 1}));
    CHECK(!ctx->createBuffer(F64, {INT64_MAX, INT64_MAX}));
    CHECK(*getLastError());

    /* 15 elements of 4 bits.  */
    CHECK(x && x.getSize() == 8);
    CHECK(!x.write(nullptr));
    CHECK(!Buffer().read(&x));
    CHECK(Buffer().getSize() == 0);

    if (isgpu())
        skip("getData");
    else
        CHECK((uintptr_t)x.getData() % 64 == 0 && x.getData());

    x = ctx->createBuffer(F64, {});
    CHECK(x && x.getSize() == 8);
}

static void devices(void)
{
    CHECK(!Context::create(nullptr));
    CHECK(!Context::create("toaster"));
    CHECK(strstr(getLastError(), "toaster"));
    CHECK(!Context::create("rocm:x"));
    CHECK(!Context::create("rocm:-1"));
}

/* Questions about values.  */
static void queries(void)
{
    begin();
    CHECK(a.getType() == F32 && a.getRank() == 1 && a.getDim(0) == 8);
    CHECK(b.getRank() == 2 && b.getDim(0) == 4 && b.getDim(1) == 8);
    CHECK(b.getDim(2) == -1 && b.getDim(-1) == -1);
    CHECK(n.getType() == Index && n.getRank() == 0);
    CHECK(lt(a, a).getType() == Bool);
    CHECK(b(k.createAxis(4), n).getRank() == 0);
    CHECK(bind(n, {n, k.createAxis(3)}).getRank() == 2);
    CHECK(bind(n, {k.createAxis(3), n}).getDim(0) == 3);
    CHECK(k.compile());
}

/* Only errors have a text.  */
static void noerror(void)
{
    CHECK(!*getLastError());
    begin();
    store(a, neg(a));
    CHECK(k.compile());
    CHECK(!*getLastError());
}

MAIN(TEST(null), TEST(nullvalue), TEST(storenull), TEST(updatenull),
     TEST(types), TEST(ranks), TEST(axes), TEST(positions), TEST(loops),
     TEST(closed), TEST(defs), TEST(calls),
     TEST(callended),
     TEST(launches), TEST(buffers), TEST(devices), TEST(queries),
     TEST(noerror))
