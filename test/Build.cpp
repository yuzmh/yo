//===- Build.cpp - Mistakes, which the compiler has to report -------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

/// A kernel with the usual arguments, for mistakes.
static Kernel K;
static Tensor A, B, C, N;

static void begin() {
  K = Ctx->createKernel();
  A = K.addArgument(F32, {8});
  B = K.addArgument(F32, {4, 8});
  C = K.addArgument(SI32, {8});
  N = K.createAxis(8);
}

/// Check that K cannot be compiled, and that the text of the error contains
/// WORD.
#define WRONG(word) wrong(__LINE__, word)

static void wrong(int Line, const char *Word) {
  bool Good = K.compile();

  if (!Good && strstr(getLastError(), Word))
    return;

  printf("%s:%d: %s with the text \"%s\", which should have \"%s\"\n", __FILE__,
         Line, Good ? "no failure" : "failure", getLastError(), Word);
  Failures++;
}

/// Nothing here has effects, but nothing may crash.
static void null() {
  Tensor None;
  Function F;
  Kernel G;
  Buffer D;

  CHECK(!F.addArgument(F32, {3}));
  CHECK(!G.createVariable(F32, {3}));
  CHECK(!F.createConstant(F32, {3}, "abcdabcdabcd"));
  CHECK(!F.createAxis(3));
  CHECK(!G.beginLoop(3));
  G.endLoop();
  F.setResult(None);
  store(None, None);
  update(BinaryOp::Add, None, None);
  D.release();

  CHECK(!neg(None));
  CHECK(!add(None, None));
  CHECK(!select(None, None, None));
  CHECK(!cast(None, F32));
  CHECK(!bitCast(None, F32));
  CHECK(!None.getInt(1));
  CHECK(!None.getFloat(1));
  CHECK(!None(None));
  CHECK(!bind(None, {None}));
  CHECK(!reduce(BinaryOp::Add, None, {None}));

  CHECK(None.getElementType() == ElementType());
  CHECK(None.getRank() == -1);
  CHECK(None.getDimSize(0) == -1);

  CHECK(!G.compile());
  CHECK(!G.launch({}));
}

/// A mistake whose result is nullptr has to stop the compilation.
static void nullValue() {
  begin();
  store(A, add(A, cast(C, ElementType())));
  WRONG("not a type");

  begin();
  store(A(C(N)), A.getInt(1));
  WRONG("type of an index");

  begin();
  CHECK(!add(A, Tensor()));
  CHECK(!select(Tensor(), A, A));
  CHECK(!A(Tensor()));
}

/// Even without an earlier error, storing nullptr is a mistake.
static void storeNull() {
  begin();
  store(A, Tensor());
  CHECK(!K.compile());
}

static void updateNull() {
  begin();
  update(BinaryOp::Add, A(N), Tensor());
  CHECK(!K.compile());
}

static void types() {
  begin();
  CHECK(!add(A, C));
  WRONG("different types");

  begin();
  CHECK(!sqrt(C));
  WRONG("");

  begin();
  CHECK(!bitAnd(A, A));
  WRONG("");

  begin();
  CHECK(!select(C, A, A));
  WRONG("Bool");

  begin();
  CHECK(!bitCast(A, F64));
  WRONG("same width");

  begin();
  CHECK(!C.getFloat(0.5));
  WRONG("fraction");

  begin();
  store(A, C);
  WRONG("cast");

  begin();
  CHECK(!reduce(BinaryOp::Xor, A(N), {N}));
  WRONG("type");

  begin();
  CHECK(!reduce(BinaryOp::Sub, A(N), {N}));
  WRONG("");

  begin();
  CHECK(!K.addArgument(ElementType(ElementType::IEEE, 24), {2}));
  WRONG("not a type");

  begin();
  CHECK(!cast(A, ElementType::getSInt(129)));
  CHECK(!cast(A, ElementType::getUInt(0)));
  WRONG("not a type");
}

static void ranks() {
  static const int64_t Shape[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};

  begin();
  CHECK(!add(A, B));
  WRONG("different shapes");

  begin();
  CHECK(!B(N));
  WRONG("2 positions, not 1");

  begin();
  CHECK(!add(B, A(N)));
  WRONG("element");

  begin();
  CHECK(!bind(A, {N}));
  WRONG("scalar");

  begin();
  CHECK(!reduce(BinaryOp::Add, A, {N}));
  WRONG("element");

  begin();
  store(B, A);
  WRONG("shape");

  begin();
  store(A(N), A);
  WRONG("one element");

  begin();
  CHECK(!K.addArgument(F32, Shape));
  WRONG("9 dimensions");

  begin();
  CHECK(!K.addArgument(F32, {4, 0}));
  WRONG("positive");

  begin();
  CHECK(!K.addArgument(F32, {INT64_MAX, 4}));
  WRONG("too large");

  // A whole tensor is not an element.
  begin();
  update(BinaryOp::Add, B, B.getInt(1));
  WRONG("position");
}

static void axes() {
  begin();
  CHECK(!K.createAxis(0));
  WRONG("positive length");

  begin();
  CHECK(!bind(A(N), {K.createAxis(8)}));
  WRONG("axis that is not bound");

  begin();
  CHECK(!bind(B(K.createAxis(4), N), {N, N}));
  WRONG("");

  begin();
  CHECK(!reduce(BinaryOp::Add, A(N), {N, N}));
  WRONG("twice");

  begin();
  CHECK(!reduce(BinaryOp::Add, A(N), {add(N, N.getInt(1))}));
  WRONG("axes");

  begin();
  store(A, A(N));
  WRONG("axis");

  begin();
  store(A(N), B(K.createAxis(4), N));
  WRONG("reduction");
}

/// Positions with a known range are checked when the kernel is built.
static void positions() {
  begin();
  CHECK(!A(N.getInt(8)));
  WRONG("position 8");

  begin();
  CHECK(!A(N.getInt(-1)));
  WRONG("position -1");

  begin();
  CHECK(!A(add(N, N.getInt(1))));
  WRONG("position 8");

  begin();
  CHECK(!A(sub(N, N.getInt(1))));
  WRONG("position -1");

  begin();
  CHECK(!B(N, N));
  WRONG("position 7");

  begin();
  CHECK(A(sub(N.getInt(7), N)));
  CHECK(A(add(K.createAxis(4), N.getInt(4))));
  CHECK(K.compile());
}

static void loops() {
  Tensor Old;

  begin();
  CHECK(K.beginLoop(3));
  WRONG("no end");

  begin();
  K.endLoop();
  WRONG("no loop to end");

  begin();
  CHECK(!K.beginLoop(-1));
  WRONG("-1 times");

  begin();
  CHECK(K.beginLoop(3));
  CHECK(!K.addArgument(F32, {1}));
  WRONG("before loops");

  begin();
  CHECK(K.beginLoop(3));
  CHECK(!K.createVariable(F32, {1}));
  WRONG("variables have to come before");

  begin();
  CHECK(K.beginLoop(3));
  Old = neg(A);
  K.endLoop();
  store(A, Old);
  WRONG("after the end");

  begin();
  CHECK(K.createVariable(F32, {1}));
  CHECK(!K.addArgument(F32, {1}));
  WRONG("before variables");
}

static void closed() {
  Function D = Ctx->createFunction();
  Tensor X = D.addArgument(F32, {});

  begin();
  store(A, A.getInt(1));
  CHECK(K.compile());
  CHECK(!K.createAxis(2));
  CHECK(strstr(getLastError(), "first use"));
  CHECK(!neg(A));
  CHECK(strstr(getLastError(), "first use"));

  // A call closes a definition too.
  D.setResult(neg(X));
  begin();
  CHECK(D(A(N)));
  CHECK(!neg(X));
  CHECK(strstr(getLastError(), "first use"));
}

static void defs() {
  Function D = Ctx->createFunction(), Other = Ctx->createFunction();
  Kernel WrongKind;
  Tensor X = D.addArgument(F32, {8}), Y;

  // What belongs to one definition does not work in another.
  begin();
  CHECK(!add(A, X));
  WRONG("another function");

  // The end is missing.
  begin();
  CHECK(!D(A));
  WRONG("no result");

  D = Ctx->createFunction();
  X = D.addArgument(F32, {8});
  Y = D.createAxis(8);
  WrongKind = Kernel(D.getImpl());
  CHECK(!WrongKind.beginLoop(2));
  CHECK(!WrongKind.createVariable(F32, {2}));
  store(X, X);
  CHECK(!WrongKind.compile());
  CHECK(!WrongKind.launch({Buffer()}));

  X = Other.addArgument(F32, {8});
  Y = Other.createAxis(8);
  Other.setResult(X(Y));
  begin();
  CHECK(!Other(A));
  WRONG("bind the axis first");
}

static void calls() {
  Function D = Ctx->createFunction();
  Tensor X = D.addArgument(F32, {8});

  D.setResult(neg(X));

  begin();
  CHECK(!D(A, A));
  WRONG("1 arguments, not 2");

  begin();
  CHECK(!D(B));
  WRONG("argument 0");

  begin();
  CHECK(!D(C));
  WRONG("argument 0");

  begin();
  CHECK(!Function()(A));
  WRONG("needs a function");

  begin();
  CHECK(!K.call({A}));
  WRONG("itself");

  begin();
  K.setResult(A);
  WRONG("store into");
}

/// A value of a loop that has ended cannot be an argument of a call.
static void callEnded() {
  Function D = Ctx->createFunction();
  Tensor X = D.addArgument(F32, {8}), Old;

  D.setResult(neg(X));

  begin();
  CHECK(K.beginLoop(3));
  Old = neg(A);
  K.endLoop();
  CHECK(!D(Old));
  WRONG("after the end");
}

static void launches() {
  std::unique_ptr<Context> Second = Context::create(Device);
  float Data[8] = {0};
  Buffer X = makeBuffer(F32, {8}, Data), Y;

  K = Ctx->createKernel();
  A = K.addArgument(F32, {8});
  store(A, A.getInt(1));

  CHECK(!K.launch({X, X}));
  CHECK(strstr(getLastError(), "1 arguments"));
  CHECK(!K.launch({Buffer()}));
  CHECK(strstr(getLastError(), "null"));
  CHECK(!K.launch({makeBuffer(SI32, {8}, nullptr)}));
  CHECK(strstr(getLastError(), "type"));
  CHECK(!K.launch({makeBuffer(F32, {2, 4}, nullptr)}));
  CHECK(strstr(getLastError(), "shape"));

  Y = Second->createBuffer(F32, {8});
  CHECK(!K.launch({Y}));
  CHECK(strstr(getLastError(), "context"));
  Second.reset();

  CHECK(K.launch({X}));
}

static void buffers() {
  Buffer X = Ctx->createBuffer(ElementType::getUInt(3), {5, 3});

  CHECK(!Ctx->createBuffer(ElementType(), {1}));
  CHECK(!Ctx->createBuffer(ElementType(ElementType::IEEE, 8), {1}));
  CHECK(!Ctx->createBuffer(ElementType::getSInt(200), {1}));
  CHECK(!Ctx->createBuffer(F32, {0}));
  CHECK(!Ctx->createBuffer(F32, {1, 1, 1, 1, 1, 1, 1, 1, 1}));
  CHECK(!Ctx->createBuffer(F64, {INT64_MAX, INT64_MAX}));
  CHECK(*getLastError());

  // 15 elements of 4 bits.
  CHECK(X && X.getSizeInBytes() == 8);
  CHECK(!X.write(nullptr));
  CHECK(!Buffer().read(&X));
  CHECK(Buffer().getSizeInBytes() == 0);

  if (isGPU())
    skip("getData");
  else
    CHECK((uintptr_t)X.getData() % 64 == 0 && X.getData());

  X = Ctx->createBuffer(F64, {});
  CHECK(X && X.getSizeInBytes() == 8);
}

static void devices() {
  CHECK(!Context::create(nullptr));
  CHECK(!Context::create("toaster"));
  CHECK(strstr(getLastError(), "toaster"));
  CHECK(!Context::create("rocm:x"));
  CHECK(!Context::create("rocm:-1"));
}

/// Questions about values.
static void queries() {
  begin();
  CHECK(A.getElementType() == F32 && A.getRank() == 1 && A.getDimSize(0) == 8);
  CHECK(B.getRank() == 2 && B.getDimSize(0) == 4 && B.getDimSize(1) == 8);
  CHECK(B.getDimSize(2) == -1 && B.getDimSize(-1) == -1);
  CHECK(N.getElementType() == Index && N.getRank() == 0);
  CHECK(lt(A, A).getElementType() == Bool);
  CHECK(B(K.createAxis(4), N).getRank() == 0);
  CHECK(bind(N, {N, K.createAxis(3)}).getRank() == 2);
  CHECK(bind(N, {K.createAxis(3), N}).getDimSize(0) == 3);
  CHECK(K.compile());
}

/// Only errors have a text.
static void noError() {
  CHECK(!*getLastError());
  begin();
  store(A, neg(A));
  CHECK(K.compile());
  CHECK(!*getLastError());
}

MAIN(TEST(null), TEST(nullValue), TEST(storeNull), TEST(updateNull),
     TEST(types), TEST(ranks), TEST(axes), TEST(positions), TEST(loops),
     TEST(closed), TEST(defs), TEST(calls), TEST(callEnded), TEST(launches),
     TEST(buffers), TEST(devices), TEST(queries), TEST(noError))
