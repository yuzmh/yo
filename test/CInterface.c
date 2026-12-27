/*===-- CInterface.c - The C interface ----------------------------*- C -*-===*\
|*                                                                            *|
|* Part of the YoPi project, under the MIT License.                           *|
|* SPDX-License-Identifier: MIT                                               *|
|*                                                                            *|
|*===----------------------------------------------------------------------===*|
|*                                                                            *|
|* The other tests use the C++ interface, which this one only wraps. So this  *|
|* calls each function once, from C.                                          *|
|*                                                                            *|
\*===----------------------------------------------------------------------===*/

#include "yopi-c/Core.h"
#include <stdio.h>
#include <string.h>

static int Failures;

#define CHECK(X)                                                               \
  do {                                                                         \
    if (!(X)) {                                                                \
      printf("%s:%d: failed: %s (%s)\n", __FILE__, __LINE__, #X,               \
             YopiGetLastError());                                              \
      ++Failures;                                                              \
    }                                                                          \
  } while (0)

/* Y[I] = the sum over J of 2 * A[I][J] * X[J] + 1, repeated in a loop. */
static void testProduct(YopiContextRef C) {
  enum { M = 5, N = 7 };
  const int64_t Shape[] = {M, N};
  const float Ones[N] = {1, 1, 1, 1, 1, 1, 1};
  float AData[M * N], XData[N], YData[M];

  YopiFunctionRef Twice = YopiCreateFunction(C);
  YopiTensorRef Arg = YopiAddArgument(Twice, YopiF32Type(), NULL, 0);
  YopiSetResult(Twice, YopiBuildMul(Arg, YopiConstReal(Arg, 2)));

  YopiFunctionRef K = YopiCreateKernel(C);
  YopiTensorRef A = YopiAddArgument(K, YopiF32Type(), Shape, 2);
  YopiTensorRef X = YopiAddArgument(K, YopiF32Type(), &Shape[1], 1);
  YopiTensorRef Y = YopiAddArgument(K, YopiF32Type(), &Shape[0], 1);
  YopiTensorRef V = YopiCreateVariable(K, YopiF32Type(), &Shape[0], 1);
  YopiTensorRef One = YopiCreateConstant(K, YopiF32Type(), &Shape[1], 1, Ones);
  YopiTensorRef I = YopiCreateAxis(K, M), J = YopiCreateAxis(K, N);
  YopiTensorRef At[] = {I, J};

  YopiTensorRef Product =
      YopiBuildMul(YopiBuildAt(A, At, 2), YopiBuildAt(X, &J, 1));
  Product = YopiBuildCall(Twice, &Product, 1);
  Product = YopiBuildFMA(Product, YopiBuildAt(One, &J, 1),
                         YopiConstInt(Product, 0));
  YopiBuildStore(V, YopiConstInt(V, 1));
  CHECK(YopiBeginLoop(K, 2));
  YopiTensorRef Place = YopiBuildAt(V, &I, 1);
  YopiBuildUpdate(YopiAdd, Place,
                  YopiBuildReduce(YopiAdd, Product, &J, 1));
  YopiEndLoop(K);
  YopiBuildStore(Y, V);

  CHECK(YopiTypeOf(A) == YopiF32Type());
  CHECK(YopiGetRank(A) == 2 && YopiGetDim(A, 1) == N);
  CHECK(!YopiCompileKernel(K));

  for (int E = 0; E < M * N; ++E)
    AData[E] = (float)(E % 5 - 2);
  for (int E = 0; E < N; ++E)
    XData[E] = (float)(E - 3);

  YopiBufferRef B[] = {YopiCreateBuffer(C, YopiF32Type(), Shape, 2),
                       YopiCreateBuffer(C, YopiF32Type(), &Shape[1], 1),
                       YopiCreateBuffer(C, YopiF32Type(), &Shape[0], 1)};
  CHECK(!YopiWriteBuffer(B[0], AData) && !YopiWriteBuffer(B[1], XData));
  CHECK(YopiGetBufferSize(B[0]) == sizeof(AData));
  CHECK(!YopiLaunchKernel(K, B, 3));
  CHECK(!YopiContextWait(C));
  CHECK(!YopiReadBuffer(B[2], YData));

  for (int P = 0; P < M; ++P) {
    float Sum = 1;
    for (int Q = 0; Q < N; ++Q)
      Sum += 2 * 2 * AData[P * N + Q] * XData[Q];
    CHECK(YData[P] == Sum);
  }
  if (YopiGetBufferData(B[2]))
    CHECK(!memcmp(YopiGetBufferData(B[2]), YData, sizeof(YData)));
  for (int E = 0; E < 3; ++E)
    YopiDisposeBuffer(B[E]);
}

/* The other builders, on integers. */
static void testBuilders(YopiContextRef C) {
  const int64_t Size = 9;
  int32_t Data[9], Out[9];

  YopiFunctionRef K = YopiCreateKernel(C);
  YopiTensorRef X = YopiAddArgument(K, YopiSignedType(32), &Size, 1);
  YopiTensorRef Y = YopiAddArgument(K, YopiSignedType(32), &Size, 1);
  YopiTensorRef I = YopiCreateAxis(K, Size);
  YopiTensorRef V = YopiBuildAt(X, &I, 1);

  V = YopiBuildSelect(YopiBuildLt(V, YopiConstInt(V, 0)), YopiBuildNeg(V), V);
  V = YopiBuildBitCast(V, YopiUnsignedType(32));
  V = YopiBuildCast(V, YopiSignedType(32));
  YopiBuildStore(Y, YopiBuildBind(V, &I, 1));

  for (int E = 0; E < 9; ++E)
    Data[E] = E * 3 - 11;
  YopiBufferRef B[] = {YopiCreateBuffer(C, YopiSignedType(32), &Size, 1),
                       YopiCreateBuffer(C, YopiSignedType(32), &Size, 1)};
  CHECK(!YopiWriteBuffer(B[0], Data));
  CHECK(!YopiLaunchKernel(K, B, 2));
  CHECK(!YopiReadBuffer(B[1], Out));
  for (int E = 0; E < 9; ++E)
    CHECK(Out[E] == (Data[E] < 0 ? -Data[E] : Data[E]));

  /* Mistakes return NULL or a value other than 0. */
  K = YopiCreateKernel(C);
  X = YopiAddArgument(K, YopiBoolType(), &Size, 1);
  CHECK(!YopiBuildAdd(X, YopiCreateAxis(K, Size)));
  CHECK(YopiCompileKernel(K));
  CHECK(strstr(YopiGetLastError(), "different types"));
}

int main(int Argc, char **Argv) {
  YopiContextRef C = YopiContextCreate(Argc > 1 ? Argv[1] : "cpu");
  CHECK(C);
  if (C) {
    testProduct(C);
    testBuilders(C);
    YopiContextDispose(C);
  }
  CHECK(!YopiContextCreate("toaster"));
  return Failures != 0;
}
