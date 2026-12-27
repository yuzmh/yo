/*===-- CInterface.c - The C interface ----------------------------*- C -*-===*\
|*                                                                            *|
|* Part of the Yo project, under the MIT License.                           *|
|* SPDX-License-Identifier: MIT                                               *|
|*                                                                            *|
|*===----------------------------------------------------------------------===*|
|*                                                                            *|
|* The other tests use the C++ interface, which this one only wraps. So this  *|
|* calls each function once, from C.                                          *|
|*                                                                            *|
\*===----------------------------------------------------------------------===*/

#include "yo-c/Core.h"
#include <stdio.h>
#include <string.h>

static int Failures;

#define CHECK(X)                                                               \
  do {                                                                         \
    if (!(X)) {                                                                \
      printf("%s:%d: failed: %s (%s)\n", __FILE__, __LINE__, #X,               \
             YoGetLastError());                                              \
      ++Failures;                                                              \
    }                                                                          \
  } while (0)

/* Y[I] = the sum over J of 2 * A[I][J] * X[J] + 1, repeated in a loop. */
static void testProduct(YoContextRef C) {
  enum { M = 5, N = 7 };
  const int64_t Shape[] = {M, N};
  const float Ones[N] = {1, 1, 1, 1, 1, 1, 1};
  float AData[M * N], XData[N], YData[M];

  YoFunctionRef Twice = YoCreateFunction(C);
  YoTensorRef Arg = YoAddArgument(Twice, YoF32Type(), NULL, 0);
  YoSetResult(Twice, YoBuildMul(Arg, YoConstReal(Arg, 2)));

  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YoAddArgument(K, YoF32Type(), Shape, 2);
  YoTensorRef X = YoAddArgument(K, YoF32Type(), &Shape[1], 1);
  YoTensorRef Y = YoAddArgument(K, YoF32Type(), &Shape[0], 1);
  YoTensorRef V = YoCreateVariable(K, YoF32Type(), &Shape[0], 1);
  YoTensorRef One = YoCreateConstant(K, YoF32Type(), &Shape[1], 1, Ones);
  YoTensorRef I = YoCreateAxis(K, M), J = YoCreateAxis(K, N);
  YoTensorRef At[] = {I, J};

  YoTensorRef Product =
      YoBuildMul(YoBuildAt(A, At, 2), YoBuildAt(X, &J, 1));
  Product = YoBuildCall(Twice, &Product, 1);
  Product = YoBuildFMA(Product, YoBuildAt(One, &J, 1),
                         YoConstInt(Product, 0));
  YoBuildStore(V, YoConstInt(V, 1));
  CHECK(YoBeginLoop(K, 2));
  YoTensorRef Place = YoBuildAt(V, &I, 1);
  YoBuildUpdate(YoAdd, Place,
                  YoBuildReduce(YoAdd, Product, &J, 1));
  YoEndLoop(K);
  YoBuildStore(Y, V);

  CHECK(YoTypeOf(A) == YoF32Type());
  CHECK(YoGetRank(A) == 2 && YoGetDim(A, 1) == N);
  CHECK(!YoCompileKernel(K));

  for (int E = 0; E < M * N; ++E)
    AData[E] = (float)(E % 5 - 2);
  for (int E = 0; E < N; ++E)
    XData[E] = (float)(E - 3);

  YoBufferRef B[] = {YoCreateBuffer(C, YoF32Type(), Shape, 2),
                       YoCreateBuffer(C, YoF32Type(), &Shape[1], 1),
                       YoCreateBuffer(C, YoF32Type(), &Shape[0], 1)};
  CHECK(!YoWriteBuffer(B[0], AData) && !YoWriteBuffer(B[1], XData));
  CHECK(YoGetBufferSize(B[0]) == sizeof(AData));
  CHECK(!YoLaunchKernel(K, B, 3));
  CHECK(!YoContextWait(C));
  CHECK(!YoReadBuffer(B[2], YData));

  for (int P = 0; P < M; ++P) {
    float Sum = 1;
    for (int Q = 0; Q < N; ++Q)
      Sum += 2 * 2 * AData[P * N + Q] * XData[Q];
    CHECK(YData[P] == Sum);
  }
  if (YoGetBufferData(B[2]))
    CHECK(!memcmp(YoGetBufferData(B[2]), YData, sizeof(YData)));
  for (int E = 0; E < 3; ++E)
    YoDisposeBuffer(B[E]);
}

/* The other builders, on integers. */
static void testBuilders(YoContextRef C) {
  const int64_t Size = 9;
  int32_t Data[9], Out[9];

  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YoAddArgument(K, YoSignedType(32), &Size, 1);
  YoTensorRef Y = YoAddArgument(K, YoSignedType(32), &Size, 1);
  YoTensorRef I = YoCreateAxis(K, Size);
  YoTensorRef V = YoBuildAt(X, &I, 1);

  V = YoBuildSelect(YoBuildLt(V, YoConstInt(V, 0)), YoBuildNeg(V), V);
  V = YoBuildBitCast(V, YoUnsignedType(32));
  V = YoBuildCast(V, YoSignedType(32));
  YoBuildStore(Y, YoBuildBind(V, &I, 1));

  for (int E = 0; E < 9; ++E)
    Data[E] = E * 3 - 11;
  YoBufferRef B[] = {YoCreateBuffer(C, YoSignedType(32), &Size, 1),
                       YoCreateBuffer(C, YoSignedType(32), &Size, 1)};
  CHECK(!YoWriteBuffer(B[0], Data));
  CHECK(!YoLaunchKernel(K, B, 2));
  CHECK(!YoReadBuffer(B[1], Out));
  for (int E = 0; E < 9; ++E)
    CHECK(Out[E] == (Data[E] < 0 ? -Data[E] : Data[E]));

  /* Mistakes return NULL or a value other than 0. */
  K = YoCreateKernel(C);
  X = YoAddArgument(K, YoBoolType(), &Size, 1);
  CHECK(!YoBuildAdd(X, YoCreateAxis(K, Size)));
  CHECK(YoCompileKernel(K));
  CHECK(strstr(YoGetLastError(), "different types"));
}

int main(int Argc, char **Argv) {
  YoContextRef C = YoContextCreate(Argc > 1 ? Argv[1] : "cpu");
  CHECK(C);
  if (C) {
    testProduct(C);
    testBuilders(C);
    YoContextDispose(C);
  }
  CHECK(!YoContextCreate("toaster"));
  return Failures != 0;
}
