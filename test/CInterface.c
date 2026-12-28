/*===-- CInterface.c - The C interface ----------------------------*- C -*-===*\
|*                                                                            *|
|* Part of the Yo project, under the MIT License.                             *|
|* SPDX-License-Identifier: MIT                                               *|
|*                                                                            *|
|*===----------------------------------------------------------------------===*|
|*                                                                            *|
|* The other tests use the C++ interface, which this one only wraps. So this  *|
|* calls each function at least once, from C.                                 *|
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
             YoGetLastError());                                                \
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

  YoTensorRef Product = YoBuildMul(YoBuildAt(A, At, 2), YoBuildAt(X, &J, 1));
  Product = YoBuildCall(Twice, &Product, 1);
  Product = YoBuildFMA(Product, YoBuildAt(One, &J, 1), YoConstInt(Product, 0));
  YoBuildStore(V, YoConstInt(V, 1));
  CHECK(YoBeginLoop(K, 2));
  YoTensorRef Place = YoBuildAt(V, &I, 1);
  YoBuildUpdate(YoAdd, Place, YoBuildReduce(YoAdd, Product, &J, 1));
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

  /* A kernel does not get the mistakes of another one. */
  K = YoCreateKernel(C);
  X = YoAddArgument(K, YoSignedType(32), &Size, 1);
  YoBuildStore(X, NULL);
  CHECK(YoCompileKernel(K));
  CHECK(strstr(YoGetLastError(), "needs a place and a value"));
  K = YoCreateKernel(C);
  X = YoAddArgument(K, YoSignedType(32), &Size, 1);
  YoBuildUpdate(YoAdd, X, YoConstInt(X, 1));
  CHECK(YoCompileKernel(K));
  CHECK(strstr(YoGetLastError(), "an element of memory"));
}

/* The same product with lists, on parts of buffers, and from a saved kernel. */
static void testDevice(const char *Name, YoContextRef Other) {
  enum { M = 16, N = 32 };
  YoContextOptions Options = {0};
  Options.NumThreads = 2;
  Options.NoDiskCache = 1;
  YoContextRef C = YoContextCreateWithOptions(Name, &Options);
  CHECK(C);
  if (!C)
    return;

  YoDeviceInfo Info;
  YoContextGetDevice(C, &Info);
  CHECK(Info.Chip[0] && Info.NumCores && Info.VectorBits && Info.MemoryBytes);
  CHECK(YoGetNumDevices("cpu") == 1);
  CHECK(Info.IsGPU == (YoContextGetNativeQueue(C) != NULL));
  CHECK(YoContextSupportsType(C, YoF32Type()));
  CHECK(!YoContextSupportsType(C, YoF128Type()));
  CHECK(YoGetTypeKind(YoSignedType(17)) == YoSignedTypeKind);
  CHECK(YoGetTypeWidth(YoSignedType(17)) == 17);

  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YO_ARGUMENT(K, YoF32Type(), M, N);
  YoTensorRef Y = YO_ARGUMENT(K, YoF32Type(), M);
  YoTensorRef V = YO_VARIABLE(K, YoF32Type(), M);
  YoTensorRef I = YoCreateAxis(K, M), J = YoCreateAxis(K, N);
  YoTensorRef Sum = YO_SUM(YO_AT(A, I, J), J);
  Sum = YoBuildClamp(Sum, YoCreateInt(K, YoF32Type(), 0),
                     YoCreateReal(K, YoF32Type(), 1e6));
  YoBuildStore(V, YO_BIND(Sum, I));
  YoTensorRef Most = YO_REDUCE(YoMax, YO_AT(V, I), I);
  YoBuildStore(Y, YoBuildSelect(YoBuildGe(V, Most), YoBuildNeg(V), V));

  CHECK(YoGetNumArguments(K) == 2 && !YoGetArgument(K, 2));
  CHECK(YoGetNumElements(YoGetArgument(K, 0)) == M * N);
  CHECK(!YoGetFunctionName(K)[0]);
  YoSetFunctionName(K, "rows");
  CHECK(!strcmp(YoGetFunctionName(K), "rows"));
  char *TypeName = YoPrintTypeToString(YoU16Type());
  CHECK(TypeName && !strcmp(TypeName, "ui16"));
  YoDisposeMemory(TypeName);
  CHECK(YoI32Type() == YoSignedType(32) && YoU8Type() == YoUnsignedType(8));

  char *Text = YoPrintFunctionToString(K);
  CHECK(Text && strstr(Text, "yo."));
  YoDisposeMemory(Text);

  size_t Size = 0;
  CHECK(!YoGetNumSteps(K));
  void *Bytes = YoSaveKernel(K, &Size);
  CHECK(Bytes && Size && YoGetNumSteps(K) && YoGetTempSize(K));
  K = YoLoadKernel(Other, Bytes, Size);
  CHECK(K && !YoLoadKernel(Other, Bytes, Size - 1));
  YoDisposeMemory(Bytes);

  /* The matrix is the second half of a buffer. */
  float Data[M][N], Out[M];
  for (int E = 0; E < M * N; ++E)
    Data[E / N][E % N] = (float)(E / N);
  YoBufferRef All = YO_BUFFER(Other, YoF32Type(), 2 * M, N);
  YoBufferRef Half = YoSliceBuffer(All, M, M);
  YoBufferRef B = YO_BUFFER(Other, YoF32Type(), M);
  CHECK(YoGetBufferType(All) == YoF32Type() && YoGetBufferRank(All) == 2);
  CHECK(YoGetBufferDim(Half, 0) == M);
  CHECK(YoGetBufferNumElements(Half) == M * N);
  CHECK(!YoFillBuffer(All, 0));
  CHECK(!YoWriteBufferPart(All, Data, 0, sizeof(Data)));
  CHECK(!YoCopyBuffer(All, sizeof(Data), All, 0, sizeof(Data)));
  CHECK(!YO_LAUNCH(K, Half, B));
  CHECK(!YoReadBufferPart(B, Out, 0, sizeof(Out)));
  for (int E = 0; E < M; ++E)
    CHECK(Out[E] == (float)(E == M - 1 ? -E * N : E * N));
  CHECK(YoContextIsIdle(Other));

  void *Memory = YoGetBufferDevicePointer(All);
  YoBufferRef Same = YoWrapMemory(Other, YoF32Type(), NULL, 0, Memory);
  CHECK(Same && YoGetBufferDevicePointer(Same) == Memory);
  YoDisposeBuffer(Same);
  YoDisposeBuffer(Half);
  YoDisposeBuffer(All);
  YoContextTrim(Other);
  YoContextDispose(C);
}

/** One kernel for any length: it doubles all small numbers until the first is
    at least 100, and counts the others in the end. */
static void testDynamic(YoContextRef C) {
  YoFunctionRef K = YoCreateKernel(C);
  int64_t N = YoCreateDynamicSize(K);
  CHECK(YoIsDynamicSize(N) && YoIsDynamicSize(N - 2) && !YoIsDynamicSize(7));

  YoTensorRef X = YO_ARGUMENT(K, YoI32Type(), N);
  YoTensorRef Count = YoAddArgument(K, YoI32Type(), NULL, 0);
  YoTensorRef I = YoCreateAxis(K, N);
  YoTensorRef Zero = YoCreateInt(K, YoIndexType(), 0);
  YoTensorRef Most = YoCreateInt(K, YoI32Type(), 100);
  YoBeginWhile(K, YoBuildLt(YO_AT(X, Zero), Most), 1000);
  YoBuildStoreIf(YoBuildLt(YO_AT(X, I), Most), YO_AT(X, I),
                 YoBuildAdd(YO_AT(X, I), YO_AT(X, I)));
  YoEndLoop(K);

  YoBeginIf(K, YoBuildGe(YO_AT(X, Zero), Most));
  YoBuildStore(Count, YoBuildCast(YoGetSizeValue(K, N), YoI32Type()));
  YoBuildUpdateIf(YoAdd, YoBuildGe(YO_AT(X, I), Most), Count,
                  YoCreateInt(K, YoI32Type(), -1));
  YoBeginElse(K);
  YoBuildStore(Count, YoCreateInt(K, YoI32Type(), -1));
  YoEndIf(K);

  YoBufferRef B = YoCreateBuffer(C, YoI32Type(), NULL, 0);
  for (int Size = 1; Size < 3000; Size = Size * 3 + 1) {
    int32_t Data[3000], Out = 0, Want = 0;
    for (int E = 0; E < Size; ++E)
      Data[E] = E % 7 == 3 ? -1 : E % 7 + 3;
    YoBufferRef A = YO_BUFFER(C, YoI32Type(), Size);
    CHECK(!YoWriteBuffer(A, Data) && !YO_LAUNCH(K, A, B));
    CHECK(!YoReadBuffer(A, Data) && !YoReadBuffer(B, &Out));
    for (int E = 0; E < Size; ++E)
      Want += Data[E] < 100;
    CHECK(Data[0] == 192 && Out == Want && (Size < 4 || Data[3] < 0));
    YoDisposeBuffer(A);
  }
  YoDisposeBuffer(B);
}

int main(int Argc, char **Argv) {
  const char *Name = Argc > 1 ? Argv[1] : "cpu";
  YoContextRef C = YoContextCreate(Name);
  CHECK(C);
  if (C) {
    testProduct(C);
    testBuilders(C);
    testDynamic(C);
    testDevice(Name, C);
    YoContextDispose(C);
  }
  CHECK(!YoContextCreate("toaster"));
  return Failures != 0;
}
