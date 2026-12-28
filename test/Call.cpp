//===- Call.cpp - Functions that kernels call -----------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

/// Return a definition of a b + c on scalars of type T.
static Function makeFMA(ElementType T) {
  Function D = Ctx->createFunction();
  Tensor A = D.addArgument(T, {}), B = D.addArgument(T, {});
  Tensor C = D.addArgument(T, {});

  D.setResult(add(mul(A, B), C));

  return D;
}

/// Return a definition of the product of an M x K and a K x N matrix.
static Function makeMul(int64_t M, int64_t K, int64_t N) {
  Function D = Ctx->createFunction();
  Tensor A = D.addArgument(F32, {M, K});
  Tensor B = D.addArgument(F32, {K, N});
  Tensor I = D.createAxis(M), J = D.createAxis(N), L = D.createAxis(K);
  Tensor V = reduce(BinaryOp::Add, mul(A(I, L), B(L, J)), {L});

  D.setResult(bind(V, {I, J}));

  return D;
}

static void multiply(int M, int K, int N, const float *A, const float *B,
                     float *C) {
  for (int E = 0; E < M * N; E++) {
    C[E] = 0;
    for (int L = 0; L < K; L++)
      C[E] += A[E / N * K + L] * B[L * N + E % N];
  }
}

/// Scalars that depend on axes are arguments.
static void scalars() {
  enum { SizeN = 45 };
  Function Fma = makeFMA(F32);
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, {SizeN});
  Tensor Y = K.addArgument(F32, {SizeN});
  Tensor I = K.createAxis(SizeN), V = X(I);
  float *A = some(F32, SizeN), B[SizeN];
  Buffer C = makeBuffer(F32, {SizeN}, nullptr);

  // ((x + 2) x - 3) x + i
  V = Fma(X.getInt(1), V, X.getInt(2));
  V = Fma(V, X(I), X.getFloat(-3));
  V = Fma(V, X(I), cast(I, F32));
  store(Y(I), V);
  for (int E = 0; E < SizeN; E++)
    B[E] = ((A[E] + 2) * A[E] - 3) * A[E] + (float)E;

  if (RUN(K, makeBuffer(F32, {SizeN}, A), C))
    NEAR(C, F32, SizeN, B, 1e-300);
}

/// A definition with tensors, called several times with its own results.
static void tensors() {
  enum { SizeN = 21 };
  Function Mul = makeMul(SizeN, SizeN, SizeN);
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, {SizeN, SizeN});
  Tensor Y = K.addArgument(F32, {SizeN, SizeN}), Two = Mul(X, X);
  float *A = some(F32, SizeN * SizeN), B[SizeN * SizeN], C[SizeN * SizeN];
  Buffer Out = makeBuffer(F32, {SizeN, SizeN}, nullptr);

  store(Y, add(Mul(Two, X), Two));
  multiply(SizeN, SizeN, SizeN, A, A, B);
  multiply(SizeN, SizeN, SizeN, B, A, C);
  for (int E = 0; E < SizeN * SizeN; E++)
    C[E] += B[E];

  if (RUN(K, makeBuffer(F32, {SizeN, SizeN}, A), Out))
    NEAR(Out, F32, SizeN * SizeN, C, 1e-300);
}

/// c = max (a b / 2 + 1, 0) for an M x N matrix A and a square matrix B.
static void relu(int M, int N, const float *A, const float *B, float *C) {
  multiply(M, N, N, A, B, C);
  for (int E = 0; E < M * N; E++)
    C[E] = C[E] / 2 + 1 > 0 ? C[E] / 2 + 1 : 0;
}

/// A network: a definition that calls two others, in one kernel twice.
static void nested() {
  enum { SizeB = 9, SizeM = 24, SizeN = 24 };
  Function Mul = makeMul(SizeB, SizeM, SizeN), Fma = makeFMA(F32),
           Layer = Ctx->createFunction();
  Tensor X = Layer.addArgument(F32, {SizeB, SizeM});
  Tensor W = Layer.addArgument(F32, {SizeM, SizeN});
  Tensor I = Layer.createAxis(SizeB), J = Layer.createAxis(SizeN), V, Y, Z;
  Kernel K = Ctx->createKernel();
  float *A = some(F32, SizeB * SizeM), *B = some(F32, SizeM * SizeN),
        C[SizeB * SizeN];
  float D[SizeB * SizeN];
  Buffer Out = makeBuffer(F32, {SizeB, SizeN}, nullptr);

  V = Mul(X, W)(I, J);
  V = Fma(V, V.getFloat(0.5), V.getInt(1));
  Layer.setResult(bind(max(V, V.getInt(0)), {I, J}));

  Y = K.addArgument(F32, {SizeB, SizeM});
  Z = K.addArgument(F32, {SizeM, SizeN});
  V = K.addArgument(F32, {SizeB, SizeN});
  store(V, Layer(Layer(Y, Z), Z));

  relu(SizeB, SizeM, A, B, C);
  relu(SizeB, SizeN, C, B, D);

  if (RUN(K, makeBuffer(F32, {SizeB, SizeM}, A),
          makeBuffer(F32, {SizeM, SizeN}, B), Out))
    NEAR(Out, F32, SizeB * SizeN, D, 1e-300);
}

/// A definition without axes in its arguments, whose axes meet those of the
/// caller: each call sums a table of its own.
static void capture() {
  enum { SizeN = 30, SizeM = 8 };
  Function D = Ctx->createFunction();
  Tensor X = D.addArgument(SI32, {}), L = D.createAxis(SizeM);
  Kernel K = Ctx->createKernel();
  Tensor Y = K.addArgument(SI32, {SizeN}), I = K.createAxis(SizeN);
  Tensor N = cast(I, SI32);
  int32_t Want[SizeN];
  Buffer B = makeBuffer(SI32, {SizeN}, nullptr);

  // The sum of x^2 + l is 8 x^2 + 28.
  D.setResult(reduce(BinaryOp::Add, add(mul(X, X), cast(L, SI32)), {L}));
  store(Y(I), D(add(D(N), N)));
  for (int E = 0; E < SizeN; E++) {
    int32_t V = 8 * E * E + 28 + E;

    Want[E] = 8 * V * V + 28;
  }

  if (RUN(K, B))
    EXPECT(B, SI32, SizeN, Want);
}

/// A deep chain of definitions, each of which calls the one before twice.
static void deep() {
  enum { SizeN = 10 };
  Function Before = Ctx->createFunction();
  Tensor X = Before.addArgument(UI32, {SizeN});
  Kernel K = Ctx->createKernel();
  uint32_t *A = some(UI32, SizeN), B[SizeN];
  Buffer C;

  Before.setResult(add(X, X.getInt(1)));
  for (int S = 0; S < 6; S++) {
    Function D = Ctx->createFunction();

    X = D.addArgument(UI32, {SizeN});
    D.setResult(Before(Before(X)));
    Before = D;
  }

  for (int E = 0; E < SizeN; E++)
    B[E] = A[E] + 64;
  X = K.addArgument(UI32, {SizeN});
  store(X, Before(X));
  C = makeBuffer(UI32, {SizeN}, A);

  if (RUN(K, C))
    EXPECT(C, UI32, SizeN, B);
}

/// A definition in two kernels, in a loop, and with a constant inside.
static void shared() {
  static const float Table[4] = {1, -2, 3, 4};
  Function D = Ctx->createFunction();
  Tensor X = D.addArgument(F32, {4}), Y;

  D.setResult(add(X, D.createConstant(F32, {4}, Table)));

  for (int S = 1; S < 3; S++) {
    Kernel K = Ctx->createKernel();
    float A[4] = {5, 6, 7, 8}, B[4];
    Buffer C = makeBuffer(F32, {4}, A);

    Y = K.addArgument(F32, {4});
    CHECK(K.beginLoop(3 * S));
    store(Y, D(Y));
    K.endLoop();
    for (int E = 0; E < 4; E++)
      B[E] = A[E] + 3 * (float)S * Table[E];

    if (RUN(K, C))
      EXPECT(C, F32, 4, B);
  }
}

MAIN(TEST(scalars), TEST(tensors), TEST(nested), TEST(capture), TEST(deep),
     TEST(shared))
