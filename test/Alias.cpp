//===- Alias.cpp - Kernels whose arguments are the same memory ------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

enum { SizeN = 5003 };

/// Return the axis I plus X.
static Tensor plus(Tensor I, int64_t X) { return add(I, I.getInt(X)); }

/// x = f (x), which can work in place.
static void inplace() {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeN});
  uint32_t *A = some(I32, SizeN);
  Buffer B = makeBuffer(I32, {SizeN}, A);

  store(X, add(mul(X, X), X.getInt(1)));

  for (int S = 0; S < 3; S++) {
    for (int E = 0; E < SizeN; E++)
      A[E] = A[E] * A[E] + 1;
    if (RUN(K, B))
      EXPECT(B, I32, SizeN, A);
  }
}

/// x[i + TO] = x[i + FROM] for N - 9 indices, which overlap.
static void shift(int64_t From, int64_t To) {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeN}), I = K.createAxis(SizeN - 9);
  int32_t *A = some(I32, SizeN);
  Buffer B = makeBuffer(I32, {SizeN}, A);

  store(X(plus(I, To)), X(plus(I, From)));
  memmove(A + To, A + From, 4 * (SizeN - 9));

  if (!RUN(K, B) || !EXPECT(B, I32, SizeN, A))
    printf("  from %d to %d\n", (int)From, (int)To);
}

static void shifts() {
  shift(1, 0);
  shift(0, 1);
  shift(9, 0);
  shift(0, 9);
  shift(4, 4);
}

/// A row in reverse order, and a square matrix turned in place.
static void turn() {
  enum { SizeM = 70 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeN}), I = K.createAxis(SizeN);
  Tensor Y = K.addArgument(I32, {SizeM, SizeM});
  Tensor P = K.createAxis(SizeM), Q = K.createAxis(SizeM);
  int32_t *A = some(I32, SizeN), *B = some(I32, SizeM * SizeM);
  int32_t *C = allocate(4 * SizeN), *D = allocate(4 * SizeM * SizeM);
  Buffer E = makeBuffer(I32, {SizeN}, A);
  Buffer F = makeBuffer(I32, {SizeM, SizeM}, B);

  store(X(I), X(sub(I.getInt(SizeN - 1), I)));
  store(Y(P, Q), Y(Q, P));
  for (int S = 0; S < SizeN; S++)
    C[S] = A[SizeN - 1 - S];
  for (int S = 0; S < SizeM * SizeM; S++)
    D[S] = B[S % SizeM * SizeM + S / SizeM];

  if (RUN(K, E, F)) {
    EXPECT(E, I32, SizeN, C);
    EXPECT(F, I32, SizeM * SizeM, D);
  }
}

/// Two arguments change places: with whole tensors, and element by element.
static void swap() {
  for (int S = 0; S < 2; S++) {
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(I32, {SizeN});
    Tensor Y = K.addArgument(I32, {SizeN}), I = K.createAxis(SizeN);
    Tensor P = X(I), Q = Y(I);
    int32_t *A = some(I32, SizeN), *B = some(I32, SizeN);
    Buffer C = makeBuffer(I32, {SizeN}, A);
    Buffer D = makeBuffer(I32, {SizeN}, B);

    if (S)
      store(X, bind(Q, {I}));
    else
      store(X(I), Q);
    store(Y(I), P);

    if (RUN(K, C, D)) {
      EXPECT(C, I32, SizeN, B);
      EXPECT(D, I32, SizeN, A);
    }
  }
}

/// Three arguments rotate, and each one changes.
static void rotate() {
  Kernel K = Ctx->createKernel();
  Tensor X[3], V[3], I;
  int32_t *A[3];
  Buffer B[3];

  for (int E = 0; E < 3; E++) {
    X[E] = K.addArgument(I32, {SizeN});
    I = I ? I : K.createAxis(SizeN);
    V[E] = X[E](I);
    A[E] = some(I32, SizeN);
    B[E] = makeBuffer(I32, {SizeN}, A[E]);
  }
  for (int E = 0; E < 3; E++)
    store(X[E](I), bitXor(V[(E + 1) % 3], V[0].getInt(E)));

  if (!RUN(K, B[0], B[1], B[2]))
    return;

  for (int E = 0; E < 3; E++) {
    int32_t *Want = allocate(4 * SizeN);

    for (int S = 0; S < SizeN; S++)
      Want[S] = A[(E + 1) % 3][S] ^ E;
    EXPECT(B[E], I32, SizeN, Want);
  }
}

/// A copy of one argument, before the argument changes, and one after it.
static void copies() {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeN});
  Tensor Y = K.addArgument(I32, {SizeN});
  Tensor Z = K.addArgument(I32, {SizeN});
  int32_t *A = some(I32, SizeN), *B = allocate(4 * SizeN);
  Buffer C = makeBuffer(I32, {SizeN}, A);
  Buffer D = makeBuffer(I32, {SizeN}, nullptr);
  Buffer E = makeBuffer(I32, {SizeN}, nullptr);

  store(Y, X);
  store(X, bitNot(X));
  store(Z, X);
  for (int S = 0; S < SizeN; S++)
    B[S] = ~A[S];

  if (RUN(K, C, D, E)) {
    EXPECT(C, I32, SizeN, B);
    EXPECT(D, I32, SizeN, A);
    EXPECT(E, I32, SizeN, B);
  }
}

/// Elements that are stored one after another into the same argument.
static void sequence() {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {4}), I = K.createAxis(4);
  Tensor P[4], T;
  int32_t A[4] = {10, 20, 30, 40}, B[4] = {40, 40, 33, 33};
  Buffer C = makeBuffer(I32, {4}, A);

  for (int E = 0; E < 4; E++)
    P[E] = I.getInt(E);
  T = X(P[3]);
  store(X(P[3]), X.getInt(33));
  store(X(P[2]), X(P[3]));
  store(X(P[0]), T);
  store(X(P[1]), X(P[0]));

  if (RUN(K, C))
    EXPECT(C, I32, 4, B);
}

/// A buffer that is written must not be another argument too, but two
/// inputs may share one.
static void twice() {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeN});
  Tensor Y = K.addArgument(I32, {SizeN});
  Tensor Z = K.addArgument(I32, {SizeN});
  int32_t *A = some(I32, SizeN), *B = allocate(4 * SizeN);
  Buffer C = makeBuffer(I32, {SizeN}, A);
  Buffer D = makeBuffer(I32, {SizeN}, A);

  store(Z, add(X, Y));
  for (int S = 0; S < SizeN; S++)
    B[S] = (int32_t)(2 * (uint32_t)A[S]);

  CHECK(!K.launch({C, D, C}));
  CHECK(strstr(getLastError(), "stores into buffer 2"));
  CHECK(!K.launch({C, D, D}));
  if (EXPECT(D, I32, SizeN, A) && RUN(K, C, C, D))
    EXPECT(D, I32, SizeN, B);
}

MAIN(TEST(inplace), TEST(shifts), TEST(turn), TEST(swap), TEST(rotate),
     TEST(copies), TEST(sequence), TEST(twice))
