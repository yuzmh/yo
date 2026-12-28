//===- Update.cpp - Updates of elements -----------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

/// Count N numbers of type T into BINS bins.
static void histogram(ElementType T, int64_t N, int64_t Bins) {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(T, {N});
  Tensor Y = K.addArgument(I32, {Bins});
  Tensor I = K.createAxis(N), At = cast(X(I), Index);
  void *A = allocate(bytes(T, N));
  int32_t *Want = allocate(4 * (size_t)Bins);
  Buffer B;

  for (int64_t J = 0; J < Bins; J++)
    Want[J] = (int32_t)J;
  B = makeBuffer(I32, {Bins}, Want);

  update(BinaryOp::Add, Y(At), Y.getInt(1));
  for (int64_t J = 0; J < N; J++) {
    int64_t Bin = between(0, Bins - 1);

    save(A, T, J, Num{(uint64_t)Bin, 0});
    Want[Bin]++;
  }

  if (!RUN(K, makeBuffer(T, {N}, A), B) || !EXPECT(B, I32, Bins, Want))
    printf("  %lld numbers in %lld bins\n", (long long)N, (long long)Bins);
}

static void histograms() {
  histogram(U8, 1, 256);
  histogram(U8, 1000, 256);
  histogram(U8, 1000003, 256);
  histogram(I32, 300000, 1);
  histogram(I32, 300000, 100000);
  histogram(Bool, 100001, 2);
}

/// Enough updates for copies of the result that parts of the device share.
static void many(ElementType T, BinaryOp Op, int64_t N, int64_t Rows,
                 int64_t Bins) {
  Kernel K = Ctx->createKernel();
  Tensor P = K.addArgument(I32, {Rows, N}), Y = K.addArgument(T, {3, Bins});
  Tensor I = K.createAxis(Rows), J = K.createAxis(N), At = P(I, J);
  int32_t *Place = allocate(4 * (size_t)(Rows * N));
  void *Want = allocate(bytes(T, 3 * Bins));

  for (int64_t X = 0; X < 3 * Bins; X++)
    save(Want, T, X, Num{5, 5});
  Buffer B = makeBuffer(T, {3, Bins}, Want);

  // Every seventh place has no update.
  updateIf(Op, ne(At % 7, At.getInt(3)), Y(cast(I % 3, Index), cast(At, Index)),
           cast(At % 16 + cast(J % 4, I32), T));
  for (int64_t X = 0; X < Rows; X++) {
    for (int64_t Z = 0; Z < N; Z++) {
      int32_t Bin = (int32_t)between(0, Bins - 1);
      Place[X * N + Z] = Bin;
      if (Bin % 7 == 3)
        continue;
      int64_t V = Bin % 16 + Z % 4, To = X % 3 * Bins + Bin;
      save(
          Want, T, To,
          computeBinary(Op, T, load(Want, T, To), Num{(uint64_t)V, (double)V}));
    }
  }

  if (!RUN(K, makeBuffer(I32, {Rows, N}, Place), B) ||
      !EXPECT(B, T, 3 * Bins, Want))
    printf("  operation %d on type 0x%x\n", int(Op), T.getRaw());
}

static void shared() {
  for (ElementType T : {I32, U32, I64, F32, F64}) {
    many(T, BinaryOp::Add, 100003, 5, 11);
    many(T, BinaryOp::Max, 65536, 8, 600);
    many(T, BinaryOp::Min, 77777, 6, 50);
  }
  many(U32, BinaryOp::Xor, 99999, 7, 40);
  many(I32, BinaryOp::Add, 1 << 20, 1, 300);
}

/// All operations and types, with a value for each index.
static void kind(BinaryOp Op, ElementType T, int64_t N) {
  enum { BINS = 17 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(T, {N}), Y = K.addArgument(T, {BINS});
  Tensor P = K.addArgument(U8, {N}), I = K.createAxis(N);
  void *A = some(T, N), *Want = some(T, BINS);
  uint8_t *Place = allocate((size_t)N);
  Buffer B = makeBuffer(T, {BINS}, Want);

  update(Op, Y(cast(P(I), Index)), X(I));
  for (int64_t J = 0; J < N; J++) {
    Num Old, V = load(A, T, J);

    // Products of floats need few digits.
    if (Op == BinaryOp::Mul) {
      V.F = between(0, 1) ? 1 : between(0, 1) ? -2 : 0.5;
      save(A, T, J, V);
    }
    Place[J] = (uint8_t)between(0, BINS - 1);
    Old = load(Want, T, Place[J]);
    save(Want, T, Place[J], computeBinary(Op, T, Old, V));
  }

  if (!RUN(K, makeBuffer(T, {N}, A), B, makeBuffer(U8, {N}, Place)) ||
      !NEAR(B, T, BINS, Want, isReal(T) ? 1e-300 : 0))
    printf("  operation %d with %lld elements of type 0x%x\n", int(Op),
           (long long)N, T.getRaw());
}

static void kinds() {
  static const ElementType Types[] = {
      Bool, getUnsigned(4), I8, U8, I16, I32, U32, U64, F16, F32, F64};

  for (int Number = int(BinaryOp::Add); Number <= int(BinaryOp::Xor);
       Number++) {
    BinaryOp Op = BinaryOp(Number);

    for (size_t I = 0; I < std::size(Types); I++) {
      if (!isReal(Types[I]) || Op < BinaryOp::And)
        kind(Op, Types[I], 100);
    }
  }
}

/// Enough for several threads.
static void large() {
  static const ElementType Types[] = {getUnsigned(4), I16, I64, F64};

  for (size_t I = 0; I < std::size(Types); I++) {
    kind(BinaryOp::Add, Types[I], 200001);
    kind(BinaryOp::Max, Types[I], 200001);
  }
}

/// Each index has a place of its own, or all have the same one.
static void plain() {
  enum { SizeM = 13, SizeN = 40 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, {SizeM, SizeN});
  Tensor Y = K.addArgument(F32, {SizeM, SizeN});
  Tensor Z = K.addArgument(F32, {SizeM});
  Tensor W = K.addArgument(F32, {});
  Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN), V = X(I, J);
  float (*A)[SizeN] = some(F32, SizeM * SizeN),
        (*B)[SizeN] = some(F32, SizeM * SizeN);
  float *C = some(F32, SizeM), D = 3;
  Buffer E[4] = {makeBuffer(F32, {SizeM, SizeN}, A),
                 makeBuffer(F32, {SizeM, SizeN}, B),
                 makeBuffer(F32, {SizeM}, C), makeBuffer(F32, {}, &D)};

  update(BinaryOp::Mul, Y(I, J), V);
  update(BinaryOp::Add, Z(I), V);
  update(BinaryOp::Add, W, V);

  for (int P = 0; P < SizeM * SizeN; P++) {
    B[P / SizeN][P % SizeN] *= A[P / SizeN][P % SizeN];
    C[P / SizeN] += A[P / SizeN][P % SizeN];
    D += A[P / SizeN][P % SizeN];
  }

  if (RUN(K, E[0], E[1], E[2], E[3])) {
    NEAR(E[1], F32, SizeM * SizeN, B, 1e-300);
    NEAR(E[2], F32, SizeM, C, 1e-300);
    NEAR(E[3], F32, 1, &D, 1e-300);
  }
}

/// Positions from two axes, as in a transposed convolution.
static void overlap() {
  enum { SizeM = 90, SizeN = 5 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeM});
  Tensor F = K.addArgument(I32, {SizeN});
  Tensor Y = K.addArgument(I32, {SizeM + SizeN - 1});
  Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN);
  uint32_t *A = some(I32, SizeM), *B = some(I32, SizeN),
           C[SizeM + SizeN - 1] = {0};
  Buffer D = makeBuffer(I32, {SizeM + SizeN - 1}, nullptr);

  store(Y, Y.getInt(0));
  update(BinaryOp::Add, Y(add(I, J)), mul(X(I), F(J)));
  for (int P = 0; P < SizeM * SizeN; P++)
    C[P / SizeN + P % SizeN] += A[P / SizeN] * B[P % SizeN];

  if (RUN(K, makeBuffer(I32, {SizeM}, A), makeBuffer(I32, {SizeN}, B), D))
    EXPECT(D, I32, SizeM + SizeN - 1, C);
}

/// Without an operation, one of the values stays.
static void collide() {
  enum { SizeN = 1000, BINS = 7 };
  Kernel K = Ctx->createKernel();
  Tensor Y = K.addArgument(I32, {BINS + 1}), I = K.createAxis(SizeN);
  int32_t Have[BINS + 1] = {0};
  Buffer B = makeBuffer(I32, {BINS + 1}, Have);

  store(Y(rem(I, I.getInt(BINS))), add(cast(I, I32), Y.getInt(BINS)));
  if (!RUN(K, B))
    return;

  CHECK(B.read(Have));
  CHECK(Have[BINS] == 0);
  for (int J = 0; J < BINS; J++)
    CHECK(Have[J] >= BINS && Have[J] < SizeN + BINS && Have[J] % BINS == J);
}

/// An update that reads what it changes sees only old elements.
static void readOld() {
  enum { SizeN = 64 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeN}), I = K.createAxis(SizeN);
  Tensor Half = div(I, I.getInt(2));
  uint32_t *A = some(I32, SizeN), B[SizeN];
  Buffer C = makeBuffer(I32, {SizeN}, A);

  update(BinaryOp::Add, X(Half), X(I));
  memcpy(B, A, sizeof B);
  for (int E = 0; E < SizeN; E++)
    B[E / 2] += A[E];

  if (RUN(K, C))
    EXPECT(C, I32, SizeN, B);
}

/// Types between the powers of two wrap around at their own width.
static void narrow() {
  static const ElementType Types[] = {getSigned(3),  getUnsigned(3),
                                      getSigned(12), getUnsigned(12),
                                      getSigned(17), getUnsigned(33)};
  enum { SizeN = 41 };

  for (size_t E = 0; E < std::size(Types); E++) {
    ElementType T = Types[E];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(T, {SizeN}), Y = K.addArgument(T, {SizeN});
    Tensor I = K.createAxis(SizeN), At = X(rem(I, I.getInt(SizeN)));
    void *A = some(T, SizeN), *B = some(T, SizeN);
    Buffer C = makeBuffer(T, {SizeN}, A);

    update(BinaryOp::Add, At, Y(I));
    update(BinaryOp::Min, At, X.getInt(1));
    for (int64_t J = 0; J < SizeN; J++) {
      Num V = computeBinary(BinaryOp::Add, T, load(A, T, J), load(B, T, J));

      save(A, T, J, computeBinary(BinaryOp::Min, T, V, Num{1, 1}));
    }

    if (!RUN(K, C, makeBuffer(T, {SizeN}, B)) || !EXPECT(C, T, SizeN, A))
      printf("  type 0x%x\n", T.getRaw());
  }
}

/// A part of one tensor fills another, which an update changes after that.
static void partCopy() {
  enum { SizeN = 9 };
  Kernel K = Ctx->createKernel();
  Tensor A = K.addArgument(I32, {2 * SizeN});
  Tensor X = K.addArgument(I32, {SizeN}), I = K.createAxis(SizeN);
  int32_t *B = some(I32, 2 * SizeN), C[SizeN];
  Buffer D = makeBuffer(I32, {SizeN}, nullptr);

  store(X(I), A(add(I, I.getInt(4))));
  update(BinaryOp::Max, X(div(I, I.getInt(2))), X.getInt(0));

  for (int E = 0; E < SizeN; E++)
    C[E] = E <= (SizeN - 1) / 2 && B[E + 4] < 0 ? 0 : B[E + 4];
  if (RUN(K, makeBuffer(I32, {2 * SizeN}, B), D))
    EXPECT(D, I32, SizeN, C);
}

MAIN(TEST(histograms), TEST(shared), TEST(kinds), TEST(large), TEST(plain),
     TEST(overlap), TEST(collide), TEST(readOld), TEST(narrow), TEST(partCopy))
