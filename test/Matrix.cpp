//===- Matrix.cpp - Matrix products ---------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

/// A product of an M x K and a K x N matrix, or of BATCH of them.
struct Shape {
  int64_t Batch, M, K, N;
  bool TurnA, TurnB;
};

/// Return the matrix X, whose rows I and columns J may be swapped by TURN.
static Tensor at(Tensor X, Tensor B, Tensor I, Tensor J, bool Turn) {
  return Turn ? X(B, J, I) : X(B, I, J);
}

static Tensor makeArgument(Kernel K, ElementType T, int64_t B, int64_t M,
                           int64_t N, bool Turn) {
  return Turn ? K.addArgument(T, {B, N, M}) : K.addArgument(T, {B, M, N});
}

/// Return the M x N matrix number C of X without a turn.
static Num *straight(ElementType T, const void *X, int64_t C, int64_t M,
                     int64_t N, bool Turn) {
  Num *Y = allocate(sizeof *Y * (size_t)(M * N));

  for (int64_t E = 0; E < M * N; E++)
    Y[E] = load(X, T, C * M * N + (Turn ? E % N * M + E / N : E));

  return Y;
}

/// Compute the product WANT of A and B in the type TO. Integers wrap
/// around.
static void reference(const Shape *S, ElementType T, ElementType To,
                      const void *A, const void *B, void *Want) {
  for (int64_t C = 0; C < S->Batch; C++) {
    Num *X = straight(T, A, C, S->M, S->K, S->TurnA);
    Num *Y = straight(T, B, C, S->K, S->N, S->TurnB);

    for (int64_t E = 0; E < S->M * S->N; E++) {
      const Num *P = X + E / S->N * S->K, *Q = Y + E % S->N;
      double Sum = 0;
      uint64_t Bits = 0;

      for (int64_t K = 0; K < S->K && isReal(T); K++)
        Sum += (double)P[K].F * (double)Q[K * S->N].F;
      for (int64_t K = 0; K < S->K && !isReal(T); K++)
        Bits += P[K].I * Q[K * S->N].I;
      save(Want, To, C * S->M * S->N + E, Num{wrap(To, Bits), Sum});
    }
  }
}

/// Multiply matrices of type T, with the sum in the type TO.
static void multiply(Shape S, ElementType T, ElementType To) {
  int64_t Na = S.Batch * S.M * S.K, Nb = S.Batch * S.K * S.N;
  int64_t Nc = S.Batch * S.M * S.N;
  Kernel K = Ctx->createKernel();
  Tensor X = makeArgument(K, T, S.Batch, S.M, S.K, S.TurnA);
  Tensor Y = makeArgument(K, T, S.Batch, S.K, S.N, S.TurnB);
  Tensor Z = K.addArgument(To, {S.Batch, S.M, S.N});
  Tensor B = K.createAxis(S.Batch), I = K.createAxis(S.M);
  Tensor J = K.createAxis(S.N), L = K.createAxis(S.K);
  Tensor P = cast(at(X, B, I, L, S.TurnA), To);
  Tensor Q = cast(at(Y, B, L, J, S.TurnB), To);
  void *Da = some(T, Na), *Db = some(T, Nb), *Want = allocate(bytes(To, Nc));
  const int64_t Sa[3] = {S.Batch, X.getDimSize(1), X.getDimSize(2)};
  const int64_t Sb[3] = {S.Batch, Y.getDimSize(1), Y.getDimSize(2)};
  Buffer C[3] = {makeBuffer(T, Sa, Da), makeBuffer(T, Sb, Db),
                 makeBuffer(To, {S.Batch, S.M, S.N}, nullptr)};

  store(Z(B, I, J), reduce(BinaryOp::Add, mul(P, Q), {L}));
  reference(&S, T, To, Da, Db, Want);

  if (!RUN(K, C[0], C[1], C[2]) || !NEAR(C[2], To, Nc, Want, 1e-300))
    printf("  %lld times %lld x %lld x %lld, turned %d %d, 0x%x to 0x%x\n",
           (long long)S.Batch, (long long)S.M, (long long)S.K, (long long)S.N,
           S.TurnA, S.TurnB, T.getAsOpaqueValue(), To.getAsOpaqueValue());
  for (int E = 0; E < 3; E++)
    C[E].release();
}

static void squares() {
  for (int64_t N = 1; N <= 20; N++)
    multiply(Shape{1, N, N, N, false, false}, F32, F32);
  multiply(Shape{1, 31, 31, 31, false, false}, F32, F32);
  multiply(Shape{1, 64, 64, 64, false, false}, F32, F32);
  multiply(Shape{1, 100, 100, 100, false, false}, F32, F32);
}

static void oblong() {
  static const Shape Shapes[] = {
      {1, 257, 129, 77, false, false}, {1, 1, 100, 1, false, false},
      {1, 1, 33, 65, false, false},    {1, 65, 33, 1, false, false},
      {1, 40, 1, 40, false, false},    {1, 3, 500, 7, false, false},
      {1, 6, 9, 300, false, false},    {1, 300, 9, 6, false, false}};

  for (size_t I = 0; I < std::size(Shapes); I++)
    multiply(Shapes[I], F32, F32);
}

/// Large enough for all levels of the cache, and for threads.
static void large() {
  multiply(Shape{1, 390, 410, 371, false, false}, F32, F32);
}

static void turned() {
  for (int I = 1; I < 4; I++) {
    multiply(Shape{1, 9, 13, 21, (I & 1) != 0, (I & 2) != 0}, F32, F32);
    multiply(Shape{1, 70, 90, 50, (I & 1) != 0, (I & 2) != 0}, F32, F32);
  }
}

static void batches() {
  multiply(Shape{5, 7, 11, 13, false, false}, F32, F32);
  multiply(Shape{3, 50, 60, 70, false, true}, F32, F32);
  multiply(Shape{200, 4, 4, 4, false, false}, F32, F32);
}

static void types() {
  static const ElementType Pairs[][2] = {{F64, F64},   {UI8, SI32}, {SI8, SI32},
                                         {SI32, SI32}, {F16, F32},  {BF16, F32},
                                         {F16, F16},   {SI16, SI64}};

  for (size_t I = 0; I < std::size(Pairs); I++) {
    multiply(Shape{1, 5, 6, 7, false, false}, Pairs[I][0], Pairs[I][1]);
    multiply(Shape{1, 45, 38, 51, false, false}, Pairs[I][0], Pairs[I][1]);
  }
}

/// z = max (a b + bias, 0) + z, with a view of a larger matrix as a.
static void joined() {
  enum { SizeM = 37, SizeK = 24, SizeN = 53 };
  Kernel K = Ctx->createKernel();
  Tensor A = K.addArgument(F32, {SizeM + 2, SizeK + 3});
  Tensor B = K.addArgument(F32, {SizeK, SizeN});
  Tensor Bias = K.addArgument(F32, {SizeN});
  Tensor Z = K.addArgument(F32, {SizeM, SizeN});
  Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN),
         L = K.createAxis(SizeK);
  Tensor Part = A(add(I, I.getInt(2)), add(L, L.getInt(1)));
  Tensor Sum = reduce(BinaryOp::Add, mul(Part, B(L, J)), {L});
  float (*X)[SizeK + 3] = some(F32, (SizeM + 2) * (SizeK + 3));
  float (*Y)[SizeN] = some(F32, SizeK * SizeN), *W = some(F32, SizeN);
  float (*C)[SizeN] = some(F32, SizeM * SizeN);
  Buffer Out = makeBuffer(F32, {SizeM, SizeN}, C);

  Sum = max(add(Sum, Bias(J)), Sum.getInt(0));
  store(Z(I, J), add(Sum, Z(I, J)));

  for (int E = 0; E < SizeM * SizeN; E++) {
    float S = W[E % SizeN];

    for (int P = 0; P < SizeK; P++)
      S += X[E / SizeN + 2][P + 1] * Y[P][E % SizeN];
    C[E / SizeN][E % SizeN] += S > 0 ? S : 0;
  }

  if (RUN(K, makeBuffer(F32, {SizeM + 2, SizeK + 3}, X),
          makeBuffer(F32, {SizeK, SizeN}, Y), makeBuffer(F32, {SizeN}, W), Out))
    NEAR(Out, F32, SizeM * SizeN, C, 1e-300);
}

/// a b c, with the first product only inside of the kernel, and a square,
/// whose operands are the same memory.
static void chain() {
  enum { SizeN = 34 };
  Kernel K = Ctx->createKernel();
  Tensor A = K.addArgument(F64, {SizeN, SizeN});
  Tensor Z = K.addArgument(F64, {SizeN, SizeN});
  Tensor I = K.createAxis(SizeN), J = K.createAxis(SizeN),
         L = K.createAxis(SizeN);
  Tensor Two = bind(reduce(BinaryOp::Add, mul(A(I, L), A(L, J)), {L}), {I, J});
  Shape S = {1, SizeN, SizeN, SizeN, false, false};
  void *X = some(F64, SizeN * SizeN), *Y = allocate(8 * SizeN * SizeN),
       *W = allocate(8 * SizeN * SizeN);
  Buffer Out = makeBuffer(F64, {SizeN, SizeN}, nullptr);

  store(Z(I, J), reduce(BinaryOp::Add, mul(Two(I, L), A(L, J)), {L}));
  reference(&S, F64, F64, X, X, Y);
  reference(&S, F64, F64, Y, X, W);

  if (RUN(K, makeBuffer(F64, {SizeN, SizeN}, X), Out))
    NEAR(Out, F64, SizeN * SizeN, W, 1e-300);
}

/// A matrix and a vector.
static void vector() {
  enum { SizeM = 129, SizeN = 67 };
  Kernel K = Ctx->createKernel();
  Tensor A = K.addArgument(F32, {SizeM, SizeN});
  Tensor X = K.addArgument(F32, {SizeN});
  Tensor Y = K.addArgument(F32, {SizeM});
  Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN);
  float (*P)[SizeN] = some(F32, SizeM * SizeN), *Q = some(F32, SizeN),
        Want[SizeM] = {0};
  Buffer Out = makeBuffer(F32, {SizeM}, nullptr);

  store(Y(I), reduce(BinaryOp::Add, mul(A(I, J), X(J)), {J}));
  for (int E = 0; E < SizeM * SizeN; E++)
    Want[E / SizeN] += P[E / SizeN][E % SizeN] * Q[E % SizeN];

  if (RUN(K, makeBuffer(F32, {SizeM, SizeN}, P), makeBuffer(F32, {SizeN}, Q),
          Out))
    NEAR(Out, F32, SizeM, Want, 1e-300);
}

MAIN(TEST(squares), TEST(oblong), TEST(large), TEST(turned), TEST(batches),
     TEST(types), TEST(joined), TEST(chain), TEST(vector))
