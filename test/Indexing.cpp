//===- Indexing.cpp - Positions, broadcasts and views ---------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

/// Return the axis I plus X.
static Tensor plus(Tensor I, int64_t X) { return add(I, I.getInt(X)); }

/// Transpose matrices of type T.
static void transpose(ElementType T, int64_t M, int64_t N) {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(T, {M, N}), Y = K.addArgument(T, {N, M});
  Tensor I = K.createAxis(M), J = K.createAxis(N);
  void *A = some(T, M * N), *Want = allocate(bytes(T, M * N));
  Buffer B = makeBuffer(T, {N, M}, nullptr);

  store(Y(J, I), X(I, J));
  for (int64_t P = 0; P < M * N; P++)
    save(Want, T, P % N * M + P / N, load(A, T, P));

  if (!RUN(K, makeBuffer(T, {M, N}, A), B) || !EXPECT(B, T, M * N, Want))
    printf("  %lld x %lld of type 0x%x\n", (long long)M, (long long)N,
           T.getAsOpaqueValue());
}

static void transposes() {
  static const ElementType Types[] = {UI8, F16, F32, F64,
                                      ElementType::getUInt(4)};
  static const int64_t Shapes[][2] = {{1, 1},  {1, 9},   {8, 8},
                                      {17, 3}, {33, 70}, {300, 301}};

  for (size_t I = 0; I < std::size(Types); I++) {
    for (size_t J = 0; J < std::size(Shapes); J++)
      transpose(Types[I], Shapes[J][0], Shapes[J][1]);
  }
}

/// All orders of three dimensions.
static void permute() {
  static const int Orders[][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                                  {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  static const int64_t Dims[3] = {5, 9, 18};
  enum { SizeN = 5 * 9 * 18 };

  for (size_t O = 0; O < std::size(Orders); O++) {
    const int *P = Orders[O];
    const int64_t To[3] = {Dims[P[0]], Dims[P[1]], Dims[P[2]]};
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(F32, Dims), Y = K.addArgument(F32, To);
    Tensor I[3];
    float *A = some(F32, SizeN), Want[SizeN];
    Buffer B = makeBuffer(F32, To, nullptr);

    for (int D = 0; D < 3; D++)
      I[D] = K.createAxis(Dims[D]);
    store(Y(I[P[0]], I[P[1]], I[P[2]]), X(I[0], I[1], I[2]));

    for (int64_t E = 0; E < SizeN; E++) {
      int64_t At[3] = {E / 162, E / 18 % 9, E % 18};

      Want[(At[P[0]] * To[1] + At[P[1]]) * To[2] + At[P[2]]] = A[E];
    }

    if (!RUN(K, makeBuffer(F32, Dims, A), B) || !EXPECT(B, F32, SizeN, Want))
      printf("  order %d %d %d\n", P[0], P[1], P[2]);
  }
}

/// Sums of neighbors inside of the edge, which keeps its elements.
static void shifts() {
  enum { SizeM = 21, SizeN = 50 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(SI32, {SizeM, SizeN});
  Tensor Y = K.addArgument(SI32, {SizeM, SizeN});
  Tensor I = plus(K.createAxis(SizeM - 2), 1),
         J = plus(K.createAxis(SizeN - 2), 1);
  Tensor Up = X(sub(I, I.getInt(1)), J);
  Tensor Down = X(plus(I, 1), J);
  Tensor Left = X(I, plus(J, -1)), Right = X(I, plus(J, 1));
  int32_t (*A)[SizeN] = some(SI32, SizeM * SizeN),
          (*B)[SizeN] = some(SI32, SizeM * SizeN);
  Buffer C = makeBuffer(SI32, {SizeM, SizeN}, B);

  store(Y(I, J), add(add(Up, Down), sub(Left, Right)));
  for (int P = 1; P < SizeM - 1; P++) {
    for (int Q = 1; Q < SizeN - 1; Q++)
      B[P][Q] = (int32_t)((uint32_t)A[P - 1][Q] + (uint32_t)A[P + 1][Q] +
                          (uint32_t)A[P][Q - 1] - (uint32_t)A[P][Q + 1]);
  }

  if (RUN(K, makeBuffer(SI32, {SizeM, SizeN}, A), C))
    EXPECT(C, SI32, SizeM * SizeN, B);
}

/// Rows, columns, scalars and constants in the shape of a matrix.
static void broadcast() {
  enum { SizeM = 19, SizeN = 35 };
  static const float Three[3] = {10, 20, 30};
  Kernel K = Ctx->createKernel();
  Tensor Row = K.addArgument(F32, {SizeN});
  Tensor Column = K.addArgument(F32, {SizeM});
  Tensor One = K.addArgument(F32, {});
  Tensor Y = K.addArgument(F32, {SizeM, SizeN, 3});
  Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN), L = K.createAxis(3);
  Tensor C = K.createConstant(F32, {3}, Three);
  Tensor Sum = add(Row(J), mul(Column(I), One));
  float *A = some(F32, SizeN), *B = some(F32, SizeM), S = 4;
  float Want[SizeM][SizeN][3];
  Buffer D = makeBuffer(F32, {SizeM, SizeN, 3}, nullptr);

  store(Y(I, J, L), add(Sum, C(L)));
  for (int P = 0; P < SizeM * SizeN * 3; P++)
    (&Want[0][0][0])[P] =
        A[P / 3 % SizeN] + B[P / 3 / SizeN] * S + Three[P % 3];

  if (RUN(K, makeBuffer(F32, {SizeN}, A), makeBuffer(F32, {SizeM}, B),
          makeBuffer(F32, {}, &S), D))
    EXPECT(D, F32, SizeM * SizeN * 3, Want);
}

/// One number in all elements, from memory and from a constant.
static void fill() {
  enum { SizeN = 71 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(SI16, {});
  Tensor Y = K.addArgument(SI16, {SizeN});
  Tensor Z = K.addArgument(SI16, {SizeN, 2});
  int16_t Five = 5, A[SizeN], B[2 * SizeN];
  Buffer C = makeBuffer(SI16, {SizeN}, nullptr);
  Buffer D = makeBuffer(SI16, {SizeN, 2}, nullptr);

  store(Y, X);
  store(Z, X.getInt(-7));
  for (int I = 0; I < 2 * SizeN; I++)
    A[I / 2] = 5, B[I] = -7;

  if (RUN(K, makeBuffer(SI16, {}, &Five), C, D)) {
    EXPECT(C, SI16, SizeN, A);
    EXPECT(D, SI16, 2 * SizeN, B);
  }
}

/// y[i][j] = x[p[i]][j], and y[i] = x[i][q[i]].
static void gather() {
  enum { SizeM = 40, SizeN = 33 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, {SizeM, SizeN});
  Tensor P = K.addArgument(SI32, {SizeM});
  Tensor Q = K.addArgument(UI8, {SizeM});
  Tensor Y = K.addArgument(F32, {SizeM, SizeN});
  Tensor Z = K.addArgument(F32, {SizeM});
  Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN);
  float (*A)[SizeN] = some(F32, SizeM * SizeN), Rows[SizeM][SizeN], Ones[SizeM];
  int32_t R[SizeM];
  uint8_t C[SizeM];
  Buffer B = makeBuffer(F32, {SizeM, SizeN}, nullptr);
  Buffer D = makeBuffer(F32, {SizeM}, nullptr);

  store(Y(I, J), X(cast(P(I), Index), J));
  store(Z(I), X(I, cast(Q(I), Index)));

  for (int E = 0; E < SizeM; E++) {
    R[E] = (int32_t)between(0, SizeM - 1);
    C[E] = (uint8_t)between(0, SizeN - 1);
    memcpy(Rows[E], A[R[E]], sizeof Rows[E]);
    Ones[E] = A[E][C[E]];
  }

  if (RUN(K, makeBuffer(F32, {SizeM, SizeN}, A), makeBuffer(SI32, {SizeM}, R),
          makeBuffer(UI8, {SizeM}, C), B, D)) {
    EXPECT(B, F32, SizeM * SizeN, Rows);
    EXPECT(D, F32, SizeM, Ones);
  }
}

/// Products and remainders of axes as positions: a reversed row, each
/// second element, a turned row, a diagonal, and a flat view.
static void computed() {
  enum { SizeN = 48 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(SI32, {SizeN, SizeN}), Y[5], At[5][2];
  Tensor I = K.createAxis(SizeN), Zero = I.getInt(0), N = I.getInt(SizeN);
  Tensor Two = I.getInt(2);
  int32_t (*A)[SizeN] = some(SI32, SizeN * SizeN), Want[5][SizeN];
  Buffer B[6] = {makeBuffer(SI32, {SizeN, SizeN}, A)};

  for (int E = 0; E < 5; E++) {
    Y[E] = K.addArgument(SI32, {SizeN});
    B[E + 1] = makeBuffer(SI32, {SizeN}, nullptr);
    At[E][0] = Zero;
  }
  At[0][1] = sub(I.getInt(SizeN - 1), I);
  At[1][1] = rem(mul(I, Two), N);
  At[2][1] = rem(plus(I, 7), N);
  At[3][0] = At[3][1] = I;
  At[4][0] = div(I, Two);
  At[4][1] = rem(I, Two);

  for (int E = 0; E < 5; E++)
    store(Y[E](I), X(At[E][0], At[E][1]));

  for (int E = 0; E < SizeN; E++) {
    Want[0][E] = A[0][SizeN - 1 - E];
    Want[1][E] = A[0][2 * E % SizeN];
    Want[2][E] = A[0][(E + 7) % SizeN];
    Want[3][E] = A[E][E];
    Want[4][E] = A[E / 2][E % 2];
  }

  if (run(__FILE__, __LINE__, K, B)) {
    for (int E = 0; E < 5; E++) {
      if (!EXPECT(B[E + 1], SI32, SizeN, Want[E]))
        printf("  position %d\n", E);
    }
  }
}

/// Stores into a row, a column, a block, one element, and each third.
static void parts() {
  enum { SizeM = 23, SizeN = 37 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F64, {SizeM, SizeN});
  Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN), L = K.createAxis(11);
  Tensor Three = I.getInt(3);
  double (*A)[SizeN] = some(F64, SizeM * SizeN);
  Buffer B = makeBuffer(F64, {SizeM, SizeN}, A);

  store(X(Three, J), X.getInt(100));
  store(X(I, Three), cast(I, F64));
  store(X(plus(L, 5), plus(J, 0)), cast(J, F64));
  store(X(I.getInt(SizeM - 1), I.getInt(SizeN - 1)), X.getInt(-1));
  store(X(I.getInt(0), mul(L, Three)), X.getInt(9));

  for (int E = 0; E < SizeN; E++)
    A[3][E] = 100;
  for (int E = 0; E < SizeM; E++)
    A[E][3] = E;
  for (int E = 0; E < 11 * SizeN; E++)
    A[5 + E / SizeN][E % SizeN] = E % SizeN;
  A[SizeM - 1][SizeN - 1] = -1;
  for (int E = 0; E < 11; E++)
    A[0][3 * E] = 9;

  if (RUN(K, B))
    EXPECT(B, F64, SizeM * SizeN, A);
}

/// A part of one matrix fills another, of which a part changes after that.
static void partCopy() {
  enum { SizeM = 40, SizeN = 9 };
  Kernel K = Ctx->createKernel();
  Tensor A = K.addArgument(SI32, {SizeM, SizeN});
  Tensor X = K.addArgument(SI32, {SizeN, SizeN}), At;
  Tensor I = K.createAxis(SizeN), J = K.createAxis(SizeN);
  int32_t (*B)[SizeN] = some(SI32, SizeM * SizeN), C[SizeN][SizeN];
  Buffer D = makeBuffer(SI32, {SizeN, SizeN}, nullptr);

  store(X(I, J), A(plus(I, 21), J));
  At = X(K.createAxis(5), plus(K.createAxis(6), 3));
  store(At, bitNot(At));

  for (int P = 0; P < SizeN; P++) {
    for (int Q = 0; Q < SizeN; Q++)
      C[P][Q] = P < 5 && Q >= 3 ? ~B[P + 21][Q] : B[P + 21][Q];
  }

  if (RUN(K, makeBuffer(SI32, {SizeM, SizeN}, B), D))
    EXPECT(D, SI32, SizeN * SizeN, C);
}

/// Axes as numbers in several types.
static void value() {
  enum { SizeM = 9, SizeN = 300 };
  static const ElementType Types[] = {UI8, SI32, UI64, F32, F16, Bool, Index};

  for (size_t E = 0; E < std::size(Types); E++) {
    ElementType T = Types[E];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(T, {SizeM, SizeN});
    Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN);
    Tensor Sum = add(mul(I, I.getInt(7)), J);
    void *Want = allocate(bytes(T, SizeM * SizeN));
    Buffer B = makeBuffer(T, {SizeM, SizeN}, nullptr);

    store(X(I, J), cast(Sum, T));
    for (int64_t P = 0; P < SizeM * SizeN; P++) {
      Num V = {(uint64_t)(P / SizeN * 7 + P % SizeN), 0};

      save(Want, T, P, computeCast(Index, T, V));
    }

    if (!RUN(K, B) || !EXPECT(B, T, SizeM * SizeN, Want))
      printf("  type 0x%x\n", T.getAsOpaqueValue());
  }
}

/// yo_bind makes a tensor, which can be used in several ways.
static void bind() {
  enum { SizeM = 12, SizeN = 26 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(SI32, {SizeM, SizeN});
  Tensor Y = K.addArgument(SI32, {SizeN, SizeM});
  Tensor Z = K.addArgument(SI32, {SizeN});
  Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN);
  Tensor Turned = bind(mul(X(I, J), X.getInt(3)), {J, I});
  int32_t (*A)[SizeN] = some(SI32, SizeM * SizeN), First[SizeN][SizeM],
          Last[SizeN];
  Buffer B = makeBuffer(SI32, {SizeN, SizeM}, nullptr);
  Buffer C = makeBuffer(SI32, {SizeN}, nullptr);

  store(Y, add(Turned, X.getInt(1)));
  store(Z(J), Turned(J, I.getInt(5)));

  for (int P = 0; P < SizeN * SizeM; P++)
    First[P / SizeM][P % SizeM] =
        (int32_t)((uint32_t)A[P % SizeM][P / SizeM] * 3 + 1);
  for (int P = 0; P < SizeN; P++)
    Last[P] = (int32_t)((uint32_t)A[5][P] * 3);

  if (RUN(K, makeBuffer(SI32, {SizeM, SizeN}, A), B, C)) {
    EXPECT(B, SI32, SizeN * SizeM, First);
    EXPECT(C, SI32, SizeN, Last);
  }
}

/// The most dimensions, some of length 1.
static void rankEight() {
  static const int64_t Shape[8] = {2, 1, 3, 2, 1, 2, 3, 5};
  enum { SizeN = 360 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, Shape), Y = K.addArgument(F32, Shape);
  Tensor I[8];
  float *A = some(F32, SizeN), Want[SizeN];
  Buffer B = makeBuffer(F32, Shape, nullptr);

  for (int D = 0; D < 8; D++)
    I[D] = K.createAxis(Shape[D]);
  store(Y.at({I, size_t(8)}), neg(X.at({I, size_t(8)})));
  for (int E = 0; E < SizeN; E++)
    Want[E] = -A[E];

  if (RUN(K, makeBuffer(F32, Shape, A), B))
    EXPECT(B, F32, SizeN, Want);
}

/// A value that was read before a store keeps the old elements.
static void before() {
  enum { SizeN = 100 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(SI32, {SizeN});
  Tensor Y = K.addArgument(SI32, {SizeN});
  Tensor I = K.createAxis(SizeN), Old = X(I);
  int32_t *A = some(SI32, SizeN), First[SizeN], Last[SizeN];
  Buffer B = makeBuffer(SI32, {SizeN}, A);
  Buffer C = makeBuffer(SI32, {SizeN}, nullptr);

  store(Old, X.getInt(6));
  store(Y(I), sub(X(I), Old));
  for (int E = 0; E < SizeN; E++) {
    First[E] = 6;
    Last[E] = (int32_t)(6 - (uint32_t)A[E]);
  }

  if (RUN(K, B, C)) {
    EXPECT(B, SI32, SizeN, First);
    EXPECT(C, SI32, SizeN, Last);
  }
}

MAIN(TEST(transposes), TEST(permute), TEST(shifts), TEST(broadcast), TEST(fill),
     TEST(gather), TEST(computed), TEST(parts), TEST(partCopy), TEST(value),
     TEST(bind), TEST(rankEight), TEST(before))
