//===- Reduce.cpp - Reductions --------------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

/// An operation and a type that go together.
static bool goes(BinaryOp Op, ElementType T) {
  return !isReal(T) || Op < BinaryOp::And;
}

/// Return N elements for a reduction with OP that floats do without
/// rounding.
static void *input(BinaryOp Op, ElementType T, int64_t N) {
  void *P = some(T, N);

  for (int64_t I = 0; I < N && isReal(T); I++) {
    Num V = {0, (long double)between(0, 1)};

    // Large products and sums of small floats have too many digits.
    if (Op == BinaryOp::Mul)
      V.F = between(0, 20) ? 1 : between(0, 1) ? 2 : -0.5;
    if (Op < BinaryOp::Min)
      save(P, T, I, V);
  }

  return P;
}

/// All elements of a row become one.
static void whole(BinaryOp Op, ElementType T, int64_t N) {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(T, {N}), Y = K.addArgument(T, {});
  Tensor I = K.createAxis(N);
  void *A = input(Op, T, N), *Want = allocate(bytes(T, 1));
  Buffer B = makeBuffer(T, {}, nullptr), C = makeBuffer(T, {N}, A);
  Num Sum = load(A, T, 0);

  store(Y, reduce(Op, X(I), {I}));
  for (int64_t J = 1; J < N; J++)
    Sum = computeBinary(Op, T, Sum, load(A, T, J));
  save(Want, T, 0, Sum);

  // The order of the two zeros is not defined.
  if (!RUN(K, C, B) || !NEAR(B, T, 1, Want, isReal(T) ? 1e-300 : 0))
    printf("  operation %d of %lld elements of type 0x%x\n", int(Op),
           (long long)N, T.getRaw());
  B.release();
  C.release();
}

static void kinds() {
  static const ElementType Types[] = {Bool, I8,  U8,  I16, I32,
                                      U32,  I64, F16, F32, F64};

  for (int Number = int(BinaryOp::Add); Number <= int(BinaryOp::Xor);
       Number++) {
    BinaryOp Op = BinaryOp(Number);

    for (size_t I = 0; I < std::size(Types); I++) {
      if (goes(Op, Types[I]))
        whole(Op, Types[I], Types[I] == F16 ? 203 : 1003);
    }
  }
}

static void sizes() {
  static const int64_t All[] = {1,  2,  3,  7,  8,   9,   15,  16,   17,
                                31, 33, 64, 65, 127, 129, 255, 4095, 4097};

  for (size_t I = 0; I < std::size(All); I++) {
    whole(BinaryOp::Add, F32, All[I]);
    whole(BinaryOp::Min, I16, All[I]);
  }
}

/// Large ones run on several threads.
static void large() {
  static const int64_t All[] = {(1 << 17) - 1, 1 << 17, (1 << 17) + 1, 1000003};

  for (size_t I = 0; I < std::size(All); I++) {
    whole(BinaryOp::Add, F32, All[I]);
    whole(BinaryOp::Add, I64, All[I]);
    whole(BinaryOp::Xor, U8, All[I]);
    whole(BinaryOp::Max, F64, All[I]);
  }
}

/// Each set of the axes of a tensor with three dimensions.
static void axes(int Set, const int64_t Dims[3]) {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, {Dims, 3}), I[3], In[3], Out[3], V, Y;
  int64_t N = product({Dims, 3}), Kept[3], M;
  int NumIns = 0, NumOuts = 0;
  float *A = some(F32, N), *Want;
  Buffer B;

  for (int D = 0; D < 3; D++) {
    I[D] = K.createAxis(Dims[D]);
    if (Set >> D & 1) {
      In[NumIns++] = I[D];
    } else {
      Kept[NumOuts] = Dims[D];
      Out[NumOuts++] = I[D];
    }
  }
  M = product({Kept, size_t(NumOuts)});
  Want = allocate(bytes(F32, M));

  Y = K.addArgument(F32, {Kept, size_t(NumOuts)});
  B = makeBuffer(F32, {Kept, size_t(NumOuts)}, nullptr);
  V = reduce(BinaryOp::Add, X(I[0], I[1], I[2]), {In, size_t(NumIns)});
  store(NumOuts ? Y.at({Out, size_t(NumOuts)}) : Y, V);

  for (int64_t E = 0; E < N; E++) {
    int64_t At[3] = {E / Dims[2] / Dims[1], E / Dims[2] % Dims[1], E % Dims[2]};
    int64_t Place = 0;

    for (int D = 0; D < 3; D++)
      Place = Set >> D & 1 ? Place : Place * Dims[D] + At[D];
    Want[Place] += A[E];
  }

  if (!RUN(K, makeBuffer(F32, {Dims, 3}, A), B) ||
      !NEAR(B, F32, M, Want, 1e-300))
    printf("  axes %d of %lld x %lld x %lld\n", Set, (long long)Dims[0],
           (long long)Dims[1], (long long)Dims[2]);
}

static void several() {
  static const int64_t Shapes[][3] = {
      {3, 5, 7}, {16, 8, 32}, {33, 1, 17}, {61, 40, 53}};

  for (size_t S = 0; S < std::size(Shapes); S++) {
    for (int Set = 1; Set < 8; Set++)
      axes(Set, Shapes[S]);
  }
}

/// A reduction inside of another, used twice: the variance of rows.
static void nested() {
  constexpr int SizeM = 14, SizeN = 64;
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F64, {SizeM, SizeN});
  Tensor Y = K.addArgument(F64, {SizeM});
  Tensor I = K.createAxis(SizeM), J = K.createAxis(SizeN), V = X(I, J);
  Tensor N = X.getInt(SizeN), Mean = div(reduce(BinaryOp::Add, V, {J}), N);
  Tensor Far = sub(V, Mean);
  double (*A)[SizeN] = some(F64, SizeM * SizeN), Want[SizeM];
  Buffer B = makeBuffer(F64, {SizeM}, nullptr);

  store(Y(I), div(reduce(BinaryOp::Add, mul(Far, Far), {J}), N));

  for (int P = 0; P < SizeM; P++) {
    double Sum = 0, Squares = 0;

    for (int Q = 0; Q < SizeN; Q++)
      Sum += A[P][Q];
    for (int Q = 0; Q < SizeN; Q++)
      Squares += (A[P][Q] - Sum / SizeN) * (A[P][Q] - Sum / SizeN);
    Want[P] = Squares / SizeN;
  }

  if (RUN(K, makeBuffer(F64, {SizeM, SizeN}, A), B))
    NEAR(B, F64, SizeM, Want, 1e-14);
}

/// A number that does not depend on the axis counts for each index.
static void unused() {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {6});
  Tensor Y = K.addArgument(I32, {});
  Tensor Z = K.addArgument(I32, {6}), I = K.createAxis(6);
  Tensor J = K.createAxis(10);
  int32_t A[6] = {1, -2, 3, 4, 5, 6}, All = 0, Each[6];
  Buffer B = makeBuffer(I32, {}, nullptr);
  Buffer C = makeBuffer(I32, {6}, nullptr);

  store(Y, reduce(BinaryOp::Add, X(I), {I, J}));
  store(Z(I), reduce(BinaryOp::Add, X(I), {J}));
  for (int E = 0; E < 6; E++) {
    All += 10 * A[E];
    Each[E] = 10 * A[E];
  }

  if (RUN(K, makeBuffer(I32, {6}, A), B, C)) {
    EXPECT(B, I32, 1, &All);
    EXPECT(C, I32, 6, Each);
  }
}

/// NaN in one element goes to the minimum and the maximum.
static void nans() {
  enum { SizeN = 77 };

  for (int At = 0; At < SizeN; At += 19) {
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(F32, {SizeN}), I = K.createAxis(SizeN);
    Tensor Y = K.addArgument(F32, {});
    Tensor Z = K.addArgument(F32, {});
    float *A = some(F32, SizeN), Want = NAN;
    Buffer B = makeBuffer(F32, {}, nullptr);
    Buffer C = makeBuffer(F32, {}, nullptr);

    A[At] = NAN;
    store(Y, reduce(BinaryOp::Min, X(I), {I}));
    store(Z, reduce(BinaryOp::Max, X(I), {I}));

    if (RUN(K, makeBuffer(F32, {SizeN}, A), B, C)) {
      EXPECT(B, F32, 1, &Want);
      EXPECT(C, F32, 1, &Want);
    }
  }
}

/// The position of the largest element, by two reductions.
static void argMax() {
  enum { SizeN = 501 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, {SizeN}), I = K.createAxis(SizeN);
  Tensor Y = K.addArgument(Index, {}), V = X(I);
  Tensor Most = reduce(BinaryOp::Max, V, {I}), N = cast(I, I64);
  Tensor At = select(eq(V, Most), N, N.getInt(SizeN));
  float *A = some(F32, SizeN);
  int64_t Want = 0;
  Buffer B = makeBuffer(Index, {}, nullptr);

  store(Y, cast(reduce(BinaryOp::Min, At, {I}), Index));
  for (int E = 0; E < SizeN; E++)
    Want = A[E] > A[Want] ? E : Want;

  if (RUN(K, makeBuffer(F32, {SizeN}, A), B))
    EXPECT(B, Index, 1, &Want);
}

/// Sums of the position itself, which pieces and lanes have to keep.
static void positions() {
  for (bool IsOpen : {false, true}) {
    for (int64_t N : {1, 40, 700, 9001, 300007}) {
      constexpr int64_t Rows = 3;
      Kernel K = Ctx->createKernel();
      int64_t Size = IsOpen ? K.createDynamicSize() : N;
      Tensor X = K.addArgument(I32, {Rows, Size});
      Tensor Out = K.addArgument(I64, {Rows});
      Tensor R = K.createAxis(Rows), I = K.createAxis(Size);
      Tensor Weight = add(mul(I, I.getInt(5)), R);
      store(Out(R), sum(mul(cast(X(R, I), I64), cast(Weight, I64)), {I}));

      std::vector<int32_t> Data(size_t(Rows * N));
      std::vector<int64_t> Want(Rows), Got(Rows);
      for (int64_t J = 0; J < Rows * N; ++J) {
        Data[size_t(J)] = int32_t(getRandom() % 2001) - 1000;
        Want[size_t(J / N)] += Data[size_t(J)] * (J % N * 5 + J / N);
      }
      Buffer A = makeBuffer(I32, {Rows, N}, Data.data());
      Buffer B = Ctx->createBuffer(I64, {Rows});
      CHECK(K.launch({A, B}) && B.read(Got.data()));
      CHECK(Got == Want);
    }
  }
}

/// The logarithm of a sum of exponentials, with axes of a single element left.
/// A loop that computes several values then has some that nobody needs.
static void singles() {
  constexpr int64_t N = 100;
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, {N}), Out = K.addArgument(F32);
  Tensor I = K.createAxis(N), J = K.createAxis(1), Zero = K.getInt(Index, 0);
  Tensor Top = bind(reduce(BinaryOp::Max, X(I), {I}), {J});
  Tensor E = bind(exp(X(I) - Top(Zero)), {I});
  Tensor Sum = log(bind(sum(E(I), {I}), {J})) + Top;
  store(Out, reduce(BinaryOp::Max, Sum(J), {J}));

  std::vector<float> Data(N);
  double Want = 0;
  for (float &V : Data) {
    V = float(getRandom() % 1000) / 100;
    Want += std::exp(double(V));
  }
  Buffer A = makeBuffer(F32, {N}, Data.data());
  Buffer B = Ctx->createBuffer(F32, {});
  float Got = 0;
  CHECK(K.launch({A, B}) && B.read(&Got));
  CHECK(std::fabs(Got - std::log(Want)) < 1e-4);
}

MAIN(TEST(positions), TEST(kinds), TEST(sizes), TEST(large), TEST(several),
     TEST(nested), TEST(unused), TEST(nans), TEST(argMax), TEST(singles))
