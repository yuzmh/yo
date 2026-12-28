//===- PackedTypes.cpp - Types that are smaller than a byte ---------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

static const ElementType Types[] = {Bool,
                                    ElementType::getSInt(1),
                                    ElementType::getUInt(2),
                                    ElementType::getSInt(2),
                                    ElementType::getUInt(3),
                                    ElementType::getSInt(3),
                                    ElementType::getUInt(4),
                                    ElementType::getSInt(4)};
static const int64_t Sizes[] = {1,  2,  3,  5,  7,  8,   9,   15,
                                17, 31, 33, 63, 65, 127, 130, 1001};

/// Return N random elements, and random bits behind them up to the end of
/// the last byte.
static void *anyBits(ElementType T, int64_t N) {
  unsigned char *P = allocate(bytes(T, N));

  for (size_t I = 0; I < bytes(T, N); I++)
    P[I] = (unsigned char)getRandom();

  return P;
}

/// z = x + y for all types and many sizes.
static void sums() {
  for (size_t I = 0; I < std::size(Types) * std::size(Sizes); I++) {
    ElementType T = Types[I % std::size(Types)];
    int64_t N = Sizes[I / std::size(Types)];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(T, {N}), Y = K.addArgument(T, {N});
    Tensor Z = K.addArgument(T, {N});
    void *A = some(T, N), *B = some(T, N), *Want = allocate(bytes(T, N));
    Buffer C = makeBuffer(T, {N}, nullptr);

    store(Z, add(X, Y));
    for (int64_t J = 0; J < N; J++)
      save(Want, T, J,
           computeBinary(BinaryOp::Add, T, load(A, T, J), load(B, T, J)));

    if (!RUN(K, makeBuffer(T, {N}, A), makeBuffer(T, {N}, B), C) ||
        !EXPECT(C, T, N, Want))
      printf("  %lld elements of type 0x%x\n", (long long)N,
             T.getAsOpaqueValue());
  }
}

/// From packed to wide elements, and back.
static void widen() {
  for (size_t I = 0; I < std::size(Types); I++) {
    enum { SizeN = 133 };
    ElementType T = Types[I];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(T, {SizeN}), N = K.createAxis(SizeN);
    Tensor Y = K.addArgument(SI32, {SizeN});
    Tensor Z = K.addArgument(T, {SizeN});
    void *A = some(T, SizeN), *Wide = allocate(4 * SizeN),
         *Want = allocate(bytes(T, SizeN));
    Buffer B = makeBuffer(SI32, {SizeN}, nullptr);
    Buffer C = makeBuffer(T, {SizeN}, nullptr);

    store(Y(N), cast(X(N), SI32));
    store(Z, cast(mul(Y, Y.getInt(3)), T));

    for (int64_t J = 0; J < SizeN; J++) {
      Num V = computeCast(T, SI32, load(A, T, J));

      save(Wide, SI32, J, V);
      V.I *= 3;
      save(Want, T, J, computeCast(SI32, T, V));
    }

    if (!RUN(K, makeBuffer(T, {SizeN}, A), B, C) ||
        !EXPECT(B, SI32, SizeN, Wide) || !EXPECT(C, T, SizeN, Want))
      printf("  type 0x%x\n", T.getAsOpaqueValue());
  }
}

/// Store N numbers from position FIRST on in a row of SIZE, and check that
/// nothing around them changes.
static void part(ElementType T, int64_t First, int64_t N, int64_t Size) {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(T, {Size}), Y = K.addArgument(T, {N});
  Tensor I = K.createAxis(N);
  void *A = anyBits(T, Size), *B = some(T, N);
  Buffer C = makeBuffer(T, {Size}, A);

  store(X(add(I, I.getInt(First))), Y(I));
  for (int64_t J = 0; J < N; J++)
    save(A, T, First + J, load(B, T, J));

  if (!RUN(K, C, makeBuffer(T, {N}, B)) || !EXPECT(C, T, Size, A))
    printf("  type 0x%x, %lld elements from %lld of %lld\n",
           T.getAsOpaqueValue(), (long long)N, (long long)First,
           (long long)Size);
}

static void parts() {
  static const int64_t Where[][3] = {{0, 1, 9},   {1, 1, 9},   {8, 1, 9},
                                     {3, 5, 11},  {1, 7, 8},   {5, 64, 77},
                                     {8, 64, 80}, {7, 65, 90}, {0, 100, 101}};

  for (size_t I = 0; I < std::size(Where); I++) {
    for (size_t J = 0; J < std::size(Types); J += 2)
      part(Types[J], Where[I][0], Where[I][1], Where[I][2]);
  }
}

/// A column of a matrix shares its bytes with the columns beside it.
static void column() {
  enum { SizeR = 301, SizeC = 7 };

  for (size_t I = 0; I < std::size(Types); I++) {
    ElementType T = Types[I];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(T, {SizeR, SizeC}), N = K.createAxis(SizeR);
    Tensor At = X(N, N.getInt(3));
    void *A = some(T, SizeR * SizeC);
    Buffer B = makeBuffer(T, {SizeR, SizeC}, A);

    store(At, bitNot(At));
    for (int64_t J = 3; J < SizeR * SizeC; J += SizeC)
      save(A, T, J, computeUnary(UnaryOp::Not, T, load(A, T, J)));

    if (!RUN(K, B) || !EXPECT(B, T, SizeR * SizeC, A))
      printf("  type 0x%x\n", T.getAsOpaqueValue());
  }
}

/// Threads that write to neighbors must not lose anything.
static void large() {
  enum { SizeN = 1000003 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(SI32, {SizeN}), N = K.createAxis(SizeN);
  Tensor Y = K.addArgument(Bool, {SizeN + 5});
  Tensor At = Y(add(N, N.getInt(3)));
  int32_t *A = some(SI32, SizeN);
  void *Want = anyBits(Bool, SizeN + 5);
  Buffer B = makeBuffer(Bool, {SizeN + 5}, Want);

  store(At, lt(X(N), X.getInt(0)));
  for (int64_t I = 0; I < SizeN; I++)
    save(Want, Bool, I + 3, Num{A[I] < 0, 0});

  if (RUN(K, makeBuffer(SI32, {SizeN}, A), B))
    EXPECT(B, Bool, SizeN + 5, Want);
}

/// Single bits at positions from memory.
static void dynamic() {
  enum { SizeN = 77, SizeM = 203 };

  for (size_t I = 0; I < std::size(Types); I++) {
    ElementType T = Types[I];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(T, {SizeM}), Y = K.addArgument(T, {SizeN});
    Tensor Z = K.addArgument(T, {SizeM}), N = K.createAxis(SizeN);
    Tensor P = K.addArgument(UI8, {SizeN});
    Tensor At = cast(P(N), Index);
    void *A = some(T, SizeM), *Read = allocate(bytes(T, SizeN)),
         *Put = some(T, SizeM);
    uint8_t Place[SizeN];
    Buffer B[] = {makeBuffer(T, {SizeM}, A), makeBuffer(T, {SizeN}, nullptr),
                  makeBuffer(T, {SizeM}, Put), Buffer()};

    store(Y(N), X(At));
    store(Z(At), X(N));

    // Places of their own, as 5 and 203 have no common factor.
    for (int J = 0; J < SizeN; J++) {
      Place[J] = (uint8_t)(J * 5 % SizeM);
      save(Read, T, J, load(A, T, Place[J]));
      save(Put, T, Place[J], load(A, T, J));
    }

    B[3] = makeBuffer(UI8, {SizeN}, Place);
    if (!RUN(K, B[0], B[1], B[2], B[3]) || !EXPECT(B[1], T, SizeN, Read) ||
        !EXPECT(B[2], T, SizeM, Put))
      printf("  type 0x%x\n", T.getAsOpaqueValue());
  }
}

/// Constants and variables are packed too.
static void constant() {
  static const unsigned char Data[2] = {0xa6, 0x05};
  static const int32_t Want[11] = {0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1};
  static const int32_t Pairs[8] = {2, 1, -2, -2, 1, 1, 0, 0};
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(SI32, {11});
  Tensor Y = K.addArgument(SI32, {8});
  Tensor V = K.createVariable(ElementType::getUInt(3), {11});
  Tensor C = K.createConstant(Bool, {11}, Data);
  Tensor D = K.createConstant(ElementType::getSInt(2), {8}, Data);
  Buffer A = makeBuffer(SI32, {11}, nullptr);
  Buffer B = makeBuffer(SI32, {8}, nullptr);
  int32_t Signs[8];

  store(V, cast(C, ElementType::getUInt(3)));
  store(X, cast(V, SI32));
  store(Y, cast(D, SI32));

  // 0xa6 is 2, 1, 2, 2 from the lowest bits, and 2 is -2 with a sign.
  memcpy(Signs, Pairs, sizeof Signs);
  Signs[0] = -2;

  if (RUN(K, A, B)) {
    EXPECT(A, SI32, 11, Want);
    EXPECT(B, SI32, 8, Signs);
  }
}

/// The sum of many small numbers in a wide type.
static void counts() {
  enum { SizeN = 4099 };

  for (size_t I = 0; I < std::size(Types); I++) {
    ElementType T = Types[I];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(T, {SizeN}), N = K.createAxis(SizeN);
    Tensor Y = K.addArgument(SI32, {});
    Tensor Z = K.addArgument(T, {});
    void *A = some(T, SizeN), *Most = allocate(1);
    int32_t Sum = 0;
    Num Best = load(A, T, 0);
    Buffer B = makeBuffer(SI32, {}, nullptr);
    Buffer C = makeBuffer(T, {}, nullptr);

    store(Y, reduce(BinaryOp::Add, cast(X(N), SI32), {N}));
    store(Z, reduce(BinaryOp::Max, X(N), {N}));

    for (int64_t J = 0; J < SizeN; J++) {
      Sum += (int32_t)load(A, T, J).I;
      Best = computeBinary(BinaryOp::Max, T, Best, load(A, T, J));
    }
    save(Most, T, 0, Best);

    if (!RUN(K, makeBuffer(T, {SizeN}, A), B, C) || !EXPECT(B, SI32, 1, &Sum) ||
        !EXPECT(C, T, 1, Most))
      printf("  type 0x%x\n", T.getAsOpaqueValue());
  }
}

MAIN(TEST(sums), TEST(widen), TEST(parts), TEST(column), TEST(large),
     TEST(dynamic), TEST(constant), TEST(counts))
