//===- Condition.cpp - Conditions and loops with an unknown end -----------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

/// Double all numbers while their sum is below a limit.
static void whiles() {
  enum { SizeN = 1000 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeN}), Limit = K.addArgument(I32);
  Tensor Count = K.addArgument(I32), I = K.createAxis(SizeN);
  store(Count, Count.getInt(0));
  Tensor Step = K.beginWhile(lt(sum(X(I), {I}), Limit));
  store(X, add(X, X));
  store(Count, cast(add(Step, Step.getInt(1)), I32));
  K.endLoop();

  for (int32_t Most : {0, 1000, 1001, 5000, 1 << 20}) {
    std::vector<int32_t> A(SizeN, 1);
    int32_t Runs = 0, Factor = 1;
    for (; Factor * SizeN < Most; Factor *= 2)
      ++Runs;
    Buffer B = makeBuffer(I32, {SizeN}, A.data());
    Buffer C = makeBuffer(I32, {}, nullptr);
    for (int32_t &V : A)
      V = Factor;
    if (!RUN(K, B, makeBuffer(I32, {}, &Most), C) ||
        !EXPECT(B, I32, SizeN, A.data()) || !EXPECT(C, I32, 1, &Runs))
      printf("  up to %d\n", Most);
  }
}

/// The root of numbers by the method of Newton, until it stands still. The loop
/// tests after each iteration, and exchanges its variables.
static void converges() {
  enum { SizeN = 300 };
  Kernel K = Ctx->createKernel();
  Tensor A = K.addArgument(F64, {SizeN}), Out = K.addArgument(F64, {SizeN});
  Tensor Runs = K.addArgument(I32), I = K.createAxis(SizeN);
  Tensor Now = K.createVariable(F64, {SizeN});
  store(Now, A);
  Tensor Step = K.beginLoop(100);
  Tensor Next = mul(add(Now, div(A, Now)), A.getFloat(0.5));
  Tensor Change = reduce(BinaryOp::Max, abs(sub(Next, Now))(I), {I});
  store(Now, Next);
  store(Runs, cast(Step, I32));
  K.endLoopWhile(gt(Change, Change.getFloat(1e-12)));
  store(Out, Now);

  double In[SizeN], Want[SizeN];
  for (int P = 0; P < SizeN; ++P) {
    In[P] = 1 + P;
    Want[P] = std::sqrt(In[P]);
  }
  Buffer B = makeBuffer(F64, {SizeN}, nullptr);
  Buffer C = makeBuffer(I32, {}, nullptr);
  RUN(K, makeBuffer(F64, {SizeN}, In), B, C);
  NEAR(B, F64, SizeN, Want, 1e-10);
  int32_t Number = 0;
  CHECK(C.read(&Number) && Number > 5 && Number < 20);
}

/// Blocks that change memory in one case, in both, or exchange it.
static void blocks(int32_t First, int32_t Second) {
  enum { SizeN = 77 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeN}), Y = K.addArgument(I32, {SizeN});
  Tensor P = K.addArgument(I32), Q = K.addArgument(I32);
  Tensor I = K.createAxis(SizeN), Zero = P.getInt(0);
  Tensor Last = I.getInt(SizeN - 1);

  K.when(gt(P, Zero), [&] {
    Tensor Old = add(X, Zero);
    store(X, Y);
    store(Y, Old);
    K.when(
        gt(Q, Zero), [&] { store(X(I), add(Y(sub(Last, I)), X(I))); },
        [&] { store(Y, mul(X, Y)); });
  });
  K.beginIf(eq(P, Q));
  K.beginElse();
  store(Y(I), sub(Y(sub(Last, I)), Q));
  K.endIf();
  store(X(I), add(X(I), Y(sub(Last, I))));

  int32_t A[SizeN], B[SizeN], C[SizeN];
  for (int J = 0; J < SizeN; ++J) {
    A[J] = 3 * J + 1;
    B[J] = 100 - J * J;
  }
  Buffer In = makeBuffer(I32, {SizeN}, A), Out = makeBuffer(I32, {SizeN}, B);
  if (First > 0) {
    std::swap(A, B);
    for (int J = 0; J < SizeN; ++J) {
      if (Second > 0)
        A[J] += B[SizeN - 1 - J];
      else
        B[J] *= A[J];
    }
  }
  if (First != Second) {
    memcpy(C, B, sizeof C);
    for (int J = 0; J < SizeN; ++J)
      B[J] = C[SizeN - 1 - J] - Second;
  }
  for (int J = 0; J < SizeN; ++J)
    A[J] += B[SizeN - 1 - J];

  // Twice, as a launch must leave the memory in its places.
  if (!RUN(K, In, Out, makeBuffer(I32, {}, &First),
           makeBuffer(I32, {}, &Second)) ||
      !EXPECT(In, I32, SizeN, A) || !EXPECT(Out, I32, SizeN, B))
    printf("  with %d and %d\n", First, Second);
}

static void branches() {
  for (int32_t First : {0, 1, 5}) {
    for (int32_t Second : {0, 1})
      blocks(First, Second);
  }
}

/// Conditions in loops, loops in conditions, and loops in loops. The numbers of
/// Collatz need as many iterations as the data says.
static void nested() {
  enum { SizeN = 40 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I64, {SizeN}), Out = K.addArgument(I64, {SizeN});
  Tensor V = K.createVariable(I64), Count = K.createVariable(I64);
  Tensor One = V.getInt(1), Two = V.getInt(2);

  K.loop(SizeN, [&](Tensor J) {
    store(V, X(J));
    store(Count, V.getInt(0));
    K.loopWhile(ne(V, One), [&](Tensor) {
      K.when(
          eq(rem(V, Two), One),
          [&] { store(V, add(mul(V, V.getInt(3)), One)); },
          [&] { store(V, div(V, Two)); });
      store(Count, add(Count, One));
    });
    K.when(gt(Count, V.getInt(10)), [&] {
      K.loop(3, [&](Tensor) { store(Count, add(Count, Count)); });
    });
    store(Out(J), Count);
  });

  int64_t A[SizeN], Want[SizeN];
  for (int64_t J = 0; J < SizeN; ++J) {
    A[J] = J + 1;
    Want[J] = 0;
    for (int64_t N = A[J]; N != 1; ++Want[J])
      N = N % 2 ? 3 * N + 1 : N / 2;
    if (Want[J] > 10)
      Want[J] *= 8;
  }
  Buffer B = makeBuffer(I64, {SizeN}, nullptr);
  RUN(K, makeBuffer(I64, {SizeN}, A), B);
  EXPECT(B, I64, SizeN, Want);

  // A saved kernel has its conditions too.
  std::vector<char> Bytes = K.save();
  Kernel Again = Ctx->loadKernel(Bytes);
  B.fill(0);
  RUN(Again, makeBuffer(I64, {SizeN}, A), B);
  EXPECT(B, I64, SizeN, Want);
}

/// Stores and updates for some indices only.
static void masks() {
  enum { SizeN = 5000, Bins = 16 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {SizeN}), Y = K.addArgument(I32, {SizeN});
  Tensor Sums = K.addArgument(I32, {Bins}), Any = K.addArgument(I32, {Bins});
  Tensor All = K.addArgument(I32), I = K.createAxis(SizeN);
  Tensor V = X(I), Zero = V.getInt(0), At = cast(V, Index);
  Tensor Inside = bitAnd(ge(V, Zero), lt(V, V.getInt(Bins)));

  storeIf(gt(X, Zero), Y, add(X, Y));
  storeIf(lt(V, Zero), Y(I), sub(Y(I), V.getInt(7)));
  updateIf(BinaryOp::Add, Inside, Sums(At), Y(I));
  storeIf(Inside, Any(At), V);
  updateIf(BinaryOp::Max, lt(V, Zero), All, V);
  updateIf(BinaryOp::Add, Inside, Y(I), V.getInt(100));

  std::vector<int32_t> A(SizeN), B(SizeN);
  int32_t WantSums[Bins], WantAny[Bins], Most = -1000;
  for (int J = 0; J < Bins; ++J)
    WantSums[J] = WantAny[J] = -J;
  for (int J = 0; J < SizeN; ++J) {
    // Far outside of the bins, too.
    A[J] = int32_t(between(0, 3) ? between(-20, 30) : between(-1e9, 1e9));
    B[J] = J;
  }
  Buffer BufY = makeBuffer(I32, {SizeN}, B.data());
  Buffer BufSums = makeBuffer(I32, {Bins}, WantSums);
  Buffer BufAny = makeBuffer(I32, {Bins}, WantAny);
  Buffer BufAll = makeBuffer(I32, {}, &Most);
  for (int J = 0; J < SizeN; ++J) {
    int32_t N = A[J];
    B[J] += N > 0 ? N : N < 0 ? -7 : 0;
    if (N < 0)
      Most = std::max(Most, N);
    if (N < 0 || N >= Bins)
      continue;
    WantSums[N] += B[J];
    WantAny[N] = N;
    B[J] += 100;
  }
  RUN(K, makeBuffer(I32, {SizeN}, A.data()), BufY, BufSums, BufAny, BufAll);
  EXPECT(BufY, I32, SizeN, B.data());
  EXPECT(BufSums, I32, Bins, WantSums);
  EXPECT(BufAny, I32, Bins, WantAny);
  EXPECT(BufAll, I32, 1, &Most);
}

/// Check that \p Build is refused with an error that has \p Text in it.
template <typename Fn> static void refused(const char *Text, Fn &&Build) {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(I32, {8});
  Build(K, X, K.createAxis(8));
  if (!CHECK(!K.compile()) || !CHECK(strstr(getLastError(), Text)))
    printf("  %s\n", getLastError());
}

static void mistakes() {
  using T = Tensor;
  refused("single Bool", [](Kernel K, T X, T I) { K.beginIf(eq(X(I), X(I))); });
  refused("single Bool", [](Kernel K, T X, T) { K.beginIf(X.getInt(1)); });
  refused("does not depend",
          [](Kernel K, T X, T) { K.beginWhile(lt(X.getInt(0), X.getInt(1))); });
  refused("does not depend", [](Kernel K, T X, T I) {
    T Old = sum(X(I), {I});
    store(X, X.getInt(0));
    K.beginWhile(lt(Old, X.getInt(1)));
  });
  refused("no condition", [](Kernel K, T, T) {
    K.beginLoop(2);
    K.endIf();
  });
  refused("no loop", [](Kernel K, T X, T I) {
    K.beginIf(gt(sum(X(I), {I}), X.getInt(1)));
    K.endLoop();
  });
  refused("no end", [](Kernel K, T X, T I) {
    K.beginIf(gt(sum(X(I), {I}), X.getInt(1)));
  });
  refused("after its end", [](Kernel K, T X, T I) {
    K.beginIf(gt(sum(X(I), {I}), X.getInt(1)));
    T V = add(X, X);
    K.beginElse();
    store(X, V);
    K.endIf();
  });
  refused("null", [](Kernel K, T, T) { K.beginIf({}); });
}

MAIN(TEST(whiles), TEST(converges), TEST(branches), TEST(nested), TEST(masks),
     TEST(mistakes))
