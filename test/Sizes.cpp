//===- Sizes.cpp - Lengths that only a launch knows -----------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Each kernel is built twice: with known lengths, and once with unknown ones.
// Both have to compute the same.
//
//===----------------------------------------------------------------------===//

#include "test.h"
#include <functional>

/// A kernel that grows, and its arguments.
struct Builder {
  Kernel K;
  std::vector<std::pair<ElementType, std::vector<int64_t>>> Args;

  Tensor add(ElementType Ty, std::vector<int64_t> Shape) {
    Args.push_back({Ty, Shape});
    return K.addArgument(Ty, Shape);
  }
};

struct Lengths {
  int64_t N, M, L;
};

using BuildFn = std::function<void(Builder &, int64_t, int64_t, int64_t)>;

/// Return small whole numbers, for which the order of a sum does not matter.
static Memory numbers(ElementType Ty, int64_t Count) {
  if (!Ty.isFloat())
    return some(Ty, Count);
  Memory Out = allocate(bytes(Ty, Count));
  for (int64_t I = 0; I < Count; ++I)
    save(Out, Ty, I, Num{0, (long double)(between(-4, 4))});
  return Out;
}

/// Compare the kernel that \p Build adds for all lengths of \p All.
static void compare(const char *What, const BuildFn &Build,
                    std::vector<Lengths> All) {
  Builder Open{Ctx->createKernel(), {}};
  int64_t N = Open.K.createDynamicSize(), M = Open.K.createDynamicSize(),
          L = Open.K.createDynamicSize();
  // Every length needs a place, even if this kernel does not use it.
  Open.add(U8, {N, M, L});
  Build(Open, N, M, L);
  if (!CHECK(Open.K.compile())) {
    printf("  %s: %s\n", What, getLastError());
    return;
  }

  for (Lengths Now : All) {
    Builder Fixed{Ctx->createKernel(), {}};
    Fixed.add(U8, {Now.N, Now.M, Now.L});
    Build(Fixed, Now.N, Now.M, Now.L);

    std::vector<Buffer> A, B;
    for (auto &[Ty, Shape] : Fixed.Args) {
      int64_t Count = 1;
      for (int64_t Length : Shape)
        Count *= Length;
      void *Data = numbers(Ty, Count);
      A.push_back(Ctx->createBuffer(Ty, Shape));
      CHECK(A.back().write(Data));
      B.push_back(Ctx->createBuffer(Ty, Shape));
      CHECK(B.back().write(Data));
    }
    bool Good = CHECK(Fixed.K.launch(A)) && CHECK(Open.K.launch(B));
    for (size_t I = 0; I < A.size() && Good; ++I) {
      size_t Size = A[I].getSize();
      std::vector<char> X(Size), Y(Size);
      Good = CHECK(A[I].read(X.data())) && CHECK(B[I].read(Y.data())) &&
             CHECK(X == Y);
      if (!Good)
        printf("  argument %zu\n", I);
    }
    if (!Good) {
      printf("  %s with lengths %lld, %lld, %lld: %s\n", What, (long long)Now.N,
             (long long)Now.M, (long long)Now.L, getLastError());
      return;
    }
  }
}

static const std::vector<Lengths> Usual = {
    {1, 1, 1},    {7, 8, 9},    {16, 1, 33},   {2, 65, 3},    {48, 48, 48},
    {100, 40, 7}, {3, 200, 70}, {130, 67, 35}, {257, 129, 90}};
static const std::vector<Lengths> Long = {{1, 1, 1},      {31, 1, 2},
                                          {1000, 2, 1},   {3, 20011, 1},
                                          {100003, 1, 1}, {1 << 20, 1, 1}};

static void elements() {
  compare(
      "sum of two",
      [](Builder &B, int64_t N, int64_t, int64_t) {
        Tensor X = B.add(F32, {N}), Y = B.add(F32, {N});
        store(Y, add(mul(X, X.getInt(3)), Y));
      },
      Long);
  compare(
      "rows and columns",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(I32, {N, M}), Row = B.add(I32, {M});
        Tensor Col = B.add(I32, {N}), Out = B.add(I32, {N, M});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        store(Out(I, J),
              add(mul(X(I, J), Row(J)), add(Col(I), cast(sub(J, I), I32))));
      },
      Usual);
  compare(
      "known rows",
      [](Builder &B, int64_t N, int64_t, int64_t) {
        Tensor X = B.add(F64, {N, 13}), Out = B.add(F64, {N, 13});
        store(Out, mul(X, X));
      },
      Usual);
  compare(
      "types",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(I8, {N, M}), Y = B.add(I64, {N, M});
        Tensor Z = B.add(U16, {M, N});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        store(Y(I, J), mul(cast(X(I, J), I64), Y(I, J)));
        store(Z(J, I), cast(Y(I, J), U16));
      },
      Usual);
}

/// Lengths with constants, and the length itself as a number.
static void parts() {
  compare(
      "stencil",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(I32, {N + 2, M + 2}), Y = B.add(I32, {N, M});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        Tensor One = I.getInt(1), Two = I.getInt(2);
        Tensor P = add(I, One), Q = add(J, One);
        store(Y(I, J), add(add(X(I, Q), X(add(I, Two), Q)),
                           add(X(P, J), X(P, add(J, Two)))));
        store(X(P, Q), Y(I, J));
      },
      Usual);
  compare(
      "reversed",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(F32, {N, M}), Y = B.add(F32, {N, M});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        Tensor Last = sub(B.K.getSizeValue(M), J.getInt(1));
        store(Y(I, J), add(X(I, sub(Last, J)), cast(B.K.getSizeValue(N), F32)));
      },
      Usual);
}

static void reductions() {
  compare(
      "sum",
      [](Builder &B, int64_t N, int64_t, int64_t) {
        Tensor X = B.add(F32, {N}), Y = B.add(F32, {N}), S = B.add(F32, {});
        Tensor I = B.K.createAxis(N);
        store(S, sum(mul(X(I), Y(I)), {I}));
      },
      Long);
  compare(
      "along and across",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(F32, {N, M}), Rows = B.add(F32, {N});
        Tensor Cols = B.add(F32, {M}), Most = B.add(F32, {});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        store(Rows(I), sum(X(I, J), {J}));
        store(Cols(J), sum(X(I, J), {I}));
        store(Most, reduce(BinaryOp::Max, X(I, J), {I, J}));
      },
      Usual);
  compare(
      "less than the sum of a row",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(I32, {N, M});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        Tensor K = B.K.createAxis(M);
        store(X(I, J), sub(X(I, J), sum(X(I, K), {K})));
      },
      Usual);
}

static void products() {
  for (ElementType Ty : {F32, F64, I32, I8}) {
    compare(
        "product",
        [&](Builder &B, int64_t N, int64_t M, int64_t L) {
          Tensor X = B.add(Ty, {N, L}), Y = B.add(Ty, {L, M});
          Tensor Z = B.add(Ty == I8 ? I32 : Ty, {N, M});
          Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
          Tensor K = B.K.createAxis(L);
          Tensor V = X(I, K), W = Y(K, J);
          if (Ty == I8)
            V = cast(V, I32), W = cast(W, I32);
          store(Z(I, J), sum(mul(V, W), {K}));
        },
        Usual);
  }
  compare(
      "turned product",
      [](Builder &B, int64_t N, int64_t M, int64_t L) {
        Tensor X = B.add(F32, {L, N}), Y = B.add(F32, {M, L});
        Tensor Z = B.add(F32, {N, M});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        Tensor K = B.K.createAxis(L);
        store(Z(I, J), add(Z(I, J), sum(mul(X(K, I), Y(J, K)), {K})));
      },
      Usual);
  compare(
      "one dynamic length",
      [](Builder &B, int64_t N, int64_t, int64_t) {
        Tensor X = B.add(F32, {N, 64}), Y = B.add(F32, {64, 96});
        Tensor Z = B.add(F32, {N, 96});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(96);
        Tensor K = B.K.createAxis(64);
        store(Z(I, J), sum(mul(X(I, K), Y(K, J)), {K}));
      },
      Usual);
  compare(
      "matrix and vector",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(F32, {N, M}), Y = B.add(F32, {M});
        Tensor Z = B.add(F32, {N}), W = B.add(F32, {M});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        store(Z(I), sum(mul(X(I, J), Y(J)), {J}));
        store(W(J), sum(mul(X(I, J), Z(I)), {I}));
      },
      Usual);
}

static void turns() {
  for (ElementType Ty : {U8, F32, F64}) {
    compare(
        "transposition",
        [&](Builder &B, int64_t N, int64_t M, int64_t L) {
          Tensor X = B.add(Ty, {N, M, L}), Y = B.add(Ty, {L, M, N});
          Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
          Tensor K = B.K.createAxis(L);
          store(Y(K, J, I), X(I, J, K));
        },
        Usual);
  }
}

/// Results that are too large for the caches, in rows of whole lines or not.
static void large() {
  compare("large transposition",
          [](Builder &B, int64_t N, int64_t M, int64_t) {
            Tensor X = B.add(F32, {M, N}), Y = B.add(F32, {N, M});
            Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
            store(Y(I, J), X(J, I));
          },
          {{2064, 2048, 1}, {2048, 2057, 1}, {4500, 1008, 1}, {100, 96, 1}});
  compare("large sum",
          [](Builder &B, int64_t N, int64_t M, int64_t) {
            Tensor X = B.add(U8, {N, M}), Y = B.add(I32, {N, M});
            store(Y, cast(X, I32) * 3 + 1);
          },
          {{3001, 4096, 1}, {3000, 4099, 1}, {7, 64, 1}});
}

/// Products whose last blocks are not whole, against plain loops.
static void edges() {
  for (Lengths Now : std::vector<Lengths>{{13, 300, 200},
                                          {100, 100, 100},
                                          {131, 77, 301},
                                          {3, 5, 700},
                                          {200, 130, 129}}) {
    for (ElementType Ty : {F32, I8}) {
      ElementType To = Ty == I8 ? I32 : Ty;
      auto [N, M, L] = Now;
      auto *X = static_cast<char *>(numbers(Ty, N * L));
      auto *Y = static_cast<char *>(numbers(Ty, L * M));
      std::vector<int> Want(size_t(N * M));
      auto Get = [&](const char *P, int64_t I) {
        return Ty == I8 ? int(P[I])
                        : int(reinterpret_cast<const float *>(P)[I]);
      };
      for (int64_t I = 0; I < N; ++I)
        for (int64_t K = 0; K < L; ++K)
          for (int64_t J = 0; J < M; ++J)
            Want[size_t(I * M + J)] += Get(X, I * L + K) * Get(Y, K * M + J);

      for (bool IsOpen : {false, true}) {
        // The second kernel adds to its result.
        for (bool Adds : {false, true}) {
          Kernel K = Ctx->createKernel();
          int64_t A = N, B = M, C = L;
          if (IsOpen) {
            A = K.createDynamicSize();
            B = K.createDynamicSize();
            C = K.createDynamicSize();
          }
          Tensor P = K.addArgument(Ty, {A, C}), Q = K.addArgument(Ty, {C, B});
          Tensor Z = K.addArgument(To, {A, B});
          Tensor I = K.createAxis(A), J = K.createAxis(B), H = K.createAxis(C);
          Tensor V = sum(mul(cast(P(I, H), To), cast(Q(H, J), To)), {H});
          store(Z(I, J), Adds ? add(Z(I, J), V) : V);

          Buffer Bufs[] = {Ctx->createBuffer(Ty, {N, L}),
                           Ctx->createBuffer(Ty, {L, M}),
                           Ctx->createBuffer(To, {N, M})};
          CHECK(Bufs[0].write(X) && Bufs[1].write(Y) && Bufs[2].fill(0));
          for (int Run = 0; Run < 2; ++Run)
            CHECK(K(Bufs[0], Bufs[1], Bufs[2]));
          std::vector<char> Got(Bufs[2].getSize());
          CHECK(Bufs[2].read(Got.data()));
          bool Good = true;
          for (size_t At = 0; At < Want.size(); ++At) {
            int Now = To == I32
                          ? reinterpret_cast<int *>(Got.data())[At]
                          : int(reinterpret_cast<float *>(Got.data())[At]);
            Good &= Now == Want[At] * (Adds ? 2 : 1);
          }
          if (!CHECK(Good))
            printf("  %lld x %lld x %lld, dynamic %d, adds %d\n", (long long)N,
                   (long long)M, (long long)L, IsOpen, Adds);
        }
      }
    }
  }
}

/// Products of bits whose sums do not end at a whole word.
static void words() {
  constexpr int64_t N = 130, M = 128;
  for (int64_t L : {64, 100, 700, 1000}) {
    std::vector<uint8_t> X(size_t(N * L)), Y(size_t(L * M));
    for (std::vector<uint8_t> *All : {&X, &Y})
      for (uint8_t &V : *All)
        V = uint8_t(between(0, 1));
    Memory A = allocate(bytes(Bool, N * L)), B = allocate(bytes(Bool, L * M));
    for (int64_t I = 0; I < N * L; ++I)
      save(A, Bool, I, Num{X[size_t(I)], 0});
    for (int64_t I = 0; I < L * M; ++I)
      save(B, Bool, I, Num{Y[size_t(I)], 0});

    Kernel K = Ctx->createKernel();
    Tensor P = K.addArgument(Bool, {N, L}), Q = K.addArgument(Bool, {L, M});
    Tensor Z = K.addArgument(I32, {N, M});
    Tensor I = K.createAxis(N), J = K.createAxis(M), H = K.createAxis(L);
    store(Z(I, J), sum(cast(P(I, H) & Q(H, J), I32), {H}));
    Buffer Bufs[] = {Ctx->createBuffer(Bool, {N, L}),
                     Ctx->createBuffer(Bool, {L, M}),
                     Ctx->createBuffer(I32, {N, M})};
    CHECK(Bufs[0].write(A) && Bufs[1].write(B));
    CHECK(K(Bufs[0], Bufs[1], Bufs[2]));
    std::vector<int> Got(size_t(N * M));
    CHECK(Bufs[2].read(Got.data()));
    bool Good = true;
    for (int64_t R = 0; R < N; ++R)
      for (int64_t C = 0; C < M; ++C) {
        int Want = 0;
        for (int64_t T = 0; T < L; ++T)
          Want += X[size_t(R * L + T)] & Y[size_t(T * M + C)];
        Good &= Got[size_t(R * M + C)] == Want;
      }
    CHECK(Good);
  }
}

static void updates() {
  compare(
      "histogram",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(U8, {N, M}), Bins = B.add(I32, {256});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        update(BinaryOp::Add, Bins(cast(X(I, J), Index)), Bins.getInt(1));
      },
      Usual);
  compare(
      "sums of groups",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(U32, {N}), Y = B.add(I32, {M});
        Tensor I = B.K.createAxis(N);
        Tensor At = rem(cast(X(I), Index), B.K.getSizeValue(M));
        updateIf(BinaryOp::Add, ge(At, At.getInt(0)), Y(At), cast(X(I), I32));
      },
      Usual);
}

/// Memory that only the launch can place, in loops and in conditions.
static void loops() {
  compare(
      "exchange",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(I32, {N, M});
        Tensor V = B.K.createVariable(I32, {N, M});
        Tensor W = B.K.createVariable(I32, {M, N});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        store(V, X);
        B.K.loop(5, [&](Tensor Step) {
          store(W(J, I), add(V(I, J), cast(Step, I32)));
          store(V(I, J), mul(W(J, I), V.getInt(3)));
        });
        store(X, add(X, V));
      },
      Usual);
  compare(
      "while",
      [](Builder &B, int64_t N, int64_t, int64_t) {
        Tensor X = B.add(I64, {N});
        Tensor I = B.K.createAxis(N);
        store(X(I), bitAnd(X(I), X.getInt(1023)));
        auto Most = [&] { return reduce(BinaryOp::Max, X(I), {I}); };
        B.K.loopWhile(gt(Most(), X.getInt(3)),
                      [&](Tensor) { store(X, shr(X, X.getInt(1))); });
        B.K.when(eq(Most(), X.getInt(3)), [&] {
          store(X(I),
                add(X(sub(sub(B.K.getSizeValue(N), I.getInt(1)), I)), X(I)));
        });
      },
      Usual);
}

/// Elements that are smaller than a byte.
static void bits() {
  compare(
      "bits",
      [](Builder &B, int64_t N, int64_t M, int64_t) {
        Tensor X = B.add(I32, {N, M}), Y = B.add(Bool, {N, M});
        Tensor Z = B.add(getUnsigned(4), {M, N}), S = B.add(I32, {N});
        Tensor I = B.K.createAxis(N), J = B.K.createAxis(M);
        store(Y(I, J), bitXor(gt(X(I, J), X.getInt(0)), Y(I, J)));
        store(Z(J, I), cast(X(I, J), getUnsigned(4)));
        store(S(I), sum(cast(Y(I, J), I32), {J}));
      },
      Usual);
}

/// What the launch or the builder has to refuse.
static void mistakes() {
  Kernel K = Ctx->createKernel();
  int64_t N = K.createDynamicSize(), M = K.createDynamicSize();
  Tensor X = K.addArgument(I32, {N}), Y = K.addArgument(I32, {N + 1, M});
  Tensor I = K.createAxis(N), J = K.createAxis(M);
  CHECK(X.getNumElements() == -1 && X.getDim(0) == N && Y.getDim(1) == M);
  store(X(I), sum(X(J), {J}));
  auto Launch = [&](int64_t A, int64_t B, int64_t C, const char *Text) {
    bool Good =
        K(makeBuffer(I32, {A}, nullptr), makeBuffer(I32, {B, C}, nullptr));
    if (!CHECK(Text ? !Good && strstr(getLastError(), Text) : Good))
      printf("  %s\n", getLastError());
  };
  Launch(4, 5, 1, nullptr);
  Launch(4, 4, 1, "should have 5");
  Launch(4, 1, 1, "too short");
  Launch(4, 5, 5, "reaches position 4 of a dimension of length 4");
  Launch(9, 10, 1, nullptr);

  // The kernel can be saved like others.
  Kernel Saved = Ctx->loadKernel(K.save());
  if (CHECK(Saved)) {
    CHECK(
        Saved(makeBuffer(I32, {3}, nullptr), makeBuffer(I32, {4, 1}, nullptr)));
    CHECK(!Saved(makeBuffer(I32, {3}, nullptr),
                 makeBuffer(I32, {4, 9}, nullptr)));
  }

  auto Refused = [](const char *Text, auto &&Build) {
    Kernel K = Ctx->createKernel();
    int64_t N = K.createDynamicSize();
    Build(K, N, K.addArgument(I32, {N}));
    if (!CHECK(!K.compile() && strstr(getLastError(), Text)))
      printf("  %s\n", getLastError());
  };
  Refused("reaches position N0", [](Kernel K, int64_t N, Tensor X) {
    Tensor I = K.createAxis(N);
    store(X(add(I, I.getInt(1))), X(I));
  });
  Refused("positive", [](Kernel K, int64_t N, Tensor) { K.createAxis(2 * N); });
  Refused("no argument",
          [](Kernel K, int64_t, Tensor) { K.createDynamicSize(); });
  Refused("different shapes", [](Kernel K, int64_t N, Tensor X) {
    store(X, add(X, K.createVariable(I32, {N + 1})));
  });
}

MAIN(TEST(elements), TEST(parts), TEST(reductions), TEST(products), TEST(turns),
     TEST(large), TEST(edges), TEST(words), TEST(updates), TEST(loops),
     TEST(bits), TEST(mistakes))
