//===- Ops.cpp - Every operation on every type ----------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

/// The elements of an operand: all pairs of edge values, and random ones.
/// An odd number, so that vectors do not fit.
#define EDGES 16
#define SizeN (EDGES * EDGES + 35)

/// The most arguments of a kernel here.
#define MOST 64

static const ElementType Types[] = {Bool,
                                    SI8,
                                    SI16,
                                    SI32,
                                    SI64,
                                    UI8,
                                    UI16,
                                    UI32,
                                    UI64,
                                    F16,
                                    BF16,
                                    F32,
                                    F64,
                                    ElementType::getUInt(4),
                                    ElementType::getSInt(3),
                                    ElementType::getUInt(17),
                                    ElementType::getSInt(33)};

/// The operands: any numbers, a divisor for A, and a distance for shifts.
struct Operands {
  void *A, *B, *Divisor, *Distance;
};

static const struct Entry {
  const char *Name;
  int Unary, Binary;
  bool ForInt, ForReal;

  // The tolerance as a multiple of the distance from 1 to the next float,
  // or 0. With ISULP, it is the distance at the result instead.
  double Tol;
  bool IsUlp;
} Entries[] = {{"neg", int(UnaryOp::Neg), -1, true, true, 0, false},
               {"not", int(UnaryOp::Not), -1, true, false, 0, false},
               {"abs", int(UnaryOp::Abs), -1, true, true, 0, false},
               {"popcnt", int(UnaryOp::PopCount), -1, true, false, 0, false},
               {"sqrt", int(UnaryOp::Sqrt), -1, false, true, 0, false},
               {"exp", int(UnaryOp::Exp), -1, false, true, 5, true},
               {"log", int(UnaryOp::Log), -1, false, true, 4, false},
               {"sin", int(UnaryOp::Sin), -1, false, true, 4, false},
               {"cos", int(UnaryOp::Cos), -1, false, true, 4, false},
               {"tanh", int(UnaryOp::Tanh), -1, false, true, 5, true},
               {"floor", int(UnaryOp::Floor), -1, false, true, 0, false},
               {"ceil", int(UnaryOp::Ceil), -1, false, true, 0, false},
               {"round", int(UnaryOp::Round), -1, false, true, 0, false},
               {"trunc", int(UnaryOp::Trunc), -1, false, true, 0, false},
               {"rsqrt", int(UnaryOp::Rsqrt), -1, false, true, 4, true},
               {"cbrt", int(UnaryOp::Cbrt), -1, false, true, 4, true},
               {"exp2", int(UnaryOp::Exp2), -1, false, true, 4, true},
               {"expm1", int(UnaryOp::Expm1), -1, false, true, 5, true},
               {"log2", int(UnaryOp::Log2), -1, false, true, 4, false},
               {"log10", int(UnaryOp::Log10), -1, false, true, 4, false},
               {"log1p", int(UnaryOp::Log1p), -1, false, true, 4, false},
               {"tan", int(UnaryOp::Tan), -1, false, true, 4, false},
               {"asin", int(UnaryOp::Asin), -1, false, true, 5, false},
               {"acos", int(UnaryOp::Acos), -1, false, true, 5, false},
               {"atan", int(UnaryOp::Atan), -1, false, true, 4, false},
               {"sinh", int(UnaryOp::Sinh), -1, false, true, 5, true},
               {"cosh", int(UnaryOp::Cosh), -1, false, true, 5, true},
               {"asinh", int(UnaryOp::Asinh), -1, false, true, 4, false},
               {"acosh", int(UnaryOp::Acosh), -1, false, true, 4, false},
               {"atanh", int(UnaryOp::Atanh), -1, false, true, 4, false},
               {"erf", int(UnaryOp::Erf), -1, false, true, 5, false},
               {"erfc", int(UnaryOp::Erfc), -1, false, true, 5, false},
               {"clz", int(UnaryOp::Clz), -1, true, false, 0, false},
               {"ctz", int(UnaryOp::Ctz), -1, true, false, 0, false},
               {"isnan", int(UnaryOp::IsNaN), -1, false, true, 0, false},
               {"isinf", int(UnaryOp::IsInf), -1, false, true, 0, false},
               {"isfinite", int(UnaryOp::IsFinite), -1, false, true, 0, false},
               {"mulhi", -1, int(BinaryOp::MulHi), true, false, 0, false},
               {"pow", -1, int(BinaryOp::Pow), false, true, 5, true},
               {"atan2", -1, int(BinaryOp::Atan2), false, true, 5, false},
               {"copysign", -1, int(BinaryOp::CopySign), false, true, 0, false},
               {"add", -1, int(BinaryOp::Add), true, true, 0, false},
               {"mul", -1, int(BinaryOp::Mul), true, true, 0, false},
               {"min", -1, int(BinaryOp::Min), true, true, 0, false},
               {"max", -1, int(BinaryOp::Max), true, true, 0, false},
               {"and", -1, int(BinaryOp::And), true, false, 0, false},
               {"or", -1, int(BinaryOp::Or), true, false, 0, false},
               {"xor", -1, int(BinaryOp::Xor), true, false, 0, false},
               {"sub", -1, int(BinaryOp::Sub), true, true, 0, false},
               {"div", -1, int(BinaryOp::Div), true, true, 0, false},
               {"rem", -1, int(BinaryOp::Rem), true, true, 0, false},
               {"shl", -1, int(BinaryOp::Shl), true, false, 0, false},
               {"shr", -1, int(BinaryOp::Shr), true, false, 0, false},
               {"eq", -1, int(BinaryOp::Eq), true, true, 0, false},
               {"ne", -1, int(BinaryOp::Ne), true, true, 0, false},
               {"lt", -1, int(BinaryOp::Lt), true, true, 0, false},
               {"le", -1, int(BinaryOp::Le), true, true, 0, false}};

/// Return the type of the results of E on numbers of type T.
static ElementType getResultType(const Entry *E, ElementType T) {
  return E->Binary >= int(BinaryOp::Eq) || E->Unary >= int(UnaryOp::IsNaN)
             ? Bool
             : T;
}

/// Return number I of the values of T that are likely to go wrong.
static Num edge(ElementType T, int64_t I) {
  static const double Reals[EDGES] = {
      0,        -0.0,      1,   -1,      0.5,  1.5,   2.5, -2.5,
      INFINITY, -INFINITY, NAN, 0x1p-24, 3.75, -1e-3, 100, 65504};
  static const int64_t Ints[EDGES - 4] = {0,  1, 2,  -1, 3,  7,
                                          -3, 5, -7, 10, 85, 113};
  uint64_t Top = (uint64_t)1 << (T.getBitWidth() - 1);
  uint64_t Ends[4] = {Top, Top - 1, Top + 1, Top - 2};

  if (isReal(T))
    return Num{0, fit(T, Reals[I])};

  return Num{wrap(T, I < 4 ? Ends[I] : (uint64_t)Ints[I - 4]), 0};
}

/// Return any number of type T. Floats are not too large for functions.
static Num any(ElementType T) {
  long double X = (long double)between(-1000000, 1000000) / (1 << 16);

  return Num{wrap(T, getRandom()), fit(T, X)};
}

static Operands makeOperands(ElementType T) {
  size_t Size = bytes(T, SizeN);
  Operands O = {allocate(Size), allocate(Size), allocate(Size), allocate(Size)};
  uint64_t Least = wrap(T, (uint64_t)1 << (T.getBitWidth() - 1));

  for (int64_t I = 0; I < SizeN; I++) {
    bool IsEdge = I < EDGES * EDGES;
    Num A = IsEdge ? edge(T, I / EDGES) : any(T);
    Num B = IsEdge ? edge(T, I % EDGES) : any(T);
    Num D = B, S = {wrap(T, getRandom() % T.getBitWidth()), 0};

    // These divisions are mistakes of the program.
    if (!isReal(T) && (!D.I || (hasSign(T) && ~D.I == 0 && A.I == Least)))
      D.I = 1;
    if (hasSign(T) && (int64_t)S.I < 0)
      S.I = 0;

    save(O.A, T, I, A);
    save(O.B, T, I, B);
    save(O.Divisor, T, I, isReal(T) ? B : D);
    save(O.Distance, T, I, S);
  }

  return O;
}

/// Return the second operand of E.
static int second(const Entry *E) {
  if (E->Binary == int(BinaryOp::Div) || E->Binary == int(BinaryOp::Rem))
    return 2;
  if (E->Binary == int(BinaryOp::Shl) || E->Binary == int(BinaryOp::Shr))
    return 3;

  return 1;
}

/// Check that the floats in B differ by at most E->tol from WANT, in units
/// of the last digit.
static void checkUlps(const Entry *E, ElementType T, Buffer B, int64_t N,
                      const void *Want) {
  void *Have = allocate(bytes(T, N));
  long double Worst = 0;
  bool Good = CHECK(B.read(Have));

  for (int64_t I = 0; I < N; I++) {
    Num X = load(Have, T, I), Y = load(Want, T, I);

    if (same(T, X, Y, 1e-300))
      continue;
    if (!isfinite(X.F) || !isfinite(Y.F))
      Good = false;
    else
      Worst = fmaxl(Worst, fabsl(X.F - Y.F) / ulp(T, Y.F));
  }

  if (!CHECK(Good && Worst <= E->Tol))
    printf("  %s of type 0x%x, with an error of %.2Lf ulp\n", E->Name,
           T.getAsOpaqueValue(), Worst);
}

static void checkEntry(const Entry *E, ElementType T, Buffer B,
                       const Operands *O) {
  const void *const From[] = {O->A, O->B, O->Divisor, O->Distance};
  ElementType To = getResultType(E, T);
  void *Want = allocate(bytes(To, SizeN));

  // The interface does not order the two zeros.
  bool Zeros =
      E->Binary == int(BinaryOp::Min) || E->Binary == int(BinaryOp::Max);
  double Tol = Zeros ? 1e-300 : E->Tol * epsilon(T);

  for (int64_t I = 0; I < SizeN; I++) {
    Num X = load(O->A, T, I), Y = load(From[second(E)], T, I);

    save(Want, To, I,
         E->Unary >= 0 ? computeUnary((UnaryOp)E->Unary, T, X)
                       : computeBinary((BinaryOp)E->Binary, T, X, Y));
  }

  if (E->IsUlp)
    checkUlps(E, T, B, SizeN, Want);
  else if (!NEAR(B, To, SizeN, Want, isReal(To) ? Tol : 0))
    printf("  %s of type 0x%x\n", E->Name, T.getAsOpaqueValue());
}

/// Run the N entries LIST at once. Return whether that was possible.
static bool runList(ElementType T, const Entry *const *List, int N,
                    const Buffer *In, const Operands *O) {
  Kernel K = Ctx->createKernel();
  Tensor Args[4], NumOuts[MOST];
  Buffer B[MOST];
  bool Good;

  for (int I = 0; I < 4; I++) {
    Args[I] = K.addArgument(T, {SizeN});
    B[I] = In[I];
  }

  for (int I = 0; I < N; I++) {
    ElementType To = getResultType(List[I], T);

    NumOuts[I] = K.addArgument(To, {SizeN});
    B[4 + I] = makeBuffer(To, {SizeN}, nullptr);
  }

  for (int I = 0; I < N; I++) {
    const Entry *E = List[I];

    store(NumOuts[I], E->Unary >= 0 ? unary((UnaryOp)E->Unary, Args[0])
                                    : binary((BinaryOp)E->Binary, Args[0],
                                             Args[second(E)]));
  }

  Good = K.launch({B, size_t(4 + N)});
  if (!Good && N == 1 && isGPU() && T == F64 && List[0]->Tol > 0 &&
      strstr(getLastError(), "cannot compute this function")) {
    skip(List[0]->Name);
  } else if (!Good && N == 1) {
    printf("%s of type 0x%x: %s\n", List[0]->Name, T.getAsOpaqueValue(),
           getLastError());
    Failures++;
  }

  for (int I = 0; I < N; I++) {
    if (Good)
      checkEntry(List[I], T, B[4 + I], O);
    B[4 + I].release();
  }

  return Good;
}

static void allOfType(ElementType T) {
  Operands O = makeOperands(T);
  Buffer In[] = {makeBuffer(T, {SizeN}, O.A), makeBuffer(T, {SizeN}, O.B),
                 makeBuffer(T, {SizeN}, O.Divisor),
                 makeBuffer(T, {SizeN}, O.Distance)};
  const Entry *List[std::size(Entries)];
  int N = 0;

  for (size_t I = 0; I < std::size(Entries); I++) {
    if (isReal(T) ? Entries[I].ForReal : Entries[I].ForInt)
      List[N++] = &Entries[I];
  }

  // One kernel is faster, but only single operations tell what is wrong.
  if (runList(T, List, N, In, &O))
    return;
  for (int I = 0; I < N; I++)
    runList(T, &List[I], 1, In, &O);
}

static void ints() {
  for (size_t I = 0; I < 9; I++)
    allOfType(Types[I]);
}

static void odd() {
  for (size_t I = 13; I < std::size(Types); I++)
    allOfType(Types[I]);
}

static void f16() { allOfType(F16); }

static void bf16() { allOfType(BF16); }

static void f32() { allOfType(F32); }

static void f64() { allOfType(F64); }

/// Functions of many numbers from -LIMIT to LIMIT, also of very small ones.
static void sweep(const Entry *E, float Limit) {
  enum { SizeM = 100003 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, {SizeM});
  float *A = allocate(4 * SizeM), *Want = allocate(4 * SizeM);
  Buffer B;

  for (int I = 0; I < SizeM; I++) {
    A[I] = Limit * (float)(I - SizeM / 2) / (SizeM / 2);
    if (I % 5 == 0)
      A[I] = ldexpf(A[I], -(int)(getRandom() % 40));
    Want[I] = (float)computeUnary((UnaryOp)E->Unary, F32, Num{0, A[I]}).F;
  }

  B = makeBuffer(F32, {SizeM}, A);
  store(X, unary((UnaryOp)E->Unary, X));
  if (RUN(K, B))
    checkUlps(E, F32, B, SizeM, Want);
}

static void sweeps() {
  for (size_t I = 0; I < std::size(Entries); I++) {
    if (Entries[I].Unary == int(UnaryOp::Exp) ||
        Entries[I].Unary == int(UnaryOp::Tanh))
      sweep(&Entries[I], Entries[I].Unary == int(UnaryOp::Exp) ? 110 : 12);
  }
}

/// Convert the type FROM to all others in one kernel.
static void castFrom(ElementType From) {
  Kernel K = Ctx->createKernel();
  void *A = makeOperands(From).A;
  Tensor X = K.addArgument(From, {SizeN}), Y[std::size(Types)];
  Buffer B[1 + std::size(Types)] = {makeBuffer(From, {SizeN}, A)};

  for (size_t I = 0; I < std::size(Types); I++) {
    Y[I] = K.addArgument(Types[I], {SizeN});
    B[I + 1] = makeBuffer(Types[I], {SizeN}, nullptr);
  }
  for (size_t I = 0; I < std::size(Types); I++)
    store(Y[I], cast(X, Types[I]));

  if (!K.launch({B, size_t(1 + std::size(Types))})) {
    printf("casts from 0x%x: %s\n", From.getAsOpaqueValue(), getLastError());
    Failures++;
    return;
  }

  for (size_t I = 0; I < std::size(Types); I++) {
    ElementType To = Types[I];
    void *Have = allocate(bytes(To, SizeN)), *Want = allocate(bytes(To, SizeN));

    CHECK(B[I + 1].read(Have));
    for (int64_t J = 0; J < SizeN; J++) {
      Num V = load(A, From, J);

      // Not every integer type has each float.
      if (isReal(From) && !isReal(To) && !hasReal(To, V.F))
        save(Have, To, J, Num{0, 0});
      else
        save(Want, To, J, computeCast(From, To, V));
    }

    if (!compare(__FILE__, __LINE__, To, SizeN, Have, Want, 0))
      printf("  cast from 0x%x to 0x%x\n", From.getAsOpaqueValue(),
             To.getAsOpaqueValue());
  }
}

static void casts() {
  for (size_t I = 0; I < std::size(Types); I++)
    castFrom(Types[I]);
}

/// A conversion in the middle may lose digits, and this has to stay.
static void chains() {
  static const ElementType Way[][3] = {
      {SI32, SI8, SI32}, {UI8, SI8, SI32}, {SI8, UI8, SI32}, {SI8, SI32, UI64},
      {SI8, UI16, F32},  {F64, F32, F64},  {SI64, F32, F64}, {SI16, Bool, SI16},
      {UI32, SI32, F64}, {F32, BF16, F16}};

  for (size_t I = 0; I < std::size(Way); I++) {
    ElementType From = Way[I][0], By = Way[I][1], To = Way[I][2];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(From, {SizeN});
    Tensor Y = K.addArgument(To, {SizeN});
    void *A = makeOperands(From).A, *Want = allocate(bytes(To, SizeN));
    Buffer B = makeBuffer(To, {SizeN}, nullptr);

    store(Y, cast(cast(X, By), To));
    for (int64_t J = 0; J < SizeN; J++)
      save(Want, To, J,
           computeCast(By, To, computeCast(From, By, load(A, From, J))));

    if (!RUN(K, makeBuffer(From, {SizeN}, A), B) || !EXPECT(B, To, SizeN, Want))
      printf("  cast from 0x%x by 0x%x to 0x%x\n", From.getAsOpaqueValue(),
             By.getAsOpaqueValue(), To.getAsOpaqueValue());
  }
}

/// The same bits in another type, there and back.
static void bits() {
  static const ElementType Pair[][2] = {
      {F32, UI32},
      {SI32, F32},
      {F64, SI64},
      {F16, UI16},
      {BF16, F16},
      {SI8, UI8},
      {ElementType::getUInt(4), ElementType::getSInt(4)}};

  for (size_t I = 0; I < std::size(Pair); I++) {
    ElementType From = Pair[I][0], To = Pair[I][1];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(From, {SizeN});
    Tensor Y = K.addArgument(To, {SizeN});
    Tensor Z = K.addArgument(From, {SizeN});
    void *A = makeOperands(From).A;
    Buffer B[] = {makeBuffer(From, {SizeN}, A),
                  makeBuffer(To, {SizeN}, nullptr),
                  makeBuffer(From, {SizeN}, nullptr)};

    store(Y, bitCast(X, To));
    store(Z, bitCast(bitCast(X, To), From));

    if (!RUN(K, B[0], B[1], B[2]) || !EXPECT(B[1], To, SizeN, A) ||
        !EXPECT(B[2], From, SizeN, A))
      printf("  bits of 0x%x as 0x%x\n", From.getAsOpaqueValue(),
             To.getAsOpaqueValue());
  }
}

/// yo_select with tensors, and with scalars in each place.
static void selects() {
  for (size_t I = 0; I < std::size(Types); I++) {
    ElementType T = Types[I];
    Kernel K = Ctx->createKernel();
    Tensor C = K.addArgument(Bool, {SizeN});
    Tensor X = K.addArgument(T, {SizeN}), Y = K.addArgument(T, {SizeN});
    Tensor Z = K.addArgument(T, {SizeN}), W = K.addArgument(T, {SizeN});
    void *Cond = some(Bool, SizeN), *A = some(T, SizeN), *B = some(T, SizeN);
    void *First = allocate(bytes(T, SizeN)), *Last = allocate(bytes(T, SizeN));
    Buffer Out[] = {makeBuffer(T, {SizeN}, nullptr),
                    makeBuffer(T, {SizeN}, nullptr)};

    store(Z, select(C, X, Y));
    store(W, select(C, X.getInt(1), Y));

    for (int64_t J = 0; J < SizeN; J++) {
      bool Is = load(Cond, Bool, J).I;

      save(First, T, J, load(Is ? A : B, T, J));
      save(Last, T, J, Is ? Num{wrap(T, 1), 1} : load(B, T, J));
    }

    if (!RUN(K, makeBuffer(Bool, {SizeN}, Cond), makeBuffer(T, {SizeN}, A),
             makeBuffer(T, {SizeN}, B), Out[0], Out[1]) ||
        !EXPECT(Out[0], T, SizeN, First) || !EXPECT(Out[1], T, SizeN, Last))
      printf("  select of type 0x%x\n", T.getAsOpaqueValue());
  }
}

/// Constants as operands are simplified in other ways than memory.
static void constants() {
  static const BinaryOp Ops[] = {BinaryOp::Add, BinaryOp::Mul, BinaryOp::Sub,
                                 BinaryOp::Div, BinaryOp::Rem, BinaryOp::And,
                                 BinaryOp::Or,  BinaryOp::Min, BinaryOp::Lt};
  static const int64_t Numbers[] = {0, 1, 2, 7, -1, -4};
  static const ElementType Some3[] = {SI32, UI8, F32};

  for (size_t I = 0; I < std::size(Some3) * std::size(Ops) * std::size(Numbers);
       I++) {
    ElementType T = Some3[I % 3];
    BinaryOp Op = Ops[I / 3 % std::size(Ops)];
    int64_t C = Numbers[I / 3 / std::size(Ops)];
    ElementType To = Op == BinaryOp::Lt ? Bool : T;
    Num Y = {wrap(T, (uint64_t)C), (long double)C};

    if (isReal(T) ? Op == BinaryOp::And || Op == BinaryOp::Or
                  : C == 0 && (Op == BinaryOp::Div || Op == BinaryOp::Rem))
      continue;

    Kernel K = Ctx->createKernel();
    Tensor A = K.addArgument(T, {37}), Z = K.addArgument(To, {37});
    void *Data = some(T, 37), *Want = allocate(bytes(To, 37));
    Buffer B = makeBuffer(To, {37}, nullptr);

    store(Z, binary(Op, A, A.getInt(C)));
    for (int64_t J = 0; J < 37; J++)
      save(Want, To, J, computeBinary(Op, T, load(Data, T, J), Y));

    if (!RUN(K, makeBuffer(T, {37}, Data), B) ||
        !NEAR(B, To, 37, Want, Op == BinaryOp::Min && isReal(T) ? 1e-300 : 0))
      printf("  operation %d of type 0x%x with %lld\n", int(Op),
             T.getAsOpaqueValue(), (long long)C);
  }
}

/// Integers of up to 128 bits.
static void wide() {
  static const BinaryOp Ops[] = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul,
                                 BinaryOp::Div, BinaryOp::Rem, BinaryOp::Xor,
                                 BinaryOp::Max};
  enum { SizeM = 19 };
  __int128 A[SizeM], B[SizeM], Have[SizeM];

  for (int I = 0; I < SizeM; I++) {
    A[I] = (__int128)((unsigned __int128)getRandom() << 64 | getRandom());
    B[I] = (__int128)(int64_t)getRandom() * (I % 2 ? 1 : 1 << 20) | 1;
  }

  for (size_t I = 0; I < std::size(Ops); I++) {
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(ElementType::getSInt(128), {SizeM});
    Tensor Y = K.addArgument(ElementType::getSInt(128), {SizeM});
    Tensor Z = K.addArgument(ElementType::getSInt(128), {SizeM});
    Buffer C = makeBuffer(ElementType::getSInt(128), {SizeM}, nullptr);
    bool Good = true;

    store(Z, binary(Ops[I], X, Y));
    if (!RUN(K, makeBuffer(ElementType::getSInt(128), {SizeM}, A),
             makeBuffer(ElementType::getSInt(128), {SizeM}, B), C))
      continue;

    CHECK(C.read(Have));
    for (int J = 0; J < SizeM; J++) {
      unsigned __int128 P = (unsigned __int128)A[J];
      unsigned __int128 Q = (unsigned __int128)B[J];
      __int128 Want[] = {(__int128)(P + Q),
                         (__int128)(P - Q),
                         (__int128)(P * Q),
                         A[J] / B[J],
                         A[J] % B[J],
                         A[J] ^ B[J],
                         A[J] > B[J] ? A[J] : B[J]};

      Good &= Have[J] == Want[I];
    }

    if (!CHECK(Good))
      printf("  operation %d with 128 bits\n", int(Ops[I]));
  }
}

/// Large floats, where the device computes with them.
static void f80() {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F80, {5});

  CHECK(sizeof(long double) == 16);
  store(X, add(X, X));
  if (!K.compile()) {
    CHECK(strstr(getLastError(), "no instructions"));
    skip("F80");
    return;
  }

  allOfType(F80);
}

/// Return a kernel that casts from T to TO.
static Kernel caster(ElementType T, ElementType To) {
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(T, {SizeN}), Y = K.addArgument(To, {SizeN});

  store(Y, cast(X, To));

  return K;
}

/// Every device moves the small floats, but only some convert them.
static void small() {
  static const ElementType All[] = {
      F8E5M2,    F8E4M3,   F8E3M4,   F8E4M3FN,      F8E5M2FNUZ, F8E4M3FNUZ,
      F8E8M0FNU, F6E3M2FN, F6E2M3FN, F8E4M3B11FNUZ, F4E2M1FN};

  for (size_t I = 0; I < std::size(All); I++) {
    ElementType T = All[I], U = ElementType::getUInt(T.getBitWidth());
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(T, {SizeN}), Y = K.addArgument(T, {SizeN});
    Tensor Z = K.addArgument(U, {SizeN}), E = K.createAxis(SizeN);
    Tensor C = K.createConstant(T, {SizeN}, some(U, SizeN));
    void *A = some(U, SizeN), *Both = allocate(bytes(U, SizeN)),
         *Turned = allocate(bytes(U, SizeN));
    Buffer B = makeBuffer(T, {SizeN}, nullptr),
           D = makeBuffer(U, {SizeN}, nullptr);

    Tensor Half = lt(E, E.getInt(SizeN / 2));
    store(Y(E), select(Half, X(E), X.getInt(1)));
    store(Z(E), bitNot(bitCast(X(E), U)));
    CHECK(C && C.getElementType() == T);

    if (!RUN(K, makeBuffer(T, {SizeN}, A), B, D))
      continue;
    CHECK(B.read(Both));
    for (int64_t J = 0; J < SizeN; J++) {
      save(Turned, U, J, Num{~load(A, U, J).I, 0});
      if (J < SizeN / 2 && load(Both, U, J).I != load(A, U, J).I)
        CHECK(!"an element changed");
    }
    EXPECT(D, U, SizeN, Turned);

    K = caster(T, F32);
    if (!K.compile())
      CHECK(strstr(getLastError(), "no instructions"));
    K = Ctx->createKernel();
    X = K.addArgument(T, {SizeN});
    store(X, add(X, X));
    CHECK(!K.compile() && strstr(getLastError(), "only casts"));
  }

  // No device here computes with 128 bits.
  if (!caster(F128, F64).compile())
    CHECK(strstr(getLastError(), "no instructions"));
}

/// A product and a sum with a single rounding, and bounds.
static void joined() {
  enum { SizeM = 4099 };
  static const ElementType All[] = {F32, F64};

  for (size_t I = 0; I < std::size(All); I++) {
    ElementType T = All[I];
    Kernel K = Ctx->createKernel();
    Tensor X = K.addArgument(T, {SizeM}), Y = K.addArgument(T, {SizeM});
    Tensor Z = K.addArgument(T, {SizeM}), W = K.addArgument(T, {SizeM});
    void *A = allocate(bytes(T, SizeM)), *B = allocate(bytes(T, SizeM));
    void *P = allocate(bytes(T, SizeM)), *Q = allocate(bytes(T, SizeM));
    Buffer C = makeBuffer(T, {SizeM}, nullptr),
           D = makeBuffer(T, {SizeM}, nullptr);

    store(Z, fma(X, Y, X.getFloat(-1)));
    store(W, clamp(X, X.getFloat(-2), X.getFloat(3)));

    for (int64_t J = 0; J < SizeM; J++) {
      Num U = any(T), V = any(T);
      long double Exact = T == F64 ? fma((double)U.F, (double)V.F, -1)
                                   : fmaf((float)U.F, (float)V.F, -1);

      save(A, T, J, U);
      save(B, T, J, V);
      save(P, T, J, Num{0, Exact});
      save(Q, T, J, Num{0, fminl(fmaxl(U.F, -2), 3)});
    }

    if (RUN(K, makeBuffer(T, {SizeM}, A), makeBuffer(T, {SizeM}, B), C, D)) {
      EXPECT(C, T, SizeM, P);
      EXPECT(D, T, SizeM, Q);
    }
  }
}

MAIN(TEST(f80), TEST(small), TEST(joined), TEST(ints), TEST(odd), TEST(f16),
     TEST(bf16), TEST(f32), TEST(f64), TEST(sweeps), TEST(casts), TEST(chains),
     TEST(bits), TEST(selects), TEST(constants), TEST(wide))
