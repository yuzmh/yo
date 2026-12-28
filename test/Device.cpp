//===- Device.cpp - Contexts, buffers and saved kernels -------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "test.h"

/// X[I] = X[I] * 3 + 1 for \p N numbers.
static Kernel makeScale(Context &C, int64_t N) {
  Kernel K = C.createKernel();
  Tensor X = K.addArgument(SI32, {N}), I = K.createAxis(N);
  store(X(I), X(I) * 3 + 1);
  return K;
}

static void info() {
  DeviceInfo Info = Ctx->getDeviceInfo();
  CHECK(!Info.Name.empty() && !Info.Chip.empty());
  CHECK(Info.IsGPU == isGPU() && Info.NumCores > 0 && Info.VectorBits > 0);
  CHECK(Info.MemoryBytes > (size_t(64) << 20));
  CHECK(isGPU() == (Ctx->getNativeQueue() != nullptr));

  CHECK(getNumDevices("cpu") == 1 && !getNumDevices("toaster"));
  CHECK(!isGPU() || getNumDevices("rocm") > 0);

  CHECK(Ctx->supportsType(F32) && Ctx->supportsType(SI64) &&
        Ctx->supportsType(Bool));
  CHECK(!Ctx->supportsType(F128) && !Ctx->supportsType(ElementType()));
}

/// Any number of threads computes the same.
static void threads() {
  enum { N = 300'000 };
  std::vector<int32_t> Want(N);
  for (int I = 0; I < N; ++I)
    Want[size_t(I)] = 3 * I + 1;
  for (unsigned Count : {1u, 2u, 3u, 1000u}) {
    ContextOptions Options;
    Options.NumThreads = Count;
    Options.UseDiskCache = false;
    auto C = Context::create(Device, Options);
    if (!CHECK(C))
      return;
    if (!isGPU())
      CHECK(C->getDeviceInfo().NumCores <= Count);
    Kernel K = makeScale(*C, N);
    Buffer B = C->createBuffer(SI32, {N});
    std::vector<int32_t> Data(N);
    for (int Time = 0; Time < 20; ++Time) {
      for (int I = 0; I < N; ++I)
        Data[size_t(I)] = I;
      CHECK(B.write(Data.data()) && K(B) && B.read(Data.data()));
      CHECK(Data == Want);
    }
    CHECK(C->wait() && C->isIdle());
  }
}

static void parts() {
  int32_t Data[6][16], Out[6][16];
  for (int I = 0; I < 96; ++I)
    Data[I / 16][I % 16] = I;
  Buffer A = makeBuffer(SI32, {6, 16}, Data);
  Buffer B = makeBuffer(SI32, {6, 16}, nullptr);
  CHECK(A.getElementType() == SI32 && A.getRank() == 2 &&
        A.getDimSize(1) == 16);
  CHECK(A.getDimSize(2) == -1 && A.getDimSize(-1) == -1 &&
        Buffer().getRank() == -1);
  CHECK(A.getDevicePointer() &&
        (isGPU() || A.getData() == A.getDevicePointer()));

  CHECK(B.fill(0xff) && B.read(Out));
  CHECK(Out[0][0] == -1 && Out[5][15] == -1);
  CHECK(B.copyFrom(A) && B.read(Out) && !memcmp(Data, Out, sizeof(Data)));

  // Rows 1 and 2 of A become rows 3 and 4 of B.
  CHECK(B.copyFrom(A, 64, 3 * 64, 2 * 64));
  int32_t Few[2] = {70, 80};
  CHECK(B.write(Few, 5 * 64 + 8, sizeof(Few)));
  CHECK(B.read(Out, 3 * 64, 3 * 64));
  CHECK(Out[0][0] == 16 && Out[1][15] == 47);
  CHECK(Out[2][1] == 81 && Out[2][2] == 70 && Out[2][3] == 80);

  // Mistakes.
  CHECK(!B.write(Few, sizeof(Data) - 4, sizeof(Few)));
  CHECK(!B.read(Out, sizeof(Data) + 1, 0));
  CHECK(!B.read(Out, 8, SIZE_MAX));
  CHECK(!B.write(nullptr) && !Buffer().fill(0) && !B.copyFrom(Buffer()));
  CHECK(!A.copyFrom(A, 0, 32, 64));
  CHECK(A.copyFrom(A, 0, 64, 64) && A.read(Out) && Out[1][3] == 3);
  A.release(), B.release();
}

static void slices() {
  enum { N = 64 };
  std::vector<int32_t> Data(4 * N);
  for (int I = 0; I < 4 * N; ++I)
    Data[size_t(I)] = I;
  Buffer All = makeBuffer(SI32, {4, N}, Data.data());
  Buffer Part = All.slice(1, 2);
  if (!CHECK(Part))
    return;
  CHECK(Part.getDimSize(0) == 2 && Part.getDimSize(1) == N &&
        Part.getSizeInBytes() == 8 * N);

  // A kernel changes only the part.
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(SI32, {2, N});
  store(X, -X);
  RUN(K, Part);
  for (int I = N; I < 3 * N; ++I)
    Data[size_t(I)] = -I;
  EXPECT(All, SI32, 4 * N, Data.data());

  // Two parts may be arguments of one launch, unless they overlap.
  Kernel Copy = Ctx->createKernel();
  Tensor From = Copy.addArgument(SI32, {2, N}),
         To = Copy.addArgument(SI32, {2, N});
  store(To, From);
  Buffer Last = All.slice(2, 2), First = All.slice(0, 2);
  RUN(Copy, First, Last);
  CHECK(!Copy.launch({Part, Last}));
  for (int I = 0; I < 2 * N; ++I)
    Data[size_t(I + 2 * N)] = Data[size_t(I)];
  EXPECT(All, SI32, 4 * N, Data.data());

  CHECK(!All.slice(3, 2) && !All.slice(-1, 1) && !All.slice(0, 0));
  CHECK(!All.slice(1, INT64_MAX));
  Buffer Bytes = Ctx->createBuffer(UI8, {100});
  CHECK(!Bytes.slice(1, 5) && Bytes.slice(64, 36));
  Buffer Bits = Ctx->createBuffer(Bool, {1024});
  CHECK(!Bits.slice(8, 8) && Bits.slice(512, 8).getSizeInBytes() == 1);
  Part.release();
  EXPECT(All, SI32, 4 * N, Data.data());
}

static void wrapped() {
  enum { N = 1000 };
  // The memory of another buffer stands for that of the caller.
  Buffer Owner = Ctx->createBuffer(SI32, {N});
  Buffer B = Ctx->wrapMemory(SI32, {N}, Owner.getDevicePointer());
  std::vector<int32_t> Data(N, 5), Want(N, 16);
  CHECK(B && Owner.write(Data.data()));
  RUN(makeScale(*Ctx, N), B);
  B.release();
  EXPECT(Owner, SI32, N, Want.data());
  auto *Odd = static_cast<char *>(Owner.getDevicePointer()) + 4;
  CHECK(!Ctx->wrapMemory(SI32, {N}, Odd) &&
        !Ctx->wrapMemory(SI32, {N}, nullptr));
}

static void saved() {
  enum { N = 500 };
  // This one has a constant, temporary memory, a loop and several steps.
  float Weights[N];
  std::vector<float> Data(N), Have(N);
  for (int I = 0; I < N; ++I)
    Weights[I] = float(I % 5), Data[size_t(I)] = float(I);
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(F32, {N}), Y = K.addArgument(F32, {N});
  Tensor W = K.createConstant(F32, {N}, Weights);
  Tensor V = K.createVariable(F32, {N});
  store(V, X * W);
  K.loop(3, [&](Tensor) {
    Tensor I = K.createAxis(N);
    store(V(I), V(I) + V(K.getInt(Index, N - 1) - I));
  });
  store(Y, V + K.getFloat(F32, 0.5));
  CHECK(!K.getNumSteps() && K.str().find("yo.") != std::string::npos);

  std::vector<char> Bytes = K.save();
  if (!CHECK(!Bytes.empty()))
    return;
  CHECK(K.getNumSteps() > 1 && K.getTempSizeInBytes() >= sizeof(Weights));
  Buffer In = makeBuffer(F32, {N}, Data.data());
  Buffer Out = makeBuffer(F32, {N}, nullptr);
  RUN(K, In, Out);
  CHECK(Out.read(Have.data()));

  auto Other = Context::create(Device);
  Kernel Again = Other->loadKernel(Bytes);
  if (!CHECK(Again)) {
    printf("%s\n", getLastError());
    return;
  }
  CHECK(Again.getNumSteps() == K.getNumSteps() && Again.save() == Bytes);
  Buffer A = Other->createBuffer(F32, {N}), B = Other->createBuffer(F32, {N});
  std::vector<float> Loaded(N);
  CHECK(A.write(Data.data()) && Again(A, B) && B.read(Loaded.data()));
  CHECK(Loaded == Have);
  CHECK(!Again.launch({A}) && !Again.launch({B, B}));
  CHECK(!Again.createAxis(3));

  // Any damage is found.
  for (size_t At = 0; At < Bytes.size(); At += Bytes.size() / 97 + 1) {
    std::vector<char> Bad = Bytes;
    Bad[At] = char(Bad[At] ^ 4);
    CHECK(!Other->loadKernel(Bad));
    Bad.resize(At);
    CHECK(!Other->loadKernel(Bad));
  }
}

/// What objects tell about themselves.
static void queries() {
  Kernel K = Ctx->createKernel();
  CHECK(K.getName().empty() && !K.getNumArguments() && !K.getArgument(0));
  Tensor A = K.addArgument(SI32, {3, 5}), B = K.addArgument(F32);
  CHECK(K.getNumArguments() == 2 && K.getArgument(1).getElementType() == F32);
  CHECK(A.getShape().size() == 2 && A.getShape()[1] == 5);
  CHECK(A.getNumElements() == 15 && B.getNumElements() == 1);
  CHECK(!Tensor().getNumElements() && !Tensor().getShape().size());
  Buffer M = Ctx->createBuffer(Bool, {4, 9});
  CHECK(M.getNumElements() == 36 && M.getShape()[0] == 4);

  // An argument is the same memory, whatever way it is found.
  store(K.getArgument(0), K.getInt(SI32, 7));
  std::vector<int32_t> Want(15, 7);
  Buffer Out = makeBuffer(SI32, {3, 5}, nullptr);
  RUN(K, Out, makeBuffer(F32, {}, Want.data()));
  EXPECT(Out, SI32, 15, Want.data());

  Kernel Bad = Ctx->createKernel();
  Bad.setName("scale");
  store(Bad.addArgument(F32, {2}), Bad.getInt(SI32, 1));
  CHECK(!Bad.compile() && Bad.getName() == "scale");
  CHECK(!strncmp(getLastError(), "scale: a value has", 18));

  CHECK(SI32.str() == "si32" && Bool.str() == "ui1" && BF16.str() == "bf16");
  CHECK(Index.str() == "index" && ElementType().str() == "invalid");
  CHECK(F8E4M3FN.str() == "f8E4M3FN");
  CHECK(SI8.isSignedInteger() && UI8.isUnsignedInteger() && !F32.isInteger());
}

/// Memory that was given back is not used again.
static void trimmed() {
  enum { N = 700'000 };
  Kernel K = Ctx->createKernel();
  Tensor X = K.addArgument(SI64, {N}), I = K.createAxis(N), J = K.createAxis(N);
  Tensor V = bind(X(I) * 3, {I});
  store(X(J), V(J) + V(K.getInt(Index, N - 1) - J));
  std::vector<int64_t> Data(N, 1), Want(N, 6);
  for (int Time = 0; Time < 3; ++Time) {
    Buffer B = makeBuffer(SI64, {N}, Data.data());
    RUN(K, B);
    Ctx->trim();
    EXPECT(B, SI64, N, Want.data());
    CHECK(B.write(Data.data()));
    RUN(K, B);
    EXPECT(B, SI64, N, Want.data());
    B.release();
    Ctx->trim();
  }
}

MAIN(TEST(info), TEST(threads), TEST(parts), TEST(slices), TEST(wrapped),
     TEST(saved), TEST(queries), TEST(trimmed))
