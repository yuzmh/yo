//===- Core.cpp - C interface ---------------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo-c/Core.h"
#include "yo/Impl.h"
#include "yo/Yo.h"
#include <cstdlib>
#include <cstring>

using namespace yo;

//===----------------------------------------------------------------------===//
// Conversions between references and handles
//===----------------------------------------------------------------------===//

static Context *unwrap(YoContextRef C) {
  return reinterpret_cast<Context *>(C);
}

#define YO_CONVERSIONS(HANDLE, REF)                                            \
  static HANDLE unwrap(REF R) {                                                \
    return HANDLE(reinterpret_cast<detail::HANDLE##Impl *>(R));                \
  }                                                                            \
  static REF wrap(HANDLE H) { return reinterpret_cast<REF>(H.getImpl()); }
YO_CONVERSIONS(Buffer, YoBufferRef)
YO_CONVERSIONS(Function, YoFunctionRef)
YO_CONVERSIONS(Tensor, YoTensorRef)
#undef YO_CONVERSIONS

static Kernel unwrapKernel(YoFunctionRef K) {
  return Kernel(unwrap(K).getImpl());
}

static ElementType unwrap(YoType Ty) { return ElementType::getFromRaw(Ty); }

/// A handle is only a pointer, so that lists of them need no copy.
template <typename Handle, typename Ref>
static ListRef<Handle> unwrap(const Ref *List, unsigned Size) {
  static_assert(sizeof(Handle) == sizeof(Ref) &&
                std::is_trivially_copyable_v<Handle>);
  return {reinterpret_cast<const Handle *>(List), Size};
}

static UnaryOp unwrap(YoUnaryOp Op) {
  static_assert(int(YoIsFinite) == int(UnaryOp::IsFinite));
  return UnaryOp(Op);
}

static BinaryOp unwrap(YoBinaryOp Op) {
  static_assert(int(YoLe) == int(BinaryOp::Le));
  return BinaryOp(Op);
}

static_assert(int(YoE2M1FNTypeKind) == int(ElementType::E2M1FN));
static_assert(YO_MAX_RANK == MaxRank);

//===----------------------------------------------------------------------===//
// Contexts and buffers
//===----------------------------------------------------------------------===//

const char *YoGetLastError(void) { return getLastError(); }

YoContextRef YoContextCreate(const char *Name) {
  return reinterpret_cast<YoContextRef>(Context::create(Name).release());
}

YoContextRef YoContextCreateWithOptions(const char *Name,
                                        const YoContextOptions *Options) {
  ContextOptions All;
  if (Options) {
    All.NumThreads = Options->NumThreads;
    All.UseDiskCache = !Options->NoDiskCache;
  }
  return reinterpret_cast<YoContextRef>(Context::create(Name, All).release());
}

unsigned YoGetNumDevices(const char *Kind) { return getNumDevices(Kind); }

void YoContextDispose(YoContextRef C) { delete unwrap(C); }

YoBool YoContextWait(YoContextRef C) { return !unwrap(C)->wait(); }

YoBool YoContextIsIdle(YoContextRef C) { return unwrap(C)->isIdle(); }

void YoContextTrim(YoContextRef C) { unwrap(C)->trim(); }

/// Copy as much of \p From as there is room for.
template <size_t N>
static void copyText(char (&To)[N], const std::string &From) {
  To[From.copy(To, N - 1)] = 0;
}

void YoContextGetDevice(YoContextRef C, YoDeviceInfo *Info) {
  DeviceInfo All = unwrap(C)->getDevice();
  copyText(Info->Name, All.Name);
  copyText(Info->Chip, All.Chip);
  Info->IsGPU = All.IsGPU;
  Info->NumCores = All.NumCores;
  Info->VectorBits = All.VectorBits;
  Info->L1Bytes = All.L1Bytes;
  Info->L2Bytes = All.L2Bytes;
  Info->L3Bytes = All.L3Bytes;
  Info->MemoryBytes = All.MemoryBytes;
}

YoBool YoContextSupportsType(YoContextRef C, YoType Ty) {
  return unwrap(C)->supports(unwrap(Ty));
}

void *YoContextGetNativeQueue(YoContextRef C) {
  return unwrap(C)->getNativeQueue();
}

YoBufferRef YoCreateBuffer(YoContextRef C, YoType Ty, const int64_t *Shape,
                           unsigned Rank) {
  return wrap(unwrap(C)->createBuffer(unwrap(Ty), {Shape, Rank}));
}

YoBufferRef YoWrapMemory(YoContextRef C, YoType Ty, const int64_t *Shape,
                         unsigned Rank, void *Memory) {
  return wrap(unwrap(C)->wrapMemory(unwrap(Ty), {Shape, Rank}, Memory));
}

YoBufferRef YoSliceBuffer(YoBufferRef B, int64_t First, int64_t Count) {
  return wrap(unwrap(B).slice(First, Count));
}

void YoDisposeBuffer(YoBufferRef B) { unwrap(B).release(); }

YoBool YoWriteBuffer(YoBufferRef B, const void *Source) {
  return !unwrap(B).write(Source);
}

YoBool YoReadBuffer(YoBufferRef B, void *Target) {
  return !unwrap(B).read(Target);
}

YoBool YoWriteBufferPart(YoBufferRef B, const void *Source, size_t Offset,
                         size_t Size) {
  return !unwrap(B).write(Source, Offset, Size);
}

YoBool YoReadBufferPart(YoBufferRef B, void *Target, size_t Offset,
                        size_t Size) {
  return !unwrap(B).read(Target, Offset, Size);
}

YoBool YoCopyBuffer(YoBufferRef B, size_t Offset, YoBufferRef Source,
                    size_t SourceOffset, size_t Size) {
  return !unwrap(B).copy(unwrap(Source), SourceOffset, Offset, Size);
}

YoBool YoFillBuffer(YoBufferRef B, uint8_t Byte) {
  return !unwrap(B).fill(Byte);
}

YoType YoGetBufferType(YoBufferRef B) { return unwrap(B).getType().getRaw(); }

int YoGetBufferRank(YoBufferRef B) { return unwrap(B).getRank(); }

int64_t YoGetBufferDim(YoBufferRef B, int I) { return unwrap(B).getDim(I); }

int64_t YoGetBufferNumElements(YoBufferRef B) {
  return unwrap(B).getNumElements();
}

size_t YoGetBufferSize(YoBufferRef B) { return unwrap(B).getSize(); }

void *YoGetBufferData(YoBufferRef B) { return unwrap(B).getData(); }

void *YoGetBufferDevicePointer(YoBufferRef B) {
  return unwrap(B).getDevicePointer();
}

//===----------------------------------------------------------------------===//
// Functions and kernels
//===----------------------------------------------------------------------===//

YoFunctionRef YoCreateFunction(YoContextRef C) {
  return wrap(unwrap(C)->createFunction());
}

YoFunctionRef YoCreateKernel(YoContextRef C) {
  return wrap(unwrap(C)->createKernel());
}

YoTensorRef YoAddArgument(YoFunctionRef F, YoType Ty, const int64_t *Shape,
                          unsigned Rank) {
  return wrap(unwrap(F).addArgument(unwrap(Ty), {Shape, Rank}));
}

unsigned YoGetNumArguments(YoFunctionRef F) {
  return unwrap(F).getNumArguments();
}

YoTensorRef YoGetArgument(YoFunctionRef F, unsigned I) {
  return wrap(unwrap(F).getArgument(I));
}

void YoSetFunctionName(YoFunctionRef F, const char *Name) {
  unwrap(F).setName(Name ? Name : "");
}

const char *YoGetFunctionName(YoFunctionRef F) {
  detail::FunctionImpl *Impl = unwrap(F).getImpl();
  return Impl ? Impl->Name.c_str() : "";
}

YoTensorRef YoCreateConstant(YoFunctionRef F, YoType Ty, const int64_t *Shape,
                             unsigned Rank, const void *Data) {
  return wrap(unwrap(F).createConstant(unwrap(Ty), {Shape, Rank}, Data));
}

YoTensorRef YoCreateInt(YoFunctionRef F, YoType Ty, int64_t V) {
  return wrap(unwrap(F).getInt(unwrap(Ty), V));
}

YoTensorRef YoCreateReal(YoFunctionRef F, YoType Ty, double V) {
  return wrap(unwrap(F).getFloat(unwrap(Ty), V));
}

YoTensorRef YoCreateAxis(YoFunctionRef F, int64_t Size) {
  return wrap(unwrap(F).createAxis(Size));
}

void YoSetResult(YoFunctionRef F, YoTensorRef V) {
  unwrap(F).setResult(unwrap(V));
}

YoTensorRef YoBuildCall(YoFunctionRef F, const YoTensorRef *Args,
                        unsigned NumArgs) {
  return wrap(unwrap(F).call(unwrap<Tensor>(Args, NumArgs)));
}

int64_t YoCreateDynamicSize(YoFunctionRef K) {
  return unwrapKernel(K).createDynamicSize();
}

YoBool YoIsDynamicSize(int64_t Size) { return isDynamicSize(Size); }

YoTensorRef YoGetSizeValue(YoFunctionRef K, int64_t Size) {
  return wrap(unwrapKernel(K).getSizeValue(Size));
}

YoTensorRef YoCreateVariable(YoFunctionRef K, YoType Ty, const int64_t *Shape,
                             unsigned Rank) {
  return wrap(unwrapKernel(K).createVariable(unwrap(Ty), {Shape, Rank}));
}

YoTensorRef YoBeginLoop(YoFunctionRef K, int64_t Count) {
  return wrap(unwrapKernel(K).beginLoop(Count));
}

void YoEndLoop(YoFunctionRef K) { unwrapKernel(K).endLoop(); }

YoTensorRef YoBeginWhile(YoFunctionRef K, YoTensorRef Condition,
                         int64_t MaxCount) {
  return wrap(unwrapKernel(K).beginWhile(unwrap(Condition), MaxCount));
}

void YoEndLoopWhile(YoFunctionRef K, YoTensorRef Condition) {
  unwrapKernel(K).endLoopWhile(unwrap(Condition));
}

void YoBeginIf(YoFunctionRef K, YoTensorRef Condition) {
  unwrapKernel(K).beginIf(unwrap(Condition));
}

void YoBeginElse(YoFunctionRef K) { unwrapKernel(K).beginElse(); }

void YoEndIf(YoFunctionRef K) { unwrapKernel(K).endIf(); }

YoBool YoCompileKernel(YoFunctionRef K) { return !unwrapKernel(K).compile(); }

YoBool YoLaunchKernel(YoFunctionRef K, const YoBufferRef *Args,
                      unsigned NumArgs) {
  return !unwrapKernel(K).launch(unwrap<Buffer>(Args, NumArgs));
}

/// Return a copy of \p Size bytes for the caller, followed by a zero.
static char *copyBytes(const char *Bytes, size_t Size) {
  auto *Copy = static_cast<char *>(malloc(Size + 1));
  if (Copy) {
    memcpy(Copy, Bytes, Size);
    Copy[Size] = 0;
  }
  return Copy;
}

void YoDisposeMemory(void *Memory) { free(Memory); }

char *YoPrintTypeToString(YoType Ty) {
  std::string Text = unwrap(Ty).getText();
  return copyBytes(Text.data(), Text.size());
}

char *YoPrintFunctionToString(YoFunctionRef F) {
  std::string Text = unwrap(F).getText();
  return copyBytes(Text.data(), Text.size());
}

void *YoSaveKernel(YoFunctionRef K, size_t *Size) {
  std::vector<char> Bytes = unwrapKernel(K).save();
  *Size = Bytes.size();
  return Bytes.empty() ? nullptr : copyBytes(Bytes.data(), Bytes.size());
}

YoFunctionRef YoLoadKernel(YoContextRef C, const void *Bytes, size_t Size) {
  return wrap(unwrap(C)->loadKernel({static_cast<const char *>(Bytes), Size}));
}

unsigned YoGetNumSteps(YoFunctionRef K) {
  return unwrapKernel(K).getNumSteps();
}

size_t YoGetTempSize(YoFunctionRef K) { return unwrapKernel(K).getTempSize(); }

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

YoType YoTypeOf(YoTensorRef A) { return unwrap(A).getType().getRaw(); }

int YoGetRank(YoTensorRef A) { return unwrap(A).getRank(); }

int64_t YoGetDim(YoTensorRef A, int I) { return unwrap(A).getDim(I); }

int64_t YoGetNumElements(YoTensorRef A) { return unwrap(A).getNumElements(); }

YoTensorRef YoConstInt(YoTensorRef Like, int64_t V) {
  return wrap(unwrap(Like).getInt(V));
}

YoTensorRef YoConstReal(YoTensorRef Like, double V) {
  return wrap(unwrap(Like).getFloat(V));
}

YoTensorRef YoBuildUnary(YoUnaryOp Op, YoTensorRef A) {
  return wrap(unary(unwrap(Op), unwrap(A)));
}

YoTensorRef YoBuildBinary(YoBinaryOp Op, YoTensorRef A, YoTensorRef B) {
  return wrap(binary(unwrap(Op), unwrap(A), unwrap(B)));
}

YoTensorRef YoBuildSelect(YoTensorRef Condition, YoTensorRef A, YoTensorRef B) {
  return wrap(select(unwrap(Condition), unwrap(A), unwrap(B)));
}

YoTensorRef YoBuildFMA(YoTensorRef A, YoTensorRef B, YoTensorRef C) {
  return wrap(fma(unwrap(A), unwrap(B), unwrap(C)));
}

YoTensorRef YoBuildCast(YoTensorRef A, YoType Ty) {
  return wrap(cast(unwrap(A), unwrap(Ty)));
}

YoTensorRef YoBuildBitCast(YoTensorRef A, YoType Ty) {
  return wrap(bitCast(unwrap(A), unwrap(Ty)));
}

YoTensorRef YoBuildAt(YoTensorRef A, const YoTensorRef *Positions,
                      unsigned NumPositions) {
  return wrap(unwrap(A).at(unwrap<Tensor>(Positions, NumPositions)));
}

YoTensorRef YoBuildBind(YoTensorRef V, const YoTensorRef *Axes,
                        unsigned NumAxes) {
  return wrap(bind(unwrap(V), unwrap<Tensor>(Axes, NumAxes)));
}

YoTensorRef YoBuildReduce(YoBinaryOp Op, YoTensorRef V, const YoTensorRef *Axes,
                          unsigned NumAxes) {
  return wrap(reduce(unwrap(Op), unwrap(V), unwrap<Tensor>(Axes, NumAxes)));
}

void YoBuildStore(YoTensorRef Place, YoTensorRef V) {
  store(unwrap(Place), unwrap(V));
}

void YoBuildUpdate(YoBinaryOp Op, YoTensorRef Place, YoTensorRef V) {
  update(unwrap(Op), unwrap(Place), unwrap(V));
}

void YoBuildStoreIf(YoTensorRef Condition, YoTensorRef Place, YoTensorRef V) {
  storeIf(unwrap(Condition), unwrap(Place), unwrap(V));
}

void YoBuildUpdateIf(YoBinaryOp Op, YoTensorRef Condition, YoTensorRef Place,
                     YoTensorRef V) {
  updateIf(unwrap(Op), unwrap(Condition), unwrap(Place), unwrap(V));
}
