//===- Core.cpp - C interface ---------------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo-c/Core.h"
#include "yo/Yo.h"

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
static ListRef<Handle> unwrap(Ref *List, unsigned Size) {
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

//===----------------------------------------------------------------------===//
// Contexts and buffers
//===----------------------------------------------------------------------===//

const char *YoGetLastError(void) { return getLastError(); }

YoContextRef YoContextCreate(const char *Name) {
  return reinterpret_cast<YoContextRef>(Context::create(Name).release());
}

void YoContextDispose(YoContextRef C) { delete unwrap(C); }

YoBool YoContextWait(YoContextRef C) { return !unwrap(C)->wait(); }

YoBufferRef YoCreateBuffer(YoContextRef C, YoType Ty, const int64_t *Shape,
                           unsigned Rank) {
  return wrap(unwrap(C)->createBuffer(unwrap(Ty), {Shape, Rank}));
}

void YoDisposeBuffer(YoBufferRef B) { unwrap(B).release(); }

YoBool YoWriteBuffer(YoBufferRef B, const void *Source) {
  return !unwrap(B).write(Source);
}

YoBool YoReadBuffer(YoBufferRef B, void *Target) {
  return !unwrap(B).read(Target);
}

size_t YoGetBufferSize(YoBufferRef B) { return unwrap(B).getSize(); }

void *YoGetBufferData(YoBufferRef B) { return unwrap(B).getData(); }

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

YoTensorRef YoCreateConstant(YoFunctionRef F, YoType Ty, const int64_t *Shape,
                             unsigned Rank, const void *Data) {
  return wrap(unwrap(F).createConstant(unwrap(Ty), {Shape, Rank}, Data));
}

YoTensorRef YoCreateAxis(YoFunctionRef F, int64_t Size) {
  return wrap(unwrap(F).createAxis(Size));
}

void YoSetResult(YoFunctionRef F, YoTensorRef V) {
  unwrap(F).setResult(unwrap(V));
}

YoTensorRef YoBuildCall(YoFunctionRef F, YoTensorRef *Args, unsigned NumArgs) {
  return wrap(unwrap(F).call(unwrap<Tensor>(Args, NumArgs)));
}

YoTensorRef YoCreateVariable(YoFunctionRef K, YoType Ty, const int64_t *Shape,
                             unsigned Rank) {
  return wrap(unwrapKernel(K).createVariable(unwrap(Ty), {Shape, Rank}));
}

YoTensorRef YoBeginLoop(YoFunctionRef K, int64_t Count) {
  return wrap(unwrapKernel(K).beginLoop(Count));
}

void YoEndLoop(YoFunctionRef K) { unwrapKernel(K).endLoop(); }

YoBool YoCompileKernel(YoFunctionRef K) { return !unwrapKernel(K).compile(); }

YoBool YoLaunchKernel(YoFunctionRef K, YoBufferRef *Args, unsigned NumArgs) {
  return !unwrapKernel(K).launch(unwrap<Buffer>(Args, NumArgs));
}

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

YoType YoTypeOf(YoTensorRef A) { return unwrap(A).getType().getRaw(); }

int YoGetRank(YoTensorRef A) { return unwrap(A).getRank(); }

int64_t YoGetDim(YoTensorRef A, int I) { return unwrap(A).getDim(I); }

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

YoTensorRef YoBuildAt(YoTensorRef A, YoTensorRef *Positions,
                      unsigned NumPositions) {
  return wrap(unwrap(A).at(unwrap<Tensor>(Positions, NumPositions)));
}

YoTensorRef YoBuildBind(YoTensorRef V, YoTensorRef *Axes, unsigned NumAxes) {
  return wrap(bind(unwrap(V), unwrap<Tensor>(Axes, NumAxes)));
}

YoTensorRef YoBuildReduce(YoBinaryOp Op, YoTensorRef V, YoTensorRef *Axes,
                          unsigned NumAxes) {
  return wrap(reduce(unwrap(Op), unwrap(V), unwrap<Tensor>(Axes, NumAxes)));
}

void YoBuildStore(YoTensorRef Place, YoTensorRef V) {
  store(unwrap(Place), unwrap(V));
}

void YoBuildUpdate(YoBinaryOp Op, YoTensorRef Place, YoTensorRef V) {
  update(unwrap(Op), unwrap(Place), unwrap(V));
}
