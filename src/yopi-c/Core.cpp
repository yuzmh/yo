//===- Core.cpp - C interface ---------------------------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yopi-c/Core.h"
#include "yopi/Yopi.h"

using namespace yopi;

//===----------------------------------------------------------------------===//
// Conversions between references and handles
//===----------------------------------------------------------------------===//

static Context *unwrap(YopiContextRef C) {
  return reinterpret_cast<Context *>(C);
}

#define YOPI_CONVERSIONS(HANDLE, REF)                                          \
  static HANDLE unwrap(REF R) {                                                \
    return HANDLE(reinterpret_cast<detail::HANDLE##Impl *>(R));                \
  }                                                                            \
  static REF wrap(HANDLE H) { return reinterpret_cast<REF>(H.getImpl()); }
YOPI_CONVERSIONS(Buffer, YopiBufferRef)
YOPI_CONVERSIONS(Function, YopiFunctionRef)
YOPI_CONVERSIONS(Tensor, YopiTensorRef)
#undef YOPI_CONVERSIONS

static Kernel unwrapKernel(YopiFunctionRef K) {
  return Kernel(unwrap(K).getImpl());
}

static ElementType unwrap(YopiType Ty) { return ElementType::getFromRaw(Ty); }

/// A handle is only a pointer, so that lists of them need no copy.
template <typename Handle, typename Ref>
static ListRef<Handle> unwrap(Ref *List, unsigned Size) {
  static_assert(sizeof(Handle) == sizeof(Ref) &&
                std::is_trivially_copyable_v<Handle>);
  return {reinterpret_cast<const Handle *>(List), Size};
}

static UnaryOp unwrap(YopiUnaryOp Op) {
  static_assert(int(YopiIsFinite) == int(UnaryOp::IsFinite));
  return UnaryOp(Op);
}

static BinaryOp unwrap(YopiBinaryOp Op) {
  static_assert(int(YopiLe) == int(BinaryOp::Le));
  return BinaryOp(Op);
}

static_assert(int(YopiE2M1FNTypeKind) == int(ElementType::E2M1FN));

//===----------------------------------------------------------------------===//
// Contexts and buffers
//===----------------------------------------------------------------------===//

const char *YopiGetLastError(void) { return getLastError(); }

YopiContextRef YopiContextCreate(const char *Name) {
  return reinterpret_cast<YopiContextRef>(Context::create(Name).release());
}

void YopiContextDispose(YopiContextRef C) { delete unwrap(C); }

YopiBool YopiContextWait(YopiContextRef C) { return !unwrap(C)->wait(); }

YopiBufferRef YopiCreateBuffer(YopiContextRef C, YopiType Ty,
                               const int64_t *Shape, unsigned Rank) {
  return wrap(unwrap(C)->createBuffer(unwrap(Ty), {Shape, Rank}));
}

void YopiDisposeBuffer(YopiBufferRef B) { unwrap(B).release(); }

YopiBool YopiWriteBuffer(YopiBufferRef B, const void *Source) {
  return !unwrap(B).write(Source);
}

YopiBool YopiReadBuffer(YopiBufferRef B, void *Target) {
  return !unwrap(B).read(Target);
}

size_t YopiGetBufferSize(YopiBufferRef B) { return unwrap(B).getSize(); }

void *YopiGetBufferData(YopiBufferRef B) { return unwrap(B).getData(); }

//===----------------------------------------------------------------------===//
// Functions and kernels
//===----------------------------------------------------------------------===//

YopiFunctionRef YopiCreateFunction(YopiContextRef C) {
  return wrap(unwrap(C)->createFunction());
}

YopiFunctionRef YopiCreateKernel(YopiContextRef C) {
  return wrap(unwrap(C)->createKernel());
}

YopiTensorRef YopiAddArgument(YopiFunctionRef F, YopiType Ty,
                              const int64_t *Shape, unsigned Rank) {
  return wrap(unwrap(F).addArgument(unwrap(Ty), {Shape, Rank}));
}

YopiTensorRef YopiCreateConstant(YopiFunctionRef F, YopiType Ty,
                                 const int64_t *Shape, unsigned Rank,
                                 const void *Data) {
  return wrap(unwrap(F).createConstant(unwrap(Ty), {Shape, Rank}, Data));
}

YopiTensorRef YopiCreateAxis(YopiFunctionRef F, int64_t Size) {
  return wrap(unwrap(F).createAxis(Size));
}

void YopiSetResult(YopiFunctionRef F, YopiTensorRef V) {
  unwrap(F).setResult(unwrap(V));
}

YopiTensorRef YopiBuildCall(YopiFunctionRef F, YopiTensorRef *Args,
                            unsigned NumArgs) {
  return wrap(unwrap(F).call(unwrap<Tensor>(Args, NumArgs)));
}

YopiTensorRef YopiCreateVariable(YopiFunctionRef K, YopiType Ty,
                                 const int64_t *Shape, unsigned Rank) {
  return wrap(unwrapKernel(K).createVariable(unwrap(Ty), {Shape, Rank}));
}

YopiTensorRef YopiBeginLoop(YopiFunctionRef K, int64_t Count) {
  return wrap(unwrapKernel(K).beginLoop(Count));
}

void YopiEndLoop(YopiFunctionRef K) { unwrapKernel(K).endLoop(); }

YopiBool YopiCompileKernel(YopiFunctionRef K) {
  return !unwrapKernel(K).compile();
}

YopiBool YopiLaunchKernel(YopiFunctionRef K, YopiBufferRef *Args,
                          unsigned NumArgs) {
  return !unwrapKernel(K).launch(unwrap<Buffer>(Args, NumArgs));
}

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

YopiType YopiTypeOf(YopiTensorRef A) { return unwrap(A).getType().getRaw(); }

int YopiGetRank(YopiTensorRef A) { return unwrap(A).getRank(); }

int64_t YopiGetDim(YopiTensorRef A, int I) { return unwrap(A).getDim(I); }

YopiTensorRef YopiConstInt(YopiTensorRef Like, int64_t V) {
  return wrap(unwrap(Like).getInt(V));
}

YopiTensorRef YopiConstReal(YopiTensorRef Like, double V) {
  return wrap(unwrap(Like).getFloat(V));
}

YopiTensorRef YopiBuildUnary(YopiUnaryOp Op, YopiTensorRef A) {
  return wrap(unary(unwrap(Op), unwrap(A)));
}

YopiTensorRef YopiBuildBinary(YopiBinaryOp Op, YopiTensorRef A,
                              YopiTensorRef B) {
  return wrap(binary(unwrap(Op), unwrap(A), unwrap(B)));
}

YopiTensorRef YopiBuildSelect(YopiTensorRef Condition, YopiTensorRef A,
                              YopiTensorRef B) {
  return wrap(select(unwrap(Condition), unwrap(A), unwrap(B)));
}

YopiTensorRef YopiBuildFMA(YopiTensorRef A, YopiTensorRef B, YopiTensorRef C) {
  return wrap(fma(unwrap(A), unwrap(B), unwrap(C)));
}

YopiTensorRef YopiBuildCast(YopiTensorRef A, YopiType Ty) {
  return wrap(cast(unwrap(A), unwrap(Ty)));
}

YopiTensorRef YopiBuildBitCast(YopiTensorRef A, YopiType Ty) {
  return wrap(bitCast(unwrap(A), unwrap(Ty)));
}

YopiTensorRef YopiBuildAt(YopiTensorRef A, YopiTensorRef *Positions,
                          unsigned NumPositions) {
  return wrap(unwrap(A).at(unwrap<Tensor>(Positions, NumPositions)));
}

YopiTensorRef YopiBuildBind(YopiTensorRef V, YopiTensorRef *Axes,
                            unsigned NumAxes) {
  return wrap(bind(unwrap(V), unwrap<Tensor>(Axes, NumAxes)));
}

YopiTensorRef YopiBuildReduce(YopiBinaryOp Op, YopiTensorRef V,
                              YopiTensorRef *Axes, unsigned NumAxes) {
  return wrap(reduce(unwrap(Op), unwrap(V), unwrap<Tensor>(Axes, NumAxes)));
}

void YopiBuildStore(YopiTensorRef Place, YopiTensorRef V) {
  store(unwrap(Place), unwrap(V));
}

void YopiBuildUpdate(YopiBinaryOp Op, YopiTensorRef Place, YopiTensorRef V) {
  update(unwrap(Op), unwrap(Place), unwrap(V));
}
