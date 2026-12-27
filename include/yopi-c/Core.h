/*===-- yopi-c/Core.h - C interface -------------------------------*- C -*-===*\
|*                                                                            *|
|* Part of the YoPi project, under the MIT License.                           *|
|* SPDX-License-Identifier: MIT                                               *|
|*                                                                            *|
|*===----------------------------------------------------------------------===*|
|*                                                                            *|
|* This header declares the C interface of YoPi, which wraps the classes in   *|
|* yopi/. It has the conventions of llvm-c: opaque references, functions that *|
|* begin with Yopi, and YopiBool, where 0 means success in the results of     *|
|* functions that can fail.                                                   *|
|*                                                                            *|
|* Functions that build values return NULL on errors, and accept NULL where
they*|
|* take a value. So it is enough to check the result of YopiCompileKernel,
which*|
|* fails with the first mistake of the kernel.                                *|
|*                                                                            *|
\*===----------------------------------------------------------------------===*/

#ifndef YOPI_C_CORE_H
#define YOPI_C_CORE_H

#include "yopi/Compiler.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int YopiBool;

/** A device with everything that belongs to it. */
typedef struct YopiOpaqueContext *YopiContextRef;

/** A function on symbolic values. A kernel is a function that stores into its
    arguments and can be launched. */
typedef struct YopiOpaqueFunction *YopiFunctionRef;

/** A symbolic value: a tensor, or a scalar that may depend on axes. */
typedef struct YopiOpaqueTensor *YopiTensorRef;

/** Physical memory of a device. */
typedef struct YopiOpaqueBuffer *YopiBufferRef;

/** The type of an element: a YopiTypeKind in the upper 8 bits, and the width in
    the lower 24. */
typedef uint32_t YopiType;

typedef enum {
  YopiUnsignedTypeKind = 1,
  YopiSignedTypeKind,
  YopiIEEETypeKind,
  YopiBrainTypeKind,
  YopiPositionTypeKind,
  YopiE5M2TypeKind,
  YopiE4M3TypeKind,
  YopiE3M4TypeKind,
  YopiE4M3FNTypeKind,
  YopiE5M2FNUZTypeKind,
  YopiE4M3FNUZTypeKind,
  YopiE4M3B11FNUZTypeKind,
  YopiE8M0FNUTypeKind,
  YopiE3M2FNTypeKind,
  YopiE2M3FNTypeKind,
  YopiE2M1FNTypeKind
} YopiTypeKind;

/** Operations with one operand. */
typedef enum {
  YopiNeg,
  YopiNot,
  YopiAbs,
  YopiPopCount,
  YopiSqrt,
  YopiExp,
  YopiLog,
  YopiSin,
  YopiCos,
  YopiTanh,
  YopiFloor,
  YopiCeil,
  YopiRound,
  YopiTrunc,
  YopiRsqrt,
  YopiCbrt,
  YopiExp2,
  YopiExpm1,
  YopiLog2,
  YopiLog10,
  YopiLog1p,
  YopiTan,
  YopiAsin,
  YopiAcos,
  YopiAtan,
  YopiSinh,
  YopiCosh,
  YopiAsinh,
  YopiAcosh,
  YopiAtanh,
  YopiErf,
  YopiErfc,
  YopiClz,
  YopiCtz,
  YopiIsNaN,
  YopiIsInf,
  YopiIsFinite
} YopiUnaryOp;

/** Operations with two operands. Those up to YopiXor also work with
    YopiBuildReduce and YopiBuildUpdate. */
typedef enum {
  YopiAdd,
  YopiMul,
  YopiMin,
  YopiMax,
  YopiAnd,
  YopiOr,
  YopiXor,
  YopiSub,
  YopiDiv,
  YopiRem,
  YopiShl,
  YopiShr,
  YopiMulHi,
  YopiPow,
  YopiAtan2,
  YopiCopySign,
  YopiEq,
  YopiNe,
  YopiLt,
  YopiLe
} YopiBinaryOp;

/*===-- Types -------------------------------------------------------------===*/

/** Return the type of integers with Width bits, from 1 to 128. */
static inline YopiType YopiSignedType(unsigned Width) {
  return (YopiType)YopiSignedTypeKind << 24 | Width;
}
static inline YopiType YopiUnsignedType(unsigned Width) {
  return (YopiType)YopiUnsignedTypeKind << 24 | Width;
}

static inline YopiType YopiBoolType(void) {
  return (YopiType)YopiUnsignedTypeKind << 24 | 1;
}
static inline YopiType YopiF16Type(void) {
  return (YopiType)YopiIEEETypeKind << 24 | 16;
}
static inline YopiType YopiF32Type(void) {
  return (YopiType)YopiIEEETypeKind << 24 | 32;
}
static inline YopiType YopiF64Type(void) {
  return (YopiType)YopiIEEETypeKind << 24 | 64;
}
static inline YopiType YopiF80Type(void) {
  return (YopiType)YopiIEEETypeKind << 24 | 80;
}
static inline YopiType YopiF128Type(void) {
  return (YopiType)YopiIEEETypeKind << 24 | 128;
}
static inline YopiType YopiBF16Type(void) {
  return (YopiType)YopiBrainTypeKind << 24 | 16;
}
static inline YopiType YopiIndexType(void) {
  return (YopiType)YopiPositionTypeKind << 24 | 64;
}
static inline YopiType YopiF8E5M2Type(void) {
  return (YopiType)YopiE5M2TypeKind << 24 | 8;
}
static inline YopiType YopiF8E4M3Type(void) {
  return (YopiType)YopiE4M3TypeKind << 24 | 8;
}
static inline YopiType YopiF8E3M4Type(void) {
  return (YopiType)YopiE3M4TypeKind << 24 | 8;
}
static inline YopiType YopiF8E4M3FNType(void) {
  return (YopiType)YopiE4M3FNTypeKind << 24 | 8;
}
static inline YopiType YopiF8E5M2FNUZType(void) {
  return (YopiType)YopiE5M2FNUZTypeKind << 24 | 8;
}
static inline YopiType YopiF8E4M3FNUZType(void) {
  return (YopiType)YopiE4M3FNUZTypeKind << 24 | 8;
}
static inline YopiType YopiF8E4M3B11FNUZType(void) {
  return (YopiType)YopiE4M3B11FNUZTypeKind << 24 | 8;
}
static inline YopiType YopiF8E8M0FNUType(void) {
  return (YopiType)YopiE8M0FNUTypeKind << 24 | 8;
}
static inline YopiType YopiF6E3M2FNType(void) {
  return (YopiType)YopiE3M2FNTypeKind << 24 | 6;
}
static inline YopiType YopiF6E2M3FNType(void) {
  return (YopiType)YopiE2M3FNTypeKind << 24 | 6;
}
static inline YopiType YopiF4E2M1FNType(void) {
  return (YopiType)YopiE2M1FNTypeKind << 24 | 4;
}

/*===-- Errors ------------------------------------------------------------===*/

/** Return the text of the last error of this thread, or "" if there was none.
    The text is valid until the next error. */
YOPI_ABI const char *YopiGetLastError(void);

/*===-- Contexts ----------------------------------------------------------===*/

/** Open the device Name: "cpu", "rocm" or "rocm:N". Return NULL on errors. */
YOPI_ABI YopiContextRef YopiContextCreate(const char *Name);

/** Wait for all launches, and free C with everything that belongs to it. */
YOPI_ABI void YopiContextDispose(YopiContextRef C);

/** Wait until all launches of C have finished. */
YOPI_ABI YopiBool YopiContextWait(YopiContextRef C);

/*===-- Buffers -----------------------------------------------------------===*/

YOPI_ABI YopiBufferRef YopiCreateBuffer(YopiContextRef C, YopiType Ty,
                                        const int64_t *Shape, unsigned Rank);
YOPI_ABI void YopiDisposeBuffer(YopiBufferRef B);
YOPI_ABI YopiBool YopiWriteBuffer(YopiBufferRef B, const void *Source);
YOPI_ABI YopiBool YopiReadBuffer(YopiBufferRef B, void *Target);
YOPI_ABI size_t YopiGetBufferSize(YopiBufferRef B);
YOPI_ABI void *YopiGetBufferData(YopiBufferRef B);

/*===-- Functions and kernels ---------------------------------------------===*/

YOPI_ABI YopiFunctionRef YopiCreateFunction(YopiContextRef C);
YOPI_ABI YopiFunctionRef YopiCreateKernel(YopiContextRef C);

YOPI_ABI YopiTensorRef YopiAddArgument(YopiFunctionRef F, YopiType Ty,
                                       const int64_t *Shape, unsigned Rank);
YOPI_ABI YopiTensorRef YopiCreateConstant(YopiFunctionRef F, YopiType Ty,
                                          const int64_t *Shape, unsigned Rank,
                                          const void *Data);
YOPI_ABI YopiTensorRef YopiCreateAxis(YopiFunctionRef F, int64_t Size);
YOPI_ABI void YopiSetResult(YopiFunctionRef F, YopiTensorRef V);
YOPI_ABI YopiTensorRef YopiBuildCall(YopiFunctionRef F, YopiTensorRef *Args,
                                     unsigned NumArgs);

/** The following functions need a kernel. */
YOPI_ABI YopiTensorRef YopiCreateVariable(YopiFunctionRef K, YopiType Ty,
                                          const int64_t *Shape, unsigned Rank);
YOPI_ABI YopiTensorRef YopiBeginLoop(YopiFunctionRef K, int64_t Count);
YOPI_ABI void YopiEndLoop(YopiFunctionRef K);
YOPI_ABI YopiBool YopiCompileKernel(YopiFunctionRef K);
YOPI_ABI YopiBool YopiLaunchKernel(YopiFunctionRef K, YopiBufferRef *Args,
                                   unsigned NumArgs);

/*===-- Values ------------------------------------------------------------===*/

YOPI_ABI YopiType YopiTypeOf(YopiTensorRef A);
YOPI_ABI int YopiGetRank(YopiTensorRef A);
YOPI_ABI int64_t YopiGetDim(YopiTensorRef A, int I);

/** Return a number with the type of Like. */
YOPI_ABI YopiTensorRef YopiConstInt(YopiTensorRef Like, int64_t V);
YOPI_ABI YopiTensorRef YopiConstReal(YopiTensorRef Like, double V);

YOPI_ABI YopiTensorRef YopiBuildUnary(YopiUnaryOp Op, YopiTensorRef A);
YOPI_ABI YopiTensorRef YopiBuildBinary(YopiBinaryOp Op, YopiTensorRef A,
                                       YopiTensorRef B);
YOPI_ABI YopiTensorRef YopiBuildSelect(YopiTensorRef Condition, YopiTensorRef A,
                                       YopiTensorRef B);
YOPI_ABI YopiTensorRef YopiBuildFMA(YopiTensorRef A, YopiTensorRef B,
                                    YopiTensorRef C);
YOPI_ABI YopiTensorRef YopiBuildCast(YopiTensorRef A, YopiType Ty);
YOPI_ABI YopiTensorRef YopiBuildBitCast(YopiTensorRef A, YopiType Ty);

/** Return the element of A at Positions, which is also a place to store to. */
YOPI_ABI YopiTensorRef YopiBuildAt(YopiTensorRef A, YopiTensorRef *Positions,
                                   unsigned NumPositions);
YOPI_ABI YopiTensorRef YopiBuildBind(YopiTensorRef V, YopiTensorRef *Axes,
                                     unsigned NumAxes);
YOPI_ABI YopiTensorRef YopiBuildReduce(YopiBinaryOp Op, YopiTensorRef V,
                                       YopiTensorRef *Axes, unsigned NumAxes);
YOPI_ABI void YopiBuildStore(YopiTensorRef Place, YopiTensorRef V);
YOPI_ABI void YopiBuildUpdate(YopiBinaryOp Op, YopiTensorRef Place,
                              YopiTensorRef V);

/** Short names, as in YopiBuildAdd(A, B). */
#define YOPI_BUILD_UNARY(OP)                                                   \
  static inline YopiTensorRef YopiBuild##OP(YopiTensorRef A) {                 \
    return YopiBuildUnary(Yopi##OP, A);                                        \
  }
YOPI_BUILD_UNARY(Neg)
YOPI_BUILD_UNARY(Not)
YOPI_BUILD_UNARY(Abs)
YOPI_BUILD_UNARY(PopCount)
YOPI_BUILD_UNARY(Sqrt)
YOPI_BUILD_UNARY(Exp)
YOPI_BUILD_UNARY(Log)
YOPI_BUILD_UNARY(Sin)
YOPI_BUILD_UNARY(Cos)
YOPI_BUILD_UNARY(Tanh)
YOPI_BUILD_UNARY(Floor)
YOPI_BUILD_UNARY(Ceil)
YOPI_BUILD_UNARY(Round)
YOPI_BUILD_UNARY(Trunc)
YOPI_BUILD_UNARY(Rsqrt)
YOPI_BUILD_UNARY(Cbrt)
YOPI_BUILD_UNARY(Exp2)
YOPI_BUILD_UNARY(Expm1)
YOPI_BUILD_UNARY(Log2)
YOPI_BUILD_UNARY(Log10)
YOPI_BUILD_UNARY(Log1p)
YOPI_BUILD_UNARY(Tan)
YOPI_BUILD_UNARY(Asin)
YOPI_BUILD_UNARY(Acos)
YOPI_BUILD_UNARY(Atan)
YOPI_BUILD_UNARY(Sinh)
YOPI_BUILD_UNARY(Cosh)
YOPI_BUILD_UNARY(Asinh)
YOPI_BUILD_UNARY(Acosh)
YOPI_BUILD_UNARY(Atanh)
YOPI_BUILD_UNARY(Erf)
YOPI_BUILD_UNARY(Erfc)
YOPI_BUILD_UNARY(Clz)
YOPI_BUILD_UNARY(Ctz)
YOPI_BUILD_UNARY(IsNaN)
YOPI_BUILD_UNARY(IsInf)
YOPI_BUILD_UNARY(IsFinite)
#undef YOPI_BUILD_UNARY

#define YOPI_BUILD_BINARY(OP)                                                  \
  static inline YopiTensorRef YopiBuild##OP(YopiTensorRef A,                   \
                                            YopiTensorRef B) {                 \
    return YopiBuildBinary(Yopi##OP, A, B);                                    \
  }
YOPI_BUILD_BINARY(Add)
YOPI_BUILD_BINARY(Mul)
YOPI_BUILD_BINARY(Min)
YOPI_BUILD_BINARY(Max)
YOPI_BUILD_BINARY(And)
YOPI_BUILD_BINARY(Or)
YOPI_BUILD_BINARY(Xor)
YOPI_BUILD_BINARY(Sub)
YOPI_BUILD_BINARY(Div)
YOPI_BUILD_BINARY(Rem)
YOPI_BUILD_BINARY(Shl)
YOPI_BUILD_BINARY(Shr)
YOPI_BUILD_BINARY(MulHi)
YOPI_BUILD_BINARY(Pow)
YOPI_BUILD_BINARY(Atan2)
YOPI_BUILD_BINARY(CopySign)
YOPI_BUILD_BINARY(Eq)
YOPI_BUILD_BINARY(Ne)
YOPI_BUILD_BINARY(Lt)
YOPI_BUILD_BINARY(Le)
#undef YOPI_BUILD_BINARY

#ifdef __cplusplus
}
#endif

#endif /* YOPI_C_CORE_H */
