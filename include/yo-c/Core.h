/*===-- yo-c/Core.h - C interface -------------------------------*- C -*-===*\
|*                                                                            *|
|* Part of the Yo project, under the MIT License.                           *|
|* SPDX-License-Identifier: MIT                                               *|
|*                                                                            *|
|*===----------------------------------------------------------------------===*|
|*                                                                            *|
|* This header declares the C interface of Yo, which wraps the classes in   *|
|* yo/. It has the conventions of llvm-c: opaque references, functions that *|
|* begin with Yo, and YoBool, where 0 means success in the results of     *|
|* functions that can fail.                                                   *|
|*                                                                            *|
|* Functions that build values return NULL on errors, and accept NULL where
they*|
|* take a value. So it is enough to check the result of YoCompileKernel,
which*|
|* fails with the first mistake of the kernel.                                *|
|*                                                                            *|
\*===----------------------------------------------------------------------===*/

#ifndef YO_C_CORE_H
#define YO_C_CORE_H

#include "yo/Compiler.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int YoBool;

/** A device with everything that belongs to it. */
typedef struct YoOpaqueContext *YoContextRef;

/** A function on symbolic values. A kernel is a function that stores into its
    arguments and can be launched. */
typedef struct YoOpaqueFunction *YoFunctionRef;

/** A symbolic value: a tensor, or a scalar that may depend on axes. */
typedef struct YoOpaqueTensor *YoTensorRef;

/** Physical memory of a device. */
typedef struct YoOpaqueBuffer *YoBufferRef;

/** The type of an element: a YoTypeKind in the upper 8 bits, and the width in
    the lower 24. */
typedef uint32_t YoType;

typedef enum {
  YoUnsignedTypeKind = 1,
  YoSignedTypeKind,
  YoIEEETypeKind,
  YoBrainTypeKind,
  YoPositionTypeKind,
  YoE5M2TypeKind,
  YoE4M3TypeKind,
  YoE3M4TypeKind,
  YoE4M3FNTypeKind,
  YoE5M2FNUZTypeKind,
  YoE4M3FNUZTypeKind,
  YoE4M3B11FNUZTypeKind,
  YoE8M0FNUTypeKind,
  YoE3M2FNTypeKind,
  YoE2M3FNTypeKind,
  YoE2M1FNTypeKind
} YoTypeKind;

/** Operations with one operand. */
typedef enum {
  YoNeg,
  YoNot,
  YoAbs,
  YoPopCount,
  YoSqrt,
  YoExp,
  YoLog,
  YoSin,
  YoCos,
  YoTanh,
  YoFloor,
  YoCeil,
  YoRound,
  YoTrunc,
  YoRsqrt,
  YoCbrt,
  YoExp2,
  YoExpm1,
  YoLog2,
  YoLog10,
  YoLog1p,
  YoTan,
  YoAsin,
  YoAcos,
  YoAtan,
  YoSinh,
  YoCosh,
  YoAsinh,
  YoAcosh,
  YoAtanh,
  YoErf,
  YoErfc,
  YoClz,
  YoCtz,
  YoIsNaN,
  YoIsInf,
  YoIsFinite
} YoUnaryOp;

/** Operations with two operands. Those up to YoXor also work with
    YoBuildReduce and YoBuildUpdate. */
typedef enum {
  YoAdd,
  YoMul,
  YoMin,
  YoMax,
  YoAnd,
  YoOr,
  YoXor,
  YoSub,
  YoDiv,
  YoRem,
  YoShl,
  YoShr,
  YoMulHi,
  YoPow,
  YoAtan2,
  YoCopySign,
  YoEq,
  YoNe,
  YoLt,
  YoLe
} YoBinaryOp;

/*===-- Types -------------------------------------------------------------===*/

/** Return the type of integers with Width bits, from 1 to 128. */
static inline YoType YoSignedType(unsigned Width) {
  return (YoType)YoSignedTypeKind << 24 | Width;
}
static inline YoType YoUnsignedType(unsigned Width) {
  return (YoType)YoUnsignedTypeKind << 24 | Width;
}

static inline YoType YoBoolType(void) {
  return (YoType)YoUnsignedTypeKind << 24 | 1;
}
static inline YoType YoF16Type(void) {
  return (YoType)YoIEEETypeKind << 24 | 16;
}
static inline YoType YoF32Type(void) {
  return (YoType)YoIEEETypeKind << 24 | 32;
}
static inline YoType YoF64Type(void) {
  return (YoType)YoIEEETypeKind << 24 | 64;
}
static inline YoType YoF80Type(void) {
  return (YoType)YoIEEETypeKind << 24 | 80;
}
static inline YoType YoF128Type(void) {
  return (YoType)YoIEEETypeKind << 24 | 128;
}
static inline YoType YoBF16Type(void) {
  return (YoType)YoBrainTypeKind << 24 | 16;
}
static inline YoType YoIndexType(void) {
  return (YoType)YoPositionTypeKind << 24 | 64;
}
static inline YoType YoF8E5M2Type(void) {
  return (YoType)YoE5M2TypeKind << 24 | 8;
}
static inline YoType YoF8E4M3Type(void) {
  return (YoType)YoE4M3TypeKind << 24 | 8;
}
static inline YoType YoF8E3M4Type(void) {
  return (YoType)YoE3M4TypeKind << 24 | 8;
}
static inline YoType YoF8E4M3FNType(void) {
  return (YoType)YoE4M3FNTypeKind << 24 | 8;
}
static inline YoType YoF8E5M2FNUZType(void) {
  return (YoType)YoE5M2FNUZTypeKind << 24 | 8;
}
static inline YoType YoF8E4M3FNUZType(void) {
  return (YoType)YoE4M3FNUZTypeKind << 24 | 8;
}
static inline YoType YoF8E4M3B11FNUZType(void) {
  return (YoType)YoE4M3B11FNUZTypeKind << 24 | 8;
}
static inline YoType YoF8E8M0FNUType(void) {
  return (YoType)YoE8M0FNUTypeKind << 24 | 8;
}
static inline YoType YoF6E3M2FNType(void) {
  return (YoType)YoE3M2FNTypeKind << 24 | 6;
}
static inline YoType YoF6E2M3FNType(void) {
  return (YoType)YoE2M3FNTypeKind << 24 | 6;
}
static inline YoType YoF4E2M1FNType(void) {
  return (YoType)YoE2M1FNTypeKind << 24 | 4;
}

/*===-- Errors ------------------------------------------------------------===*/

/** Return the text of the last error of this thread, or "" if there was none.
    The text is valid until the next error. */
YO_ABI const char *YoGetLastError(void);

/*===-- Contexts ----------------------------------------------------------===*/

/** Open the device Name: "cpu", "rocm" or "rocm:N". Return NULL on errors. */
YO_ABI YoContextRef YoContextCreate(const char *Name);

/** Wait for all launches, and free C with everything that belongs to it. */
YO_ABI void YoContextDispose(YoContextRef C);

/** Wait until all launches of C have finished. */
YO_ABI YoBool YoContextWait(YoContextRef C);

/*===-- Buffers -----------------------------------------------------------===*/

YO_ABI YoBufferRef YoCreateBuffer(YoContextRef C, YoType Ty,
                                  const int64_t *Shape, unsigned Rank);
YO_ABI void YoDisposeBuffer(YoBufferRef B);
YO_ABI YoBool YoWriteBuffer(YoBufferRef B, const void *Source);
YO_ABI YoBool YoReadBuffer(YoBufferRef B, void *Target);
YO_ABI size_t YoGetBufferSize(YoBufferRef B);
YO_ABI void *YoGetBufferData(YoBufferRef B);

/*===-- Functions and kernels ---------------------------------------------===*/

YO_ABI YoFunctionRef YoCreateFunction(YoContextRef C);
YO_ABI YoFunctionRef YoCreateKernel(YoContextRef C);

YO_ABI YoTensorRef YoAddArgument(YoFunctionRef F, YoType Ty,
                                 const int64_t *Shape, unsigned Rank);
YO_ABI YoTensorRef YoCreateConstant(YoFunctionRef F, YoType Ty,
                                    const int64_t *Shape, unsigned Rank,
                                    const void *Data);
YO_ABI YoTensorRef YoCreateAxis(YoFunctionRef F, int64_t Size);
YO_ABI void YoSetResult(YoFunctionRef F, YoTensorRef V);
YO_ABI YoTensorRef YoBuildCall(YoFunctionRef F, YoTensorRef *Args,
                               unsigned NumArgs);

/** The following functions need a kernel. */
YO_ABI YoTensorRef YoCreateVariable(YoFunctionRef K, YoType Ty,
                                    const int64_t *Shape, unsigned Rank);
YO_ABI YoTensorRef YoBeginLoop(YoFunctionRef K, int64_t Count);
YO_ABI void YoEndLoop(YoFunctionRef K);
YO_ABI YoBool YoCompileKernel(YoFunctionRef K);
YO_ABI YoBool YoLaunchKernel(YoFunctionRef K, YoBufferRef *Args,
                             unsigned NumArgs);

/*===-- Values ------------------------------------------------------------===*/

YO_ABI YoType YoTypeOf(YoTensorRef A);
YO_ABI int YoGetRank(YoTensorRef A);
YO_ABI int64_t YoGetDim(YoTensorRef A, int I);

/** Return a number with the type of Like. */
YO_ABI YoTensorRef YoConstInt(YoTensorRef Like, int64_t V);
YO_ABI YoTensorRef YoConstReal(YoTensorRef Like, double V);

YO_ABI YoTensorRef YoBuildUnary(YoUnaryOp Op, YoTensorRef A);
YO_ABI YoTensorRef YoBuildBinary(YoBinaryOp Op, YoTensorRef A, YoTensorRef B);
YO_ABI YoTensorRef YoBuildSelect(YoTensorRef Condition, YoTensorRef A,
                                 YoTensorRef B);
YO_ABI YoTensorRef YoBuildFMA(YoTensorRef A, YoTensorRef B, YoTensorRef C);
YO_ABI YoTensorRef YoBuildCast(YoTensorRef A, YoType Ty);
YO_ABI YoTensorRef YoBuildBitCast(YoTensorRef A, YoType Ty);

/** Return the element of A at Positions, which is also a place to store to. */
YO_ABI YoTensorRef YoBuildAt(YoTensorRef A, YoTensorRef *Positions,
                             unsigned NumPositions);
YO_ABI YoTensorRef YoBuildBind(YoTensorRef V, YoTensorRef *Axes,
                               unsigned NumAxes);
YO_ABI YoTensorRef YoBuildReduce(YoBinaryOp Op, YoTensorRef V,
                                 YoTensorRef *Axes, unsigned NumAxes);
YO_ABI void YoBuildStore(YoTensorRef Place, YoTensorRef V);
YO_ABI void YoBuildUpdate(YoBinaryOp Op, YoTensorRef Place, YoTensorRef V);

/** Short names, as in YoBuildAdd(A, B). */
#define YO_BUILD_UNARY(OP)                                                     \
  static inline YoTensorRef YoBuild##OP(YoTensorRef A) {                       \
    return YoBuildUnary(Yo##OP, A);                                            \
  }
YO_BUILD_UNARY(Neg)
YO_BUILD_UNARY(Not)
YO_BUILD_UNARY(Abs)
YO_BUILD_UNARY(PopCount)
YO_BUILD_UNARY(Sqrt)
YO_BUILD_UNARY(Exp)
YO_BUILD_UNARY(Log)
YO_BUILD_UNARY(Sin)
YO_BUILD_UNARY(Cos)
YO_BUILD_UNARY(Tanh)
YO_BUILD_UNARY(Floor)
YO_BUILD_UNARY(Ceil)
YO_BUILD_UNARY(Round)
YO_BUILD_UNARY(Trunc)
YO_BUILD_UNARY(Rsqrt)
YO_BUILD_UNARY(Cbrt)
YO_BUILD_UNARY(Exp2)
YO_BUILD_UNARY(Expm1)
YO_BUILD_UNARY(Log2)
YO_BUILD_UNARY(Log10)
YO_BUILD_UNARY(Log1p)
YO_BUILD_UNARY(Tan)
YO_BUILD_UNARY(Asin)
YO_BUILD_UNARY(Acos)
YO_BUILD_UNARY(Atan)
YO_BUILD_UNARY(Sinh)
YO_BUILD_UNARY(Cosh)
YO_BUILD_UNARY(Asinh)
YO_BUILD_UNARY(Acosh)
YO_BUILD_UNARY(Atanh)
YO_BUILD_UNARY(Erf)
YO_BUILD_UNARY(Erfc)
YO_BUILD_UNARY(Clz)
YO_BUILD_UNARY(Ctz)
YO_BUILD_UNARY(IsNaN)
YO_BUILD_UNARY(IsInf)
YO_BUILD_UNARY(IsFinite)
#undef YO_BUILD_UNARY

#define YO_BUILD_BINARY(OP)                                                    \
  static inline YoTensorRef YoBuild##OP(YoTensorRef A, YoTensorRef B) {        \
    return YoBuildBinary(Yo##OP, A, B);                                        \
  }
YO_BUILD_BINARY(Add)
YO_BUILD_BINARY(Mul)
YO_BUILD_BINARY(Min)
YO_BUILD_BINARY(Max)
YO_BUILD_BINARY(And)
YO_BUILD_BINARY(Or)
YO_BUILD_BINARY(Xor)
YO_BUILD_BINARY(Sub)
YO_BUILD_BINARY(Div)
YO_BUILD_BINARY(Rem)
YO_BUILD_BINARY(Shl)
YO_BUILD_BINARY(Shr)
YO_BUILD_BINARY(MulHi)
YO_BUILD_BINARY(Pow)
YO_BUILD_BINARY(Atan2)
YO_BUILD_BINARY(CopySign)
YO_BUILD_BINARY(Eq)
YO_BUILD_BINARY(Ne)
YO_BUILD_BINARY(Lt)
YO_BUILD_BINARY(Le)
#undef YO_BUILD_BINARY

#ifdef __cplusplus
}
#endif

#endif /* YO_C_CORE_H */
