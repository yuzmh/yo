/*===-- yo-c/Core.h - The C interface -----------------------------*- C -*-===*\
|*                                                                            *|
|* Part of the Yo project, under the MIT License.                             *|
|* SPDX-License-Identifier: MIT                                               *|
|*                                                                            *|
|*===----------------------------------------------------------------------===*|
|*                                                                            *|
|* Yo builds, compiles and runs compute kernels on processors and GPUs. This  *|
|* header is the whole interface, and needs only the C library.               *|
|*                                                                            *|
|* Objects are references, which belong to their context and end with it.     *|
|* Lists are a pointer and a number, and may be NULL if the number is 0.      *|
|*                                                                            *|
|* Functions that can fail return a YoBool, which is 0 on success. Functions  *|
|* that build values return NULL on errors, and accept NULL where they take a *|
|* value. So it is enough to check the result of YoCompileKernel, which fails *|
|* with the first mistake of the kernel.                                      *|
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

/** The most dimensions of a tensor. */
#define YO_MAX_RANK 8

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

/** Return the kind and the width in bits of a type. */
static inline YoTypeKind YoGetTypeKind(YoType Ty) {
  return (YoTypeKind)(Ty >> 24);
}
static inline unsigned YoGetTypeWidth(YoType Ty) { return Ty & 0xffffff; }

/** Return the type of integers with Width bits, from 1 to 128. */
static inline YoType YoSignedType(unsigned Width) {
  return (YoType)YoSignedTypeKind << 24 | Width;
}
static inline YoType YoUnsignedType(unsigned Width) {
  return (YoType)YoUnsignedTypeKind << 24 | Width;
}

static inline YoType YoI8Type(void) { return YoSignedType(8); }
static inline YoType YoI16Type(void) { return YoSignedType(16); }
static inline YoType YoI32Type(void) { return YoSignedType(32); }
static inline YoType YoI64Type(void) { return YoSignedType(64); }
static inline YoType YoU8Type(void) { return YoUnsignedType(8); }
static inline YoType YoU16Type(void) { return YoUnsignedType(16); }
static inline YoType YoU32Type(void) { return YoUnsignedType(32); }
static inline YoType YoU64Type(void) { return YoUnsignedType(64); }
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

/** Free what YoSaveKernel or a function that prints returned. */
YO_ABI void YoDisposeMemory(void *Memory);

/** Return the name of the type, such as "si32", "ui1", "f32" or "index". Free
   it with YoDisposeMemory. */
YO_ABI char *YoPrintTypeToString(YoType Ty);

/*===-- Devices and contexts ----------------------------------------------===*/

/** What a context may use. All zeros are the usual settings. */
typedef struct {
  /** The most threads that run kernels on a processor, or 0 for no limit. There
      is one for each core, or as many as the variable YO_THREADS says. */
  unsigned NumThreads;

  /** Whether compiled kernels are not kept on disk for later processes. */
  YoBool NoDiskCache;
} YoContextOptions;

/** What is known about a device. Unknown numbers are 0. */
typedef struct {
  /** The name of the product, and the one that compilers use. */
  char Name[256];
  char Chip[64];

  YoBool IsGPU;

  /** The cores that run a kernel, which are the compute units of a GPU. */
  unsigned NumCores;

  /** The bits of a vector, or those of all work items that run in step. */
  unsigned VectorBits;

  /** The bytes of the caches, and of all memory. */
  size_t L1Bytes;
  size_t L2Bytes;
  size_t L3Bytes;
  size_t MemoryBytes;
} YoDeviceInfo;

/** Return how many devices of the kind Kind there are, "cpu" or "rocm". */
YO_ABI unsigned YoGetNumDevices(const char *Kind);

/** Open the device Name: "cpu", or "rocm" or "rocm:N" for GPU number N of AMD.
    Return NULL on errors. Only one thread may use a context at a time. */
YO_ABI YoContextRef YoContextCreate(const char *Name);

/** The same with settings, which may be NULL. */
YO_ABI YoContextRef YoContextCreateWithOptions(const char *Name,
                                               const YoContextOptions *Options);

/** Wait for all launches, and free C with everything that belongs to it. */
YO_ABI void YoContextDispose(YoContextRef C);

/** Wait until all launches have finished. This fails if one of them failed. */
YO_ABI YoBool YoContextWait(YoContextRef C);

/** Return 1 if all launches have finished, and 0 otherwise. Do not wait. */
YO_ABI YoBool YoContextIsIdle(YoContextRef C);

/** Give memory that is kept for new buffers and launches back to the system. */
YO_ABI void YoContextTrim(YoContextRef C);

/** Set Info to what is known about the device. */
YO_ABI void YoContextGetDevice(YoContextRef C, YoDeviceInfo *Info);

/** Return 1 if the device can compute with elements of type Ty, or convert them
    if they are small floats. All devices store all types. */
YO_ABI YoBool YoContextSupportsType(YoContextRef C, YoType Ty);

/** Return the hipStream_t that all work of a GPU goes through, to add work of
    other libraries in between. It is NULL on a processor. */
YO_ABI void *YoContextGetNativeQueue(YoContextRef C);

/*===-- Buffers -----------------------------------------------------------===*/

/** Return new memory on the device, or NULL if there is not enough. Its
   elements have no certain value. They lie in the order of rows without gaps,
   and the memory is aligned to 64 bytes. */
YO_ABI YoBufferRef YoCreateBuffer(YoContextRef C, YoType Ty,
                                  const int64_t *Shape, unsigned Rank);

/** Use the memory of the caller as a buffer, without a copy. It has to be
    aligned to 64 bytes, has to outlive the buffer, and is not freed. For a GPU,
    it is an address of the device. */
YO_ABI YoBufferRef YoWrapMemory(YoContextRef C, YoType Ty, const int64_t *Shape,
                                unsigned Rank, void *Memory);

/** Return the elements First to First + Count - 1 of the first dimension as a
    buffer that shares the memory. The part has to begin at a multiple of 64
    bytes. It must not be used after B is disposed. */
YO_ABI YoBufferRef YoSliceBuffer(YoBufferRef B, int64_t First, int64_t Count);

/** Free the buffer. Launches that use it still finish. */
YO_ABI void YoDisposeBuffer(YoBufferRef B);

/** Copy all bytes from Source to the buffer, which can be reused after the
    call, or from the buffer to Target, after the launches so far. */
YO_ABI YoBool YoWriteBuffer(YoBufferRef B, const void *Source);
YO_ABI YoBool YoReadBuffer(YoBufferRef B, void *Target);

/** The same for Size bytes of the buffer, starting with the byte Offset. */
YO_ABI YoBool YoWriteBufferPart(YoBufferRef B, const void *Source,
                                size_t Offset, size_t Size);
YO_ABI YoBool YoReadBufferPart(YoBufferRef B, void *Target, size_t Offset,
                               size_t Size);

/** Copy Size bytes from the byte SourceOffset of Source to the byte Offset of
   B. The two parts must not overlap. */
YO_ABI YoBool YoCopyBuffer(YoBufferRef B, size_t Offset, YoBufferRef Source,
                           size_t SourceOffset, size_t Size);

/** Set all bytes to Byte. */
YO_ABI YoBool YoFillBuffer(YoBufferRef B, uint8_t Byte);

/** Return the type, the number of dimensions, the length of dimension I, the
    number of elements and the size in bytes. For NULL, they are 0, -1, -1, 0
   and 0. */
YO_ABI YoType YoGetBufferType(YoBufferRef B);
YO_ABI int YoGetBufferRank(YoBufferRef B);
YO_ABI int64_t YoGetBufferDim(YoBufferRef B, int I);
YO_ABI int64_t YoGetBufferNumElements(YoBufferRef B);
YO_ABI size_t YoGetBufferSize(YoBufferRef B);

/** Return the memory, for access without a copy. It is NULL if the host cannot
    access the memory of the device. */
YO_ABI void *YoGetBufferData(YoBufferRef B);

/** Return the address of the memory for the device, to use it with other
    libraries. On a GPU, the host cannot follow it. */
YO_ABI void *YoGetBufferDevicePointer(YoBufferRef B);

/*===-- Functions and kernels ---------------------------------------------===*/

/** Begin a new function, which computes a value from its arguments, or a new
    kernel, which stores into them. The first call, compilation or launch closes
    it: nothing can be added after that. */
YO_ABI YoFunctionRef YoCreateFunction(YoContextRef C);
YO_ABI YoFunctionRef YoCreateKernel(YoContextRef C);

/** Add an argument, after those that there are already. The arguments of a
    kernel are memory, and those of a function are values. */
YO_ABI YoTensorRef YoAddArgument(YoFunctionRef F, YoType Ty,
                                 const int64_t *Shape, unsigned Rank);

/** Return the number of arguments so far, and argument I, which is NULL if
   there is none. */
YO_ABI unsigned YoGetNumArguments(YoFunctionRef F);
YO_ABI YoTensorRef YoGetArgument(YoFunctionRef F, unsigned I);

/** Set or return the name, which errors tell. It is empty at first, and need
   not be unique. The returned text is valid until the name changes. */
YO_ABI void YoSetFunctionName(YoFunctionRef F, const char *Name);
YO_ABI const char *YoGetFunctionName(YoFunctionRef F);

/** Return the tensor with the elements Data, which are copied and have the
    layout of a buffer. */
YO_ABI YoTensorRef YoCreateConstant(YoFunctionRef F, YoType Ty,
                                    const int64_t *Shape, unsigned Rank,
                                    const void *Data);

/** Return the number V as a scalar of type Ty. */
YO_ABI YoTensorRef YoCreateInt(YoFunctionRef F, YoType Ty, int64_t V);
YO_ABI YoTensorRef YoCreateReal(YoFunctionRef F, YoType Ty, double V);

/** Return a new axis, which stands for all indices from 0 to Size - 1. A value
    that depends on axes is computed for each of their indices, in any order and
    in parallel. */
YO_ABI YoTensorRef YoCreateAxis(YoFunctionRef F, int64_t Size);

/** Make V the result of a function. Kernels have none. */
YO_ABI void YoSetResult(YoFunctionRef F, YoTensorRef V);

/** Return the result of F for at least one argument. A call costs nothing: the
    compiler optimizes the caller and the function together. */
YO_ABI YoTensorRef YoBuildCall(YoFunctionRef F, const YoTensorRef *Args,
                               unsigned NumArgs);

/** Return the function as text, in the form of MLIR, to look at it. Free it
   with YoDisposeMemory. */
YO_ABI char *YoPrintFunctionToString(YoFunctionRef F);

/** Return a length that only the launch knows, so that one compiled kernel runs
    for buffers of any size. All other lengths are known numbers, for which the
    code is the fastest. So this is only for a length that changes often.

    It can be used wherever a length can, also with a constant added, as in
    N - 2, but in no other computation. Each launch finds it in the shapes of
   the buffers, so at least one argument needs it. */
YO_ABI int64_t YoCreateDynamicSize(YoFunctionRef K);

/** Return whether the length Size is one of YoCreateDynamicSize, maybe with a
    constant added. */
YO_ABI YoBool YoIsDynamicSize(int64_t Size);

/** Return the length Size, known or dynamic, as a number that the kernel can
    compute with. */
YO_ABI YoTensorRef YoGetSizeValue(YoFunctionRef K, int64_t Size);

/** Add memory to a kernel that lives for one launch, outside of all loops. Its
    elements have no certain value before the first store. */
YO_ABI YoTensorRef YoCreateVariable(YoFunctionRef K, YoType Ty,
                                    const int64_t *Shape, unsigned Rank);

/** Begin a loop that runs Count times, one iteration after another, and return
    the number of the iteration, starting with 0. YoEndLoop ends the innermost
    loop. */
YO_ABI YoTensorRef YoBeginLoop(YoFunctionRef K, int64_t Count);
YO_ABI void YoEndLoop(YoFunctionRef K);

/** Begin a loop that goes on while Condition is true, but at most MaxCount
    times. The condition is a single Bool. It is computed again before each
    iteration from what the memory in it contains then, so it has to use the
    present value of some memory. */
YO_ABI YoTensorRef YoBeginWhile(YoFunctionRef K, YoTensorRef Condition,
                                int64_t MaxCount);

/** End the innermost loop, which only goes on after an iteration if Condition
   is true. The condition may use values of the loop. */
YO_ABI void YoEndLoopWhile(YoFunctionRef K, YoTensorRef Condition);

/** Begin a block that only runs if Condition, a single Bool, is true. After
    YoBeginElse, the block only runs if it is false. This decides about whole
    steps, so what does not run costs nothing. A launch on a GPU waits for the
    value of each condition of a block or a loop. */
YO_ABI void YoBeginIf(YoFunctionRef K, YoTensorRef Condition);
YO_ABI void YoBeginElse(YoFunctionRef K);
YO_ABI void YoEndIf(YoFunctionRef K);

/** Compile the kernel, or find it in the caches in memory and on disk. This
    fails if the kernel has a mistake or the device cannot run it. */
YO_ABI YoBool YoCompileKernel(YoFunctionRef K);

/** Run the kernel with one buffer for each argument, and compile it before if
    needed. Launches of a context take effect in their order. A GPU may still
   run when this returns, while a processor has finished. What the kernel stores
    into must not share memory with another argument. */
YO_ABI YoBool YoLaunchKernel(YoFunctionRef K, const YoBufferRef *Args,
                             unsigned NumArgs);

/** Compile the kernel, and return it as bytes for YoLoadKernel. Set Size to
    their number, and free them with YoDisposeMemory. Return NULL on errors. */
YO_ABI void *YoSaveKernel(YoFunctionRef K, size_t *Size);

/** Return a saved kernel, which is ready to run, or NULL on errors: it only
    works with the same kind of device and version of Yo. The bytes contain
   code, so they must come from a source that you trust. */
YO_ABI YoFunctionRef YoLoadKernel(YoContextRef C, const void *Bytes,
                                  size_t Size);

/** Return the number of steps that a compiled kernel runs one after another,
    each on all cores, and the bytes of its temporary memory. Both are 0 before
    YoCompileKernel. */
YO_ABI unsigned YoGetNumSteps(YoFunctionRef K);
YO_ABI size_t YoGetTempSize(YoFunctionRef K);

/*===-- Values ------------------------------------------------------------===*/

/** Return the type of the elements, the number of dimensions, the length of
    dimension I, and the number of elements. For NULL, they are 0, -1, -1 and
    0. */
YO_ABI YoType YoTypeOf(YoTensorRef A);
YO_ABI int YoGetRank(YoTensorRef A);
YO_ABI int64_t YoGetDim(YoTensorRef A, int I);
YO_ABI int64_t YoGetNumElements(YoTensorRef A);

/** Return a number with the type of Like. */
YO_ABI YoTensorRef YoConstInt(YoTensorRef Like, int64_t V);
YO_ABI YoTensorRef YoConstReal(YoTensorRef Like, double V);

/** Operations work on each element. Both operands have the same type, and the
    same shape unless one of them is a scalar without axes. */
YO_ABI YoTensorRef YoBuildUnary(YoUnaryOp Op, YoTensorRef A);
YO_ABI YoTensorRef YoBuildBinary(YoBinaryOp Op, YoTensorRef A, YoTensorRef B);

/** Return A where Condition is true, and B elsewhere. */
YO_ABI YoTensorRef YoBuildSelect(YoTensorRef Condition, YoTensorRef A,
                                 YoTensorRef B);

/** Return A * B + C for floats, rounded once. */
YO_ABI YoTensorRef YoBuildFMA(YoTensorRef A, YoTensorRef B, YoTensorRef C);

/** Convert the numbers of A to type Ty, or keep the bits, for a type of the
   same width. */
YO_ABI YoTensorRef YoBuildCast(YoTensorRef A, YoType Ty);
YO_ABI YoTensorRef YoBuildBitCast(YoTensorRef A, YoType Ty);

/** Return the element of A at Positions. If A is memory, this is also a place
   to store to. Positions must be inside of the shape. Yo checks this only for
    those whose range it knows when the kernel is built. */
YO_ABI YoTensorRef YoBuildAt(YoTensorRef A, const YoTensorRef *Positions,
                             unsigned NumPositions);

/** Return the tensor whose element at the axes Axes is V. */
YO_ABI YoTensorRef YoBuildBind(YoTensorRef V, const YoTensorRef *Axes,
                               unsigned NumAxes);

/** Combine V over the axes Axes with Op, one of YoAdd to YoXor. */
YO_ABI YoTensorRef YoBuildReduce(YoBinaryOp Op, YoTensorRef V,
                                 const YoTensorRef *Axes, unsigned NumAxes);

/** Store V into Place, which is memory of a kernel, or an element of it. All
    axes that V depends on have to be in the positions. */
YO_ABI void YoBuildStore(YoTensorRef Place, YoTensorRef V);

/** Combine the element Place of memory with V by Op, one of YoAdd to YoXor, for
    all indices. Any number of them may lead to the same place. */
YO_ABI void YoBuildUpdate(YoBinaryOp Op, YoTensorRef Place, YoTensorRef V);

/** Do the same only for the indices where Condition is true. The position of
   the others may be outside of the memory if several indices may lead to one
   place, as with positions that come from memory. */
YO_ABI void YoBuildStoreIf(YoTensorRef Condition, YoTensorRef Place,
                           YoTensorRef V);
YO_ABI void YoBuildUpdateIf(YoBinaryOp Op, YoTensorRef Condition,
                            YoTensorRef Place, YoTensorRef V);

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

/** Comparisons with swapped operands. */
static inline YoTensorRef YoBuildGt(YoTensorRef A, YoTensorRef B) {
  return YoBuildLt(B, A);
}
static inline YoTensorRef YoBuildGe(YoTensorRef A, YoTensorRef B) {
  return YoBuildLe(B, A);
}

/** Return A, but at least Low and at most High. */
static inline YoTensorRef YoBuildClamp(YoTensorRef A, YoTensorRef Low,
                                       YoTensorRef High) {
  return YoBuildMin(YoBuildMax(A, Low), High);
}

/** Return the sum of V over the axes Axes. */
static inline YoTensorRef YoBuildSum(YoTensorRef V, const YoTensorRef *Axes,
                                     unsigned NumAxes) {
  return YoBuildReduce(YoAdd, V, Axes, NumAxes);
}

/*===-- Lists -------------------------------------------------------------===*/

/* These take lists as they are, as in YO_AT(A, I, J). They need at least one
   element, and compound literals, which C++ does not have. */
#ifndef __cplusplus
#define YO_LIST(TYPE, ...)                                                     \
  (const TYPE[]){__VA_ARGS__}, sizeof((TYPE[]){__VA_ARGS__}) / sizeof(TYPE)

#define YO_AT(A, ...) YoBuildAt(A, YO_LIST(YoTensorRef, __VA_ARGS__))
#define YO_BIND(V, ...) YoBuildBind(V, YO_LIST(YoTensorRef, __VA_ARGS__))
#define YO_SUM(V, ...) YoBuildSum(V, YO_LIST(YoTensorRef, __VA_ARGS__))
#define YO_REDUCE(OP, V, ...)                                                  \
  YoBuildReduce(OP, V, YO_LIST(YoTensorRef, __VA_ARGS__))
#define YO_CALL(F, ...) YoBuildCall(F, YO_LIST(YoTensorRef, __VA_ARGS__))
#define YO_LAUNCH(K, ...) YoLaunchKernel(K, YO_LIST(YoBufferRef, __VA_ARGS__))

/* What follows is the shape. */
#define YO_ARGUMENT(F, TY, ...)                                                \
  YoAddArgument(F, TY, YO_LIST(int64_t, __VA_ARGS__))
#define YO_VARIABLE(K, TY, ...)                                                \
  YoCreateVariable(K, TY, YO_LIST(int64_t, __VA_ARGS__))
#define YO_BUFFER(C, TY, ...)                                                  \
  YoCreateBuffer(C, TY, YO_LIST(int64_t, __VA_ARGS__))
#endif

#ifdef __cplusplus
}
#endif

#endif /* YO_C_CORE_H */
