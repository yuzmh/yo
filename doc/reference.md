# C reference

`#include "yo-c/Core.h"` is the whole interface. It needs only the C library, and works from C99 and
from C++. The [guide](guide.md) explains the ideas, and [C++](cpp.md) has the same for the other
interface.

`YO_VERSION_MAJOR` and `YO_VERSION_MINOR` are the version of the headers, as numbers.

## Conventions

- **Results.** Functions that do something return a `YoBool`, which is 0 on success and 1 on errors.
  Only `YoContextIsIdle` and `YoContextSupportsType` are questions, for which 1 means yes.
- **References.** `YoContextRef`, `YoFunctionRef`, `YoTensorRef` and `YoBufferRef` are pointers to
  objects of a context, and end with it. Functions that make one return `NULL` on errors.
- **NULL.** Functions that take a value, a function, a kernel or a buffer accept `NULL`, which is an
  error and no crash. Functions that take a context need one, except for `YoContextDispose`.
- **Lists.** A list is a pointer and the number of elements. The pointer may be `NULL` for no
  elements. Lists are only read during the call.
- **Errors of kernels.** A function or kernel remembers its first mistake. All functions that build
  values can fail, and `YoCompileKernel` and `YoLaunchKernel` then fail with that mistake.
- **Threads.** Only one thread may use a context at a time, with everything that belongs to it.

`YO_MAX_RANK` is the largest number of dimensions, which is 8.

## Errors

```c
const char *YoGetLastError(void);
```

Return the text of the last error of this thread, or `""` if there was none. A success does not
clear it. The text is valid until the next error, and must not be freed.

```c
void YoDisposeMemory(void *Memory);
```

Free what `YoPrintFunctionToString` or `YoSaveKernel` returned. `Memory` may be `NULL`.

## Types

`YoType` is a number of 32 bits: a `YoTypeKind` in the upper 8 bits, and the width in the lower 24.
Two types are equal if the numbers are. 0 is no type.

| Function                                    | Elements                                                     |
| ------------------------------------------- | ------------------------------------------------------------ |
| `YoSignedType(Width)`                       | integers in two's complement, from 1 to 128 bits             |
| `YoUnsignedType(Width)`                     | integers without a sign, from 1 to 128 bits                  |
| `YoI8Type()` `YoI16Type()` `YoI32Type()` `YoI64Type()` | the same as `YoSignedType(8)` and so on           |
| `YoU8Type()` `YoU16Type()` `YoU32Type()` `YoU64Type()` | the same as `YoUnsignedType(8)` and so on         |
| `YoBoolType()`                              | 0 or 1; the same as `YoUnsignedType(1)`                      |
| `YoF16Type()` `YoF32Type()` `YoF64Type()` `YoF128Type()` | floats of IEEE 754                              |
| `YoF80Type()`                               | floats of x87                                                |
| `YoBF16Type()`                              | 16 bits with the exponent of `F32`                           |
| `YoIndexType()`                             | axes and positions: 64 bits with a sign                      |
| `YoF8E5M2Type()` `YoF8E4M3Type()` `YoF8E3M4Type()` | floats of 8 bits as in IEEE 754                       |
| `YoF8E4M3FNType()`                          | 8 bits, without infinity                                     |
| `YoF8E5M2FNUZType()` `YoF8E4M3FNUZType()`   | 8 bits, without infinity and negative zero                   |
| `YoF8E4M3B11FNUZType()`                     | the same with another bias of the exponent                   |
| `YoF8E8M0FNUType()`                         | 8 bits, powers of two without a sign                         |
| `YoF6E3M2FNType()` `YoF6E2M3FNType()`       | 6 bits, without infinity                                     |
| `YoF4E2M1FNType()`                          | 4 bits, without infinity                                     |

The names of small floats tell the bits of the exponent (E) and of the digits (M). Only casts
compute with them.

In memory, an element takes the next power of two of its width, so 17 bits take 32. Elements with
less than 8 bits are packed, the first one in the lowest bits. The arithmetic has the exact width.
[Devices and memory](devices.md#supported-types) tells which device computes with which type.

```c
YoTypeKind YoGetTypeKind(YoType Ty);
unsigned YoGetTypeWidth(YoType Ty);
```

Return the kind of a type, and its width in bits.

```c
char *YoPrintTypeToString(YoType Ty);
```

Return the type as text, as `f32` or `ui8`. Free it with `YoDisposeMemory`.

| `YoTypeKind`            | Number | `YoTypeKind`            | Number |
| ----------------------- | ------ | ----------------------- | ------ |
| `YoUnsignedTypeKind`    | 1      | `YoE4M3FNTypeKind`      | 9      |
| `YoSignedTypeKind`      | 2      | `YoE5M2FNUZTypeKind`    | 10     |
| `YoIEEETypeKind`        | 3      | `YoE4M3FNUZTypeKind`    | 11     |
| `YoBrainTypeKind`       | 4      | `YoE4M3B11FNUZTypeKind` | 12     |
| `YoPositionTypeKind`    | 5      | `YoE8M0FNUTypeKind`     | 13     |
| `YoE5M2TypeKind`        | 6      | `YoE3M2FNTypeKind`      | 14     |
| `YoE4M3TypeKind`        | 7      | `YoE2M3FNTypeKind`      | 15     |
| `YoE3M4TypeKind`        | 8      | `YoE2M1FNTypeKind`      | 16     |

## Contexts

```c
unsigned YoGetNumDevices(const char *Kind);
```

Return how many devices of the kind `"cpu"` or `"rocm"` there are. It is 1 for `"cpu"`, and 0 for a
name that is not known or if ROCm cannot be used.

```c
YoContextRef YoContextCreate(const char *Name);
YoContextRef YoContextCreateWithOptions(const char *Name,
                                        const YoContextOptions *Options);
```

Open the device `"cpu"`, `"rocm"` or `"rocm:N"`. `Options` may be `NULL` for the usual settings.
Return `NULL` if there is no such device or it cannot be used.

| Field of `YoContextOptions` | Meaning                                                                      |
| --------------------------- | ---------------------------------------------------------------------------- |
| `unsigned NumThreads`       | the threads that run kernels on a processor, or 0 for one on each core. There are never more than cores, or than `YO_THREADS` if it is set. |
| `YoBool NoDiskCache`        | whether compiled kernels are neither read from disk nor written to it        |

```c
void YoContextDispose(YoContextRef C);
```

Wait for all launches, and free the context with everything that belongs to it. `C` may be `NULL`.

```c
YoBool YoContextWait(YoContextRef C);
```

Wait until all work has finished. This fails if some of it failed.

```c
YoBool YoContextIsIdle(YoContextRef C);
```

Return 1 if all work has finished, and 0 otherwise, without waiting. It is always 1 on a processor.

```c
void YoContextTrim(YoContextRef C);
```

Give memory that is kept for new buffers and launches back to the system. On a GPU, this waits for
all work.

```c
void YoContextGetDevice(YoContextRef C, YoDeviceInfo *Info);
```

Set `Info` to what is known about the device.

| Field of `YoDeviceInfo`               | Meaning                                                            |
| ------------------------------------- | ------------------------------------------------------------------ |
| `char Name[256]`                      | the name of the product                                            |
| `char Chip[64]`                       | the name that compilers use, as `gfx1032`                          |
| `YoBool IsGPU`                        | 1 for a GPU                                                        |
| `unsigned NumCores`                   | the threads that run a kernel, or the compute units of a GPU       |
| `unsigned VectorBits`                 | the bits of a vector, or of all work items of a GPU that run in step |
| `size_t L1Bytes`, `L2Bytes`, `L3Bytes` | the bytes of the caches                                           |
| `size_t MemoryBytes`                  | the bytes of all memory                                            |

Numbers that are not known are 0. Names that are too long are cut.

```c
YoBool YoContextSupportsType(YoContextRef C, YoType Ty);
```

Return 1 if the device can compute with elements of type `Ty`, or convert them if they are small
floats. It is 0 for a type that does not exist.

```c
void *YoContextGetNativeQueue(YoContextRef C);
```

Return the `hipStream_t` that all work of a GPU goes through, or `NULL` on a processor. See
[Together with other HIP code](devices.md#together-with-other-hip-code).

## Buffers

```c
YoBufferRef YoCreateBuffer(YoContextRef C, YoType Ty, const int64_t *Shape,
                           unsigned Rank);
```

Return new memory on the device for `Rank` dimensions with the lengths `Shape`. For a `Rank` of 0,
there is one element. The elements have no certain value. They are in the order of rows without
gaps, and the memory is aligned to 64 bytes.

This fails if the type does not exist, if `Rank` is larger than 8, if a length is less than 1, or if
there is not enough memory.

```c
YoBufferRef YoWrapMemory(YoContextRef C, YoType Ty, const int64_t *Shape,
                         unsigned Rank, void *Memory);
```

Return a buffer that uses `Memory`, without a copy. `Memory` has to be aligned to 64 bytes, has to
live longer than the buffer, and is not freed. For a GPU, it is an address of the device. This fails
for a wrong shape or alignment.

```c
YoBufferRef YoSliceBuffer(YoBufferRef B, int64_t First, int64_t Count);
```

Return the elements `First` to `First + Count - 1` of the first dimension as a buffer that shares
the memory. It must not be used after `B` is disposed. This fails if `B` has no dimensions, if the
part reaches out of it, or if it does not begin at a multiple of 64 bytes.

```c
void YoDisposeBuffer(YoBufferRef B);
```

Free the buffer. Launches that use it still finish. The memory of a slice or of `YoWrapMemory`
stays.

```c
YoBool YoWriteBuffer(YoBufferRef B, const void *Source);
YoBool YoReadBuffer(YoBufferRef B, void *Target);
YoBool YoWriteBufferPart(YoBufferRef B, const void *Source, size_t Offset,
                         size_t Size);
YoBool YoReadBufferPart(YoBufferRef B, void *Target, size_t Offset,
                        size_t Size);
```

Copy from `Source` to the buffer, or from the buffer to `Target`: all bytes, or `Size` bytes of the
buffer from the byte `Offset` on. `Source` and `Target` have no offset. `Source` can be reused after
the call. Reads wait for the launches before them, and fail if one of these failed.

These fail for bytes out of the buffer, and if `Source` or `Target` is `NULL`.

```c
YoBool YoCopyBuffer(YoBufferRef B, size_t Offset, YoBufferRef Source,
                    size_t SourceOffset, size_t Size);
```

Copy `Size` bytes from the byte `SourceOffset` of `Source` to the byte `Offset` of `B`. This fails
for bytes out of the buffers, for parts that overlap, and for buffers of two contexts.

```c
YoBool YoFillBuffer(YoBufferRef B, uint8_t Byte);
```

Set all bytes of the buffer to `Byte`.

```c
YoType YoGetBufferType(YoBufferRef B);
int YoGetBufferRank(YoBufferRef B);
int64_t YoGetBufferDim(YoBufferRef B, int I);
int64_t YoGetBufferNumElements(YoBufferRef B);
size_t YoGetBufferSize(YoBufferRef B);
```

Return the type, the number of dimensions, the length of dimension `I`, the number of elements, and
the size in bytes. For `NULL`, these are 0, -1, -1, 0 and 0. The length is also -1 if there is no dimension `I`.

```c
void *YoGetBufferData(YoBufferRef B);
```

Return the memory, for access without a copy, or `NULL` on a GPU.

```c
void *YoGetBufferDevicePointer(YoBufferRef B);
```

Return the address of the memory for the device, to use it with other libraries. On a processor,
this is the same as `YoGetBufferData`. On a GPU, the program itself cannot access it.

## Functions and kernels

```c
YoFunctionRef YoCreateFunction(YoContextRef C);
YoFunctionRef YoCreateKernel(YoContextRef C);
```

Begin a function, which computes a value from its arguments, or a kernel, which stores into them.
The first call, compilation or launch closes it: nothing can be added after that. It lives as long
as its context.

```c
YoTensorRef YoAddArgument(YoFunctionRef F, YoType Ty, const int64_t *Shape,
                          unsigned Rank);
```

Add an argument, after those that there are already. The arguments of a kernel are memory, and those
of a function are values. In a kernel, arguments come before variables, and not inside of loops.

```c
YoTensorRef YoCreateConstant(YoFunctionRef F, YoType Ty, const int64_t *Shape,
                             unsigned Rank, const void *Data);
```

Return the tensor with the elements `Data`, which are copied and have the layout of a buffer.

```c
YoTensorRef YoCreateInt(YoFunctionRef F, YoType Ty, int64_t V);
YoTensorRef YoCreateReal(YoFunctionRef F, YoType Ty, double V);
```

Return the number `V` as a scalar of type `Ty`. An integer type keeps the lowest bits of `V`.
`YoCreateReal` needs a type of floats.

```c
YoTensorRef YoCreateAxis(YoFunctionRef F, int64_t Size);
```

Return a new axis, which stands for all indices from 0 to `Size - 1`. `Size` is at least 1.

```c
void YoSetResult(YoFunctionRef F, YoTensorRef V);
```

Make `V` the result of a function. A function has exactly one, and a kernel none. The result must
not depend on an axis.

```c
YoTensorRef YoBuildCall(YoFunctionRef F, const YoTensorRef *Args,
                        unsigned NumArgs);
```

Return the result of the function `F` for at least one argument. The types and shapes of the
arguments are exactly those of `F`. A function cannot call itself, and a kernel cannot be called.

```c
int64_t YoCreateDynamicSize(YoFunctionRef K);
YoBool YoIsDynamicSize(int64_t Size);
YoTensorRef YoGetSizeValue(YoFunctionRef K, int64_t Size);
```

`YoCreateDynamicSize` returns a length that only the launch knows. It can be used wherever a length
can, also with a constant added, as in `N - 2`, but in no other computation. Each launch finds it in
the shapes of the buffers, so at least one argument needs it. `YoIsDynamicSize` returns whether a
length is one of these, and `YoGetSizeValue` returns any length as a position to compute with.

```c
unsigned YoGetNumArguments(YoFunctionRef F);
YoTensorRef YoGetArgument(YoFunctionRef F, unsigned I);
void YoSetFunctionName(YoFunctionRef F, const char *Name);
const char *YoGetFunctionName(YoFunctionRef F);
```

Return the number of arguments, and argument `I`, which is `NULL` if there is none. The name is part
of the texts of errors. It is empty at first, and need not be unique.

```c
YoTensorRef YoCreateVariable(YoFunctionRef K, YoType Ty, const int64_t *Shape,
                             unsigned Rank);
```

Add memory to a kernel that lives for one launch. Its elements have no certain value before the
first store. This is not possible inside of a loop.

```c
YoTensorRef YoBeginLoop(YoFunctionRef K, int64_t Count);
void YoEndLoop(YoFunctionRef K);
```

Begin a loop that runs `Count` times, one iteration after another, and return the number of the
iteration as a position, starting with 0. `Count` may be 0. `YoEndLoop` ends the innermost loop.
Values of the loop cannot be used after it.

```c
YoTensorRef YoBeginWhile(YoFunctionRef K, YoTensorRef Condition,
                         int64_t MaxCount);
void YoEndLoopWhile(YoFunctionRef K, YoTensorRef Condition);
```

`YoBeginWhile` begins a loop that goes on while `Condition` is true, but at most `MaxCount` times.
The condition is a single value of `YoBoolType()`, and is computed again before each iteration.
`YoEndLoopWhile` ends any loop, which then only goes on after an iteration if `Condition` is true.

```c
void YoBeginIf(YoFunctionRef K, YoTensorRef Condition);
void YoBeginElse(YoFunctionRef K);
void YoEndIf(YoFunctionRef K);
```

Begin a block that only runs if `Condition`, a single value, is true. After `YoBeginElse`, the block
only runs if it is false.

```c
YoBool YoCompileKernel(YoFunctionRef K);
```

Compile the kernel, or find it in the caches in memory and on disk. This fails if the kernel has a
mistake, or if the device cannot run it.

```c
YoBool YoLaunchKernel(YoFunctionRef K, const YoBufferRef *Args,
                      unsigned NumArgs);
```

Run the kernel with one buffer for each argument, and compile it before if needed. Launches of a
context take effect in their order. A GPU may still run when this returns, while a processor has
finished.

This fails if the kernel cannot be compiled, if a buffer does not have the type and the shape of its
argument, if it belongs to another context, or if a buffer that the kernel stores into shares memory
with another argument.

```c
void *YoSaveKernel(YoFunctionRef K, size_t *Size);
YoFunctionRef YoLoadKernel(YoContextRef C, const void *Bytes, size_t Size);
```

`YoSaveKernel` compiles the kernel, and returns it as bytes. It sets `Size` to their number, or
returns `NULL` and sets it to 0 on errors. Free the bytes with `YoDisposeMemory`.

`YoLoadKernel` returns such a kernel, which is ready to run. It copies the bytes. It fails for bytes
that are damaged, or that come from another kind of device or version of Yo. The bytes contain code,
so they must come from a source that you trust.

```c
unsigned YoGetNumSteps(YoFunctionRef K);
size_t YoGetTempSize(YoFunctionRef K);
```

Return the number of steps that a compiled kernel runs one after another, and the bytes of its
temporary memory. Both are 0 before the kernel is compiled.

```c
char *YoPrintFunctionToString(YoFunctionRef F);
```

Return the function as text, in the form of MLIR, to look at it. Free it with `YoDisposeMemory`. The
body of a loaded kernel is not known, so its text only has the arguments.

## Values

```c
YoType YoTypeOf(YoTensorRef A);
int YoGetRank(YoTensorRef A);
int64_t YoGetDim(YoTensorRef A, int I);
int64_t YoGetNumElements(YoTensorRef A);
```

Return the type of the elements, the number of dimensions, the length of dimension `I`, and the
number of elements. For `NULL`, these are 0, -1, -1 and 0. The length is also -1 if there is no
dimension `I`, and the number of elements is -1 if a length is dynamic.

```c
YoTensorRef YoConstInt(YoTensorRef Like, int64_t V);
YoTensorRef YoConstReal(YoTensorRef Like, double V);
```

Return the number `V` as a scalar with the type of `Like`, as `YoCreateInt` and `YoCreateReal` do.

```c
YoTensorRef YoBuildAt(YoTensorRef A, const YoTensorRef *Positions,
                      unsigned NumPositions);
```

Return the element of `A` at `Positions`, one for each dimension and at least one. They have the
type `YoIndexType()`. If `A` is memory of a kernel, the result is also a place to store to.

Positions must be inside of the shape. A position that is out of it for sure is an error. Yo knows
the range of numbers, axes, and their sums, differences and products, and does not check others.

```c
YoTensorRef YoBuildBind(YoTensorRef V, const YoTensorRef *Axes,
                        unsigned NumAxes);
```

Return the tensor whose element at the axes `Axes` is the scalar `V`. All axes that `V` depends on
have to be in the list, and none twice.

```c
YoTensorRef YoBuildReduce(YoBinaryOp Op, YoTensorRef V, const YoTensorRef *Axes,
                          unsigned NumAxes);
YoTensorRef YoBuildSum(YoTensorRef V, const YoTensorRef *Axes,
                       unsigned NumAxes);
```

Combine the scalar `V` over all indices of the axes `Axes`, with one of the operations from `YoAdd`
to `YoXor`. `YoBuildSum` is the same with `YoAdd`. The result has the type of `V`, which cannot be
`YoIndexType()`. The order is not defined. If `V` does not depend on one of the axes, it counts for
each of its indices.

```c
void YoBuildStore(YoTensorRef Place, YoTensorRef V);
```

Store `V` into `Place`, which is an argument or variable of a kernel, or an element of it. Both have
the same type.

- If `Place` is a whole tensor, `V` is a tensor of this shape, or a scalar without axes for all
  elements.
- If it is an element, all axes that `V` depends on have to be in its positions. If two indices lead
  to the same place, one of the values stays.

Uses of the memory after this see the new value, and values that were read before keep the old one.

```c
void YoBuildUpdate(YoBinaryOp Op, YoTensorRef Place, YoTensorRef V);
```

Combine the element `Place` of memory with the scalar `V`, by one of the operations from `YoAdd` to
`YoXor`, for all indices. Any number of indices may lead to the same place, and `V` may depend on
other axes than the place.

```c
void YoBuildStoreIf(YoTensorRef Condition, YoTensorRef Place, YoTensorRef V);
void YoBuildUpdateIf(YoBinaryOp Op, YoTensorRef Condition, YoTensorRef Place,
                     YoTensorRef V);
```

Do the same only for the indices where `Condition` is true. For `YoBuildUpdateIf`, the position of
the others may be out of the shape.

## Operations

Operations work on each element. Both operands have the same type, and the same shape unless one of
them is a scalar without axes. The result has the type of the operands, or `YoBoolType()` for
comparisons and tests.

A product may be joined with a sum without rounding in between. Apart from that, and from the order
of reductions, floats follow IEEE 754. Integers wrap around, but positions must not overflow.

### One operand

```c
YoTensorRef YoBuildUnary(YoUnaryOp Op, YoTensorRef A);
```

Each operation also has a function of its own: `YoBuildNeg(A)` is `YoBuildUnary(YoNeg, A)`.

| `YoUnaryOp`  | Function            | Types    | Result                                        |
| ------------ | ------------------- | -------- | --------------------------------------------- |
| `YoNeg`      | `YoBuildNeg`        | all      | The negative number.                          |
| `YoNot`      | `YoBuildNot`        | integers | All bits inverted.                            |
| `YoAbs`      | `YoBuildAbs`        | all      | The absolute value.                           |
| `YoPopCount` | `YoBuildPopCount`   | integers | The number of bits that are 1.                |
| `YoSqrt`     | `YoBuildSqrt`       | floats   | The square root.                              |
| `YoExp`      | `YoBuildExp`        | floats   | The power of e.                               |
| `YoLog`      | `YoBuildLog`        | floats   | The natural logarithm.                        |
| `YoSin`      | `YoBuildSin`        | floats   | The sine.                                     |
| `YoCos`      | `YoBuildCos`        | floats   | The cosine.                                   |
| `YoTanh`     | `YoBuildTanh`       | floats   | The hyperbolic tangent.                       |
| `YoFloor`    | `YoBuildFloor`      | floats   | The next integer that is not larger.          |
| `YoCeil`     | `YoBuildCeil`       | floats   | The next integer that is not smaller.         |
| `YoRound`    | `YoBuildRound`      | floats   | The nearest integer, and the even one of two. |
| `YoTrunc`    | `YoBuildTrunc`      | floats   | Rounds to zero.                               |
| `YoRsqrt`    | `YoBuildRsqrt`      | floats   | 1 / sqrt(A).                                  |
| `YoCbrt`     | `YoBuildCbrt`       | floats   | The cube root.                                |
| `YoExp2`     | `YoBuildExp2`       | floats   | The power of 2.                               |
| `YoExpm1`    | `YoBuildExpm1`      | floats   | exp(A) - 1.                                   |
| `YoLog2`     | `YoBuildLog2`       | floats   | The logarithm for the base 2.                 |
| `YoLog10`    | `YoBuildLog10`      | floats   | The logarithm for the base 10.                |
| `YoLog1p`    | `YoBuildLog1p`      | floats   | log(1 + A).                                   |
| `YoTan`      | `YoBuildTan`        | floats   | The tangent.                                  |
| `YoAsin`     | `YoBuildAsin`       | floats   | The inverse of the sine.                      |
| `YoAcos`     | `YoBuildAcos`       | floats   | The inverse of the cosine.                    |
| `YoAtan`     | `YoBuildAtan`       | floats   | The inverse of the tangent.                   |
| `YoSinh`     | `YoBuildSinh`       | floats   | The hyperbolic sine.                          |
| `YoCosh`     | `YoBuildCosh`       | floats   | The hyperbolic cosine.                        |
| `YoAsinh`    | `YoBuildAsinh`      | floats   | The inverse of the hyperbolic sine.           |
| `YoAcosh`    | `YoBuildAcosh`      | floats   | The inverse of the hyperbolic cosine.         |
| `YoAtanh`    | `YoBuildAtanh`      | floats   | The inverse of the hyperbolic tangent.        |
| `YoErf`      | `YoBuildErf`        | floats   | The error function.                           |
| `YoErfc`     | `YoBuildErfc`       | floats   | 1 - erf(A).                                   |
| `YoClz`      | `YoBuildClz`        | integers | The zeros above the highest 1, or the width for 0. |
| `YoCtz`      | `YoBuildCtz`        | integers | The zeros below the lowest 1, or the width for 0.  |
| `YoIsNaN`    | `YoBuildIsNaN`      | floats   | `Bool`: whether it is NaN.                    |
| `YoIsInf`    | `YoBuildIsInf`      | floats   | `Bool`: whether it is infinite.               |
| `YoIsFinite` | `YoBuildIsFinite`   | floats   | `Bool`: whether it is neither.                |

### Two operands

```c
YoTensorRef YoBuildBinary(YoBinaryOp Op, YoTensorRef A, YoTensorRef B);
```

Those with an R also work with `YoBuildReduce` and `YoBuildUpdate`.

| `YoBinaryOp` | Function          | R | Types    | Result                                         |
| ------------ | ----------------- | - | -------- | ---------------------------------------------- |
| `YoAdd`      | `YoBuildAdd`      | R | all      | The sum.                                       |
| `YoMul`      | `YoBuildMul`      | R | all      | The product.                                   |
| `YoMin`      | `YoBuildMin`      | R | all      | The smaller one, or NaN if an operand is NaN.  |
| `YoMax`      | `YoBuildMax`      | R | all      | The larger one, or NaN if an operand is NaN.   |
| `YoAnd`      | `YoBuildAnd`      | R | integers | The bits that both have.                       |
| `YoOr`       | `YoBuildOr`       | R | integers | The bits that at least one of them has.        |
| `YoXor`      | `YoBuildXor`      | R | integers | The bits that differ.                          |
| `YoSub`      | `YoBuildSub`      |   | all      | The difference.                                |
| `YoDiv`      | `YoBuildDiv`      |   | all      | The quotient, rounded to zero for integers.    |
| `YoRem`      | `YoBuildRem`      |   | all      | The rest, with the sign of the first operand.  |
| `YoShl`      | `YoBuildShl`      |   | integers | Shifted left. The distance is below the width. |
| `YoShr`      | `YoBuildShr`      |   | integers | Shifted right. Signed integers copy the sign bit. |
| `YoMulHi`    | `YoBuildMulHi`    |   | integers | The upper half of the whole product.           |
| `YoPow`      | `YoBuildPow`      |   | floats   | A to the power of B.                           |
| `YoAtan2`    | `YoBuildAtan2`    |   | floats   | The angle of the point (B, A).                 |
| `YoCopySign` | `YoBuildCopySign` |   | floats   | The size of A with the sign of B.              |
| `YoEq`       | `YoBuildEq`       |   | all      | `Bool`: equal.                                 |
| `YoNe`       | `YoBuildNe`       |   | all      | `Bool`: not equal.                             |
| `YoLt`       | `YoBuildLt`       |   | all      | `Bool`: less.                                  |
| `YoLe`       | `YoBuildLe`       |   | all      | `Bool`: less or equal.                         |

`YoBuildGt(A, B)` is `YoBuildLt(B, A)`, and `YoBuildGe(A, B)` is `YoBuildLe(B, A)`.

It is a mistake that Yo does not find if an integer is divided by zero, or if the quotient of two
integers does not fit into their type.

### Three operands

```c
YoTensorRef YoBuildSelect(YoTensorRef Condition, YoTensorRef A, YoTensorRef B);
```

Return `A` where `Condition` is true, and `B` elsewhere. `Condition` has the type `YoBoolType()`.
Both values are computed.

```c
YoTensorRef YoBuildFMA(YoTensorRef A, YoTensorRef B, YoTensorRef C);
```

Return `A * B + C` for floats, rounded once.

```c
YoTensorRef YoBuildClamp(YoTensorRef A, YoTensorRef Low, YoTensorRef High);
```

Return `A`, but at least `Low` and at most `High`.

### Conversions

```c
YoTensorRef YoBuildCast(YoTensorRef A, YoType Ty);
```

Convert the numbers of `A` to type `Ty`. Integers keep their lowest bits. Floats become integers by
rounding to zero, and the result is not certain if it does not fit into the type.

```c
YoTensorRef YoBuildBitCast(YoTensorRef A, YoType Ty);
```

Return the bits of `A` as type `Ty`, which has the same width. Positions have no bits: cast them
first.

## Macros for lists

These take lists as they are, and add the number of elements. They exist only in C, as they use
compound literals, and need at least one element. For an empty list, call the function with `NULL`
and 0.

| Macro                       | Function                                                  |
| --------------------------- | --------------------------------------------------------- |
| `YO_AT(A, I, ...)`          | `YoBuildAt` with the positions `I, ...`                   |
| `YO_BIND(V, I, ...)`        | `YoBuildBind` with the axes `I, ...`                      |
| `YO_SUM(V, I, ...)`         | `YoBuildSum` over the axes `I, ...`                       |
| `YO_REDUCE(OP, V, I, ...)`  | `YoBuildReduce` over the axes `I, ...`                    |
| `YO_CALL(F, A, ...)`        | `YoBuildCall` with the arguments `A, ...`                 |
| `YO_LAUNCH(K, B, ...)`      | `YoLaunchKernel` with the buffers `B, ...`                |
| `YO_ARGUMENT(F, TY, N, ...)` | `YoAddArgument` with the shape `N, ...`                  |
| `YO_VARIABLE(K, TY, N, ...)` | `YoCreateVariable` with the shape `N, ...`               |
| `YO_BUFFER(C, TY, N, ...)`  | `YoCreateBuffer` with the shape `N, ...`                  |
| `YO_LIST(TYPE, X, ...)`     | the two arguments of any list with elements of type `TYPE` |

`YO_LIST` helps with functions that have no macro of their own:

```c
YoBufferRef B = YoWrapMemory(C, YoF32Type(), YO_LIST(int64_t, 16, 8), Memory);
YoTensorRef Table = YoCreateConstant(K, YoSignedType(32), YO_LIST(int64_t, 3),
                                     (const int32_t[]){2, 3, 5});
```
