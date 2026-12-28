# C++

`#include "yo/Yo.h"` is the whole interface for C++17, in the namespace `yo`. It has the same parts
as the [C interface](reference.md), so the [guide](guide.md) and the [cookbook](cookbook.md) are
also right for it. This page tells what is different, and lists all classes and functions.

## A first program

```cpp
#include "yo/Yo.h"
#include <cstdio>

int main() {
  float X[4] = {1, 2, 3, 4}, Y[4] = {10, 20, 30, 40};

  auto Ctx = yo::Context::create("cpu");
  if (!Ctx)
    return puts(yo::getLastError()), 1;

  // Y[I] = 2 * X[I] + Y[I] for all I from 0 to 3.
  yo::Kernel K = Ctx->createKernel();
  yo::Tensor A = K.addArgument(yo::F32, {4});
  yo::Tensor B = K.addArgument(yo::F32, {4});
  yo::Tensor I = K.createAxis(4);
  store(B(I), 2 * A(I) + B(I));

  yo::Buffer In = Ctx->createBuffer(yo::F32, {4});
  yo::Buffer Out = Ctx->createBuffer(yo::F32, {4});
  if (!In.write(X) || !Out.write(Y) || !K(In, Out) || !Out.read(Y))
    return puts(yo::getLastError()), 1;

  printf("%g %g %g %g\n", Y[0], Y[1], Y[2], Y[3]);
}
```

```text
12 24 36 48
```

## What is different from C

**Success is `true`.** Functions that do something return a `bool`, which is true on success. In C,
0 is success.

**The context is an object, and all else is a handle.** `Context::create` returns a
`std::unique_ptr<Context>`. Its end waits for all launches and frees everything. `Function`,
`Kernel`, `Tensor` and `Buffer` are as cheap to copy as a pointer, and own nothing. They must not be
used after the end of their context. A handle that was made without a value, or that a function
returned after a mistake, is null. It converts to `false`.

**Operators and calls.** `X(I, J)` is an element. `+ - * / %`, `& | ^ ~ << >>` and `< <= > >=` work
on values. `==` does not, since it would not return a `bool`: use `eq` and `ne`.

**Numbers get the type of the other operand.** `V * 2` and `0.5 * V` need no `getInt` and
`getFloat`. A number with a fraction needs a type of floats, also here. Functions such as `max` take
values only: `max(V, V.getInt(0))`.

**Lists are in braces.** Parameters of the type `ListRef` take a list in braces, an array, a
`std::vector` or a pointer with a size. `{}` is the empty list, as for a number without dimensions.

**Loops take a lambda.** `K.loop(Count, Body)` calls `Body` once with the number of the iteration,
and what `Body` adds belongs to the loop. So the end cannot be forgotten.

The code below uses `using namespace yo;` and an open context `Ctx`. Without `using`, functions on
values such as `store` and `sum` are found by themselves, but not types like `yo::F32`.

```cpp
Kernel K = Ctx->createKernel();
Tensor Heat = K.addArgument(F64, {100});

K.loop(1000, [&](Tensor Step) {
  (void)Step; // The number of the iteration is not needed here.
  Tensor I = K.createAxis(98), Middle = Heat(I + 1);
  store(Heat(I + 1), Middle * 0.5 + (Heat(I) + Heat(I + 2)) * 0.25);
});
```

This is the softmax of each row, and a histogram:

```cpp
Kernel K = Ctx->createKernel();
Tensor X = K.addArgument(F32, {8, 4}), Y = K.addArgument(F32, {8, 4});
Tensor I = K.createAxis(8), J = K.createAxis(4);

Tensor V = X(I, J);
Tensor E = exp(V - reduce(BinaryOp::Max, V, {J}));
store(Y(I, J), E / sum(E, {J}));
```

```cpp
Kernel K = Ctx->createKernel();
Tensor Color = K.addArgument(UI8, {1000}), Bins = K.addArgument(UI32, {256});
Tensor I = K.createAxis(1000);

store(Bins, Bins.getInt(0));
update(BinaryOp::Add, Bins(cast(Color(I), Index)), Bins.getInt(1));
```

A function is called like one of C++. Its arguments are values:

```cpp
Function Mix = Ctx->createFunction();
Tensor A = Mix.addArgument(F32), B = Mix.addArgument(F32);
Tensor T = Mix.addArgument(F32);
Mix.setResult(A + T * (B - A));

Kernel K = Ctx->createKernel();
Tensor X = K.addArgument(F32, {50}), Y = K.addArgument(F32, {50});
Tensor I = K.createAxis(50);
store(Y(I), Mix(X(I), Y(I), Y.getFloat(0.25)));
```

Lists whose length is known at run time are vectors or arrays:

```cpp
std::vector<int64_t> Shape = {2, 3, 4};
Kernel K = Ctx->createKernel();
Tensor X = K.addArgument(SI32, Shape), Total = K.addArgument(SI32);

std::vector<Tensor> Axes;
for (int64_t Length : Shape)
  Axes.push_back(K.createAxis(Length));
store(Total, sum(X.at(Axes), Axes));
```

## Errors

```cpp
Kernel K = Ctx->createKernel();
Tensor X = K.addArgument(F32, {4}), I = K.createAxis(4);
store(X(I), X(I + 1));
if (!K.compile())
  puts(getLastError());
```

```text
'yo.load' op reaches position 4 of a dimension of length 4
```

As in C, a kernel remembers its first mistake, and it is enough to check `compile` or `launch`. Yo
throws no exceptions of its own.

## Types

`ElementType` is a small value that can be compared with `==` and `!=`.

| Name                                                          | C                                          |
| ------------------------------------------------------------- | ------------------------------------------ |
| `ElementType::getSInt(Width)` `ElementType::getUInt(Width)`                       | `YoSIntType` `YoUIntType`            |
| `SI8` `SI16` `SI32` `SI64`                                        | `YoSIntType(8)` and so on                |
| `UI8` `UI16` `UI32` `UI64`                                        | `YoUIntType(8)` and so on              |
| `Bool`                                                        | `YoBoolType()`                             |
| `F16` `F32` `F64` `F80` `F128` `BF16`                         | `YoF16Type()` and so on                    |
| `Index`                                                       | `YoIndexType()`                            |
| `F8E5M2` `F8E4M3` `F8E3M4` `F8E4M3FN` `F8E5M2FNUZ` `F8E4M3FNUZ` `F8E4M3B11FNUZ` `F8E8M0FNU` | `YoF8E5M2Type()` and so on |
| `F6E3M2FN` `F6E2M3FN` `F4E2M1FN`                              | `YoF6E3M2FNType()` and so on               |

| Member                                         | Result                                                         |
| ---------------------------------------------- | -------------------------------------------------------------- |
| `ElementType()`                                | no type, of the kind `Invalid`                                 |
| `ElementType(Kind, Width)`                     | the type of this kind and width                                |
| `getKind()`                                    | the kind: `Invalid`, `Unsigned`, `Signed`, `IEEE`, `Brain`, `Position`, `E5M2`, `E4M3`, `E3M4`, `E4M3FN`, `E5M2FNUZ`, `E4M3FNUZ`, `E4M3B11FNUZ`, `E8M0FNU`, `E3M2FN`, `E2M3FN` or `E2M1FN` |
| `getBitWidth()`                                   | the width in bits                                              |
| `isInteger()`, `isFloat()`, `isIndex()`     | whether it is an integer, a float or `Index`                   |
| `getAsOpaqueValue()`, `getFromOpaqueValue(Raw)`                  | the `YoType` of the C interface, and the way back              |

[C reference](reference.md#types) describes the types themselves.

## Context

| Member                                             | Description                                                |
| -------------------------------------------------- | ---------------------------------------------------------- |
| `static create(Name, Options = {})`                | Open the device `"cpu"`, `"rocm"` or `"rocm:N"`. Return a null pointer on errors. |
| `createFunction()`, `createKernel()`               | Begin a new `Function` or `Kernel`.                        |
| `createBuffer(Ty, Shape)`                          | Return a new `Buffer`, or a null one if there is not enough memory. |
| `wrapMemory(Ty, Shape, Memory)`                    | Use memory of the caller as a buffer. It is aligned to 64 bytes and outlives the buffer. |
| `loadKernel(Bytes)`                                | Return the kernel that `Kernel::save` made. Only load bytes that you trust. |
| `wait()`                                           | Wait until all launches have finished. Return false if one of them failed. |
| `isIdle()`                                         | Return whether all launches have finished, without waiting. |
| `trim()`                                           | Give memory that is kept for later back to the system.     |
| `getDeviceInfo()`                                      | Return a `DeviceInfo`.                                     |
| `supports(Ty)`                                     | Return whether the device computes with the type, or converts it if it is a small float. |
| `getNativeQueue()`                                 | Return the `hipStream_t` of a GPU, or null on a processor. |

| Field of `ContextOptions`    | Meaning                                                                          |
| ---------------------------- | -------------------------------------------------------------------------------- |
| `unsigned NumThreads = 0`    | the threads that run kernels on a processor, or 0 for one on each core           |
| `bool UseDiskCache = true`   | whether compiled kernels are kept on disk. In C, the field is the opposite: `NoDiskCache`. |

`DeviceInfo` has the fields of the [one in C](devices.md#what-is-known-about-a-device): the strings
`Name` and `Chip`, and `IsGPU`, `NumCores`, `VectorBits`, `L1Bytes`, `L2Bytes`, `L3Bytes` and
`MemoryBytes`.

```cpp
ContextOptions Options;
Options.NumThreads = 2;
auto Small = Context::create("cpu", Options);
if (Small)
  printf("%s, %u threads\n", Small->getDeviceInfo().Name.c_str(),
         Small->getDeviceInfo().NumCores);
```

These functions do not belong to a class:

| Function              | Description                                                                          |
| --------------------- | ------------------------------------------------------------------------------------ |
| `getLastError()`      | Return the text of the last error of this thread, or `""`.                           |
| `getNumDevices(Kind)` | Return how many devices of the kind `"cpu"` or `"rocm"` there are.                   |

`MaxRank` is the largest number of dimensions, which is 8.

## Buffer

| Member                                            | Description                                                   |
| ------------------------------------------------- | ------------------------------------------------------------- |
| `write(Source)`, `read(Target)`                   | Copy all bytes from or to memory of the program.              |
| `write(Source, Offset, Size)`, `read(Target, Offset, Size)` | Copy `Size` bytes, from the byte `Offset` of the buffer on. |
| `copy(Source)`                                    | Copy all of another buffer of the same size.                  |
| `copy(Source, SourceOffset, Offset, Size)`        | Copy a part of another buffer, or of this one.                |
| `fill(Byte)`                                      | Set all bytes.                                                |
| `slice(First, Count)`                             | Return a part of the first dimension that shares the memory. It begins at a multiple of 64 bytes. |
| `getType()`, `getRank()`, `getDimSize(I)`, `getSize()` | Return the type, the number of dimensions, a length, and the size in bytes. |
| `getData()`, `getData<T>()`                       | Return the memory, or null on a GPU.                          |
| `getDevicePointer()`                              | Return the address of the memory for the device.              |
| `release()`                                       | Free the memory before the end of the context, and make this handle null. Launches that use it still finish. |

`==` and `!=` compare two handles, and `bool` tells whether one is not null.

In `copy`, the offset in the source comes before the offset in this buffer. In `YoCopyBuffer`, each
offset is next to its buffer.

```cpp
Buffer B = Ctx->createBuffer(SI32, {4, 16});
std::vector<int32_t> Row(16, 7);
if (!B.fill(0) || !B.write(Row.data(), 64, 64) || !B.slice(1, 1).read(Row.data()))
  puts(getLastError());
if (int32_t *Data = B.getData<int32_t>())
  printf("%d %d\n", Data[0], Data[16]);
```

## Function and Kernel

A `Kernel` is a `Function`, and has all of its members.

| Member of `Function`              | Description                                                                 |
| --------------------------------- | --------------------------------------------------------------------------- |
| `addArgument(Ty, Shape = {})`     | Add an argument: memory of a kernel, or a value of a function.              |
| `createConstant(Ty, Shape, Data)` | Return a tensor whose elements are known.                                   |
| `createAxis(Size)`                | Return a new axis.                                                          |
| `getInt(Ty, V)`, `getFloat(Ty, V)` | Return a number of the type `Ty`.                                          |
| `setResult(V)`                    | Make `V` the result. Kernels have none.                                     |
| `call(Args)`, `F(A, B, ...)`      | Return the result for at least one argument.                                |
| `str()`                       | Return the function as text, in the form of MLIR.                           |

| Member of `Kernel`                | Description                                                                 |
| --------------------------------- | --------------------------------------------------------------------------- |
| `createVariable(Ty, Shape = {})`  | Add memory that lives for one launch.                                       |
| `loop(Count, Body)`               | Add a loop with what `Body` adds.                                           |
| `beginLoop(Count)`, `endLoop()`   | The same in two calls. The first one returns the number of the iteration.   |
| `compile()`                       | Compile the kernel, or find it in the caches.                               |
| `launch(Buffers)`, `K(A, B, ...)` | Run the kernel with one buffer for each argument.                           |
| `save()`                          | Return the compiled kernel as a `std::vector<char>`, which is empty on errors. |
| `getNumSteps()`, `getTempSizeInBytes()`  | Return the number of steps and the bytes of temporary memory, or 0 before `compile()`. |

```cpp
Kernel K = Ctx->createKernel();
Tensor X = K.addArgument(SI32, {4});
store(X, X * X);

std::vector<char> Bytes = K.save();
Kernel Loaded = Ctx->loadKernel(Bytes);
if (Loaded)
  printf("%u step\n", Loaded.getNumSteps());
```

## Tensor

| Member                         | Description                                                                    |
| ------------------------------ | ------------------------------------------------------------------------------ |
| `X(I, J, ...)`, `at(Positions)` | Return the element at the positions, which is also a place to store to.       |
| `getType()`, `getRank()`, `getDimSize(I)` | Return the type, the number of dimensions, and a length.                |
| `getInt(V)`, `getFloat(V)`     | Return a number of the type of this value.                                     |
| `getNumber(V)`                 | Call one of the two, depending on the type of `V`. Operators use this.          |

`bool` tells whether a value is not null.

## Functions on values

| Function                                       | Description                                                       |
| ---------------------------------------------- | ----------------------------------------------------------------- |
| `store(Place, V)`                              | Store into memory of a kernel, or into an element of it.          |
| `update(Op, Place, V)`                         | Combine an element with `V`, for any number of indices.           |
| `reduce(Op, V, Axes)`, `sum(V, Axes)`          | Combine `V` over axes.                                            |
| `bind(V, Axes)`                                | Return the tensor whose element at the axes is `V`.               |
| `select(Condition, A, B)`                      | Return `A` where the condition is true, and `B` elsewhere.        |
| `fma(A, B, C)`                                 | Return `A * B + C`, rounded once.                                 |
| `clamp(A, Low, High)`                          | Return `A`, but at least `Low` and at most `High`.                |
| `cast(A, Ty)`, `bitCast(A, Ty)`                | Convert the numbers, or keep the bits.                            |
| `unary(Op, A)`, `binary(Op, A, B)`             | Any operation of `UnaryOp` or `BinaryOp`.                         |

The operations have the names of the [C reference](reference.md#operations) without the prefix, as
members of `UnaryOp` and `BinaryOp`. Each has a short name:

| `UnaryOp`                                              | Short names                                            |
| ------------------------------------------------------ | ------------------------------------------------------ |
| `Neg` `Not` `Abs` `PopCount`                           | `neg` or `-A`, `bitNot` or `~A`, `abs` `popCount`      |
| `Sqrt` `Rsqrt` `Cbrt`                                  | `sqrt` `rsqrt` `cbrt`                                  |
| `Exp` `Exp2` `Expm1` `Log` `Log2` `Log10` `Log1p`      | `exp` `exp2` `expm1` `log` `log2` `log10` `log1p`      |
| `Sin` `Cos` `Tan` `Asin` `Acos` `Atan`                 | `sin` `cos` `tan` `asin` `acos` `atan`                 |
| `Sinh` `Cosh` `Tanh` `Asinh` `Acosh` `Atanh`           | `sinh` `cosh` `tanh` `asinh` `acosh` `atanh`           |
| `Floor` `Ceil` `Round` `Trunc`                         | `floor` `ceil` `round` `trunc`                         |
| `Erf` `Erfc` `Clz` `Ctz`                               | `erf` `erfc` `clz` `ctz`                               |
| `IsNaN` `IsInf` `IsFinite`                             | `isNaN` `isInf` `isFinite`                             |

| `BinaryOp`                       | Short names                                                                    |
| -------------------------------- | ------------------------------------------------------------------------------ |
| `Add` `Sub` `Mul` `Div` `Rem`    | `add` `sub` `mul` `div` `rem`, or `+ - * / %`                                  |
| `Min` `Max`                      | `min` `max`                                                                    |
| `And` `Or` `Xor` `Shl` `Shr`     | `bitAnd` `bitOr` `bitXor` `shl` `shr`, or <code>& &#124; ^ << >></code>        |
| `MulHi` `Pow` `Atan2` `CopySign` | `mulHi` `pow` `atan2` `copySign`                                               |
| `Eq` `Ne`                        | `eq` `ne`                                                                      |
| `Lt` `Le`                        | `lt` `le`, or `< <=`; `gt` and `ge`, or `> >=`, exchange the operands          |

## ListRef

`ListRef<T>` is a constant reference to a list, for parameters. It does not own the elements, so do
not keep one. It has `data()`, `size()`, `empty()`, `begin()`, `end()` and `[]`.

## C++ and C

Every feature is in both interfaces.

| C++                                           | C                                                             |
| --------------------------------------------- | ------------------------------------------------------------- |
| `getLastError()`                              | `YoGetLastError`                                              |
| `getNumDevices(Kind)`                         | `YoGetNumDevices`                                             |
| `Context::create(Name)`                       | `YoContextCreate`                                             |
| `Context::create(Name, Options)`              | `YoContextCreateWithOptions`                                  |
| the end of a `Context`                        | `YoContextDispose`                                            |
| `C.wait()`, `C.isIdle()`, `C.trim()`          | `YoContextWait`, `YoContextIsIdle`, `YoContextTrim`           |
| `C.getDeviceInfo()`                               | `YoContextGetDeviceInfo`                                          |
| `C.supportsType(Ty)`                              | `YoContextSupportsType`                                       |
| `C.getNativeQueue()`                          | `YoContextGetNativeQueue`                                     |
| `C.createBuffer`, `C.wrapMemory`              | `YoCreateBuffer` or `YO_BUFFER`, `YoWrapMemory`               |
| `B.release()`                                 | `YoDisposeBuffer`                                             |
| `B.write(Source)`, `B.read(Target)`           | `YoWriteBuffer`, `YoReadBuffer`                               |
| `B.write` and `B.read` with an offset         | `YoWriteBufferPart`, `YoReadBufferPart`                       |
| `B.copy`, `B.fill`, `B.slice`                 | `YoCopyBuffer`, `YoFillBuffer`, `YoSliceBuffer`               |
| `B.getElementType()`, `B.getRank()`, `B.getDimSize(I)`   | `YoGetBufferElementType`, `YoGetBufferRank`, `YoGetBufferDimSize`        |
| `B.getSizeInBytes()`                                 | `YoGetBufferSizeInBytes`                                             |
| `B.getData()`, `B.getDevicePointer()`         | `YoGetBufferData`, `YoGetBufferDevicePointer`                 |
| `C.createFunction()`, `C.createKernel()`      | `YoCreateFunction`, `YoCreateKernel`                          |
| `F.addArgument`, `F.createConstant`           | `YoAddArgument` or `YO_ARGUMENT`, `YoCreateConstant`          |
| `F.createAxis(Size)`                          | `YoCreateAxis`                                                |
| `F.getInt(Ty, V)`, `F.getFloat(Ty, V)`        | `YoConstInt`, `YoConstFloat`                                 |
| `F.setResult(V)`, `F(A, B)`                   | `YoSetResult`, `YoBuildCall` or `YO_CALL`                     |
| `F.str()`                                 | `YoPrintFunctionToString`                                     |
| (the string or the vector frees itself) | `YoDisposeMemory` |
| `K.createVariable`                            | `YoCreateVariable` or `YO_VARIABLE`                           |
| `K.beginLoop`, `K.endLoop`, `K.loop`          | `YoBeginLoop`, `YoEndLoop`                                    |
| `K.compile()`, `K(A, B)`                      | `YoCompileKernel`, `YoLaunchKernel` or `YO_LAUNCH`            |
| `K.save()`, `C.loadKernel(Bytes)`             | `YoSaveKernel`, `YoLoadKernel`                                |
| `K.getNumSteps()`, `K.getTempSizeInBytes()`          | `YoGetNumSteps`, `YoGetTempSizeInBytes`                              |
| `V.getElementType()`, `V.getRank()`, `V.getDimSize(I)`   | `YoGetElementType`, `YoGetRank`, `YoGetDimSize`                           |
| `V.getInt(N)`, `V.getFloat(N)`                | `YoConstIntLike`, `YoConstFloatLike`                                   |
| `X(I, J)`                                     | `YoBuildAt` or `YO_AT`                                        |
| `bind`, `reduce`, `sum`                       | `YoBuildBind`, `YoBuildReduce`, `YoBuildSum`, or `YO_BIND`, `YO_REDUCE`, `YO_SUM` |
| `store`, `update`                             | `YoBuildStore`, `YoBuildUpdate`                               |
| `select`, `fma`, `clamp`                      | `YoBuildSelect`, `YoBuildFMA`, `YoBuildClamp`                 |
| `cast`, `bitCast`                             | `YoBuildCast`, `YoBuildBitCast`                               |
| `unary`, `binary`                             | `YoBuildUnary`, `YoBuildBinary`                               |
| `exp(A)`, `A + B` and all other operations    | `YoBuildExp`, `YoBuildAdd` and so on                          |

A program can use both headers, but not mix the objects of the two.
