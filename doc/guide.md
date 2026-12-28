# Guide

This guide explains how to write kernels with the C interface. It starts from nothing: no knowledge
of compilers or GPUs is needed. The [C++ interface](cpp.md) has the same parts with shorter names,
and the [cookbook](cookbook.md) has complete kernels to copy.

## The idea

A *kernel* is a small program that computes with arrays, such as a matrix product. With Yo, a
program does not contain its kernels as code. It *describes* them by calls of functions, and Yo
makes machine code from the description while the program runs. This has two advantages. The
compiler knows the processor or GPU that is really there, and it knows all sizes.

So there are always two moments:

1. **Building.** `YoBuildAdd(A, B)` adds nothing yet. It notes that the kernel will add, and returns
   a `YoTensorRef` that stands for the result.
2. **Launching.** `YoLaunchKernel` runs the finished kernel on memory. The first launch compiles it,
   and all others only run it. So build a kernel once, and launch it often.

These are all types of the interface:

| Type            | What it is                                                                    |
| --------------- | ----------------------------------------------------------------------------- |
| `YoContextRef`  | a device with everything that belongs to it                                   |
| `YoFunctionRef` | a kernel, or a function that kernels call                                     |
| `YoTensorRef`   | a symbolic value: it says how elements will be computed when a kernel runs    |
| `YoBufferRef`   | memory of the device, with a type and a shape                                 |
| `YoType`        | the type of an element, such as `YoF32Type()`                                 |

All but the last are references. The context owns what they stand for, and frees it at its end.

## A first program

```c
#include "yo-c/Core.h"
#include <stdio.h>

int main(void) {
  float Data[2][3] = {{1, 2, 3}, {4, 5, 6}}, Sums[2];

  /* 1. Open a device. */
  YoContextRef C = YoContextCreate("cpu");
  if (!C) {
    printf("no device: %s\n", YoGetLastError());
    return 1;
  }

  /* 2. Describe the kernel: Y[I] = the sum of X[I][J] over all J. */
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, YoF32Type(), 2, 3);
  YoTensorRef Y = YO_ARGUMENT(K, YoF32Type(), 2);
  YoTensorRef I = YoCreateAxis(K, 2), J = YoCreateAxis(K, 3);
  YoBuildStore(YO_AT(Y, I), YO_SUM(YO_AT(X, I, J), J));

  /* 3. Compile it. This is where mistakes in the kernel are reported. */
  if (YoCompileKernel(K)) {
    printf("wrong kernel: %s\n", YoGetLastError());
    return 1;
  }

  /* 4. Give it memory, and run it. */
  YoBufferRef In = YO_BUFFER(C, YoF32Type(), 2, 3);
  YoBufferRef Out = YO_BUFFER(C, YoF32Type(), 2);
  if (YoWriteBuffer(In, Data) || YO_LAUNCH(K, In, Out) ||
      YoReadBuffer(Out, Sums)) {
    printf("cannot run: %s\n", YoGetLastError());
    return 1;
  }
  printf("%g %g\n", Sums[0], Sums[1]);

  /* 5. Free everything. */
  YoContextDispose(C);
  return 0;
}
```

```text
6 15
```

Functions that do something return a `YoBool`, which is **0 on success**, as many functions of C do.

The names in capital letters are macros that take lists as they are. `YO_AT(X, I, J)` is short for
an array with `I` and `J` and the call `YoBuildAt(X, Array, 2)`. They need C, and at least one
element in the list. The functions behind them also take lists whose length is only known at run
time.

The rest of the guide uses an open context `C` and these names:

```c
YoType F32 = YoF32Type(), I32 = YoSignedType(32), U8 = YoUnsignedType(8);
```

## Contexts

`YoContextCreate` opens a device: `"cpu"` for the processor, `"rocm"` for the first GPU of AMD, or
`"rocm:N"` for GPU number `N`. It returns `NULL` if the device cannot be used, and
`YoGetLastError()` tells why.

A context owns its kernels, buffers and compiled code. `YoContextDispose` waits for all launches and
frees all of it. Objects of one context cannot be used in another, and only one thread may use a
context at a time. [Devices and memory](devices.md) has the settings, and how to use several
contexts.

## Buffers

A *buffer* is memory of the device. It has a type, which is that of all its elements, and a *shape*,
which is the length of each dimension. There are 0 to 8 dimensions. A buffer without dimensions has
one element:

```c
YoBufferRef Matrix = YO_BUFFER(C, F32, 2, 3);
YoBufferRef Number = YoCreateBuffer(C, F32, NULL, 0);
float Data[2][3] = {{1, 2, 3}, {4, 5, 6}}, Half = 0.5f;

if (YoWriteBuffer(Matrix, Data) || YoWriteBuffer(Number, &Half))
  puts(YoGetLastError());
```

The elements are in the order of rows without gaps, like those of an array in C: the last dimension
is contiguous. New memory contains anything, so write to a buffer before a kernel reads it.

`YoWriteBuffer` and `YoReadBuffer` copy all bytes. There are also functions for parts, for memory
without copies, and for copies from buffer to buffer, see [Devices and memory](devices.md).

`YoDisposeBuffer` frees a buffer before the end of its context. Launches that use it still finish.

## Types

| Type                                                        | Elements                                 |
| ----------------------------------------------------------- | ---------------------------------------- |
| `YoSignedType(N)`, `YoUnsignedType(N)`                      | integers of `N` bits, from 1 to 128      |
| `YoBoolType()`                                              | 0 or 1; the same as `YoUnsignedType(1)`  |
| `YoF16Type()`, `YoF32Type()`, `YoF64Type()`                 | floats of IEEE 754                       |
| `YoBF16Type()`                                              | 16 bits with the exponent of `F32`       |
| `YoF80Type()`, `YoF128Type()`                               | larger floats, which few devices have    |
| `YoF8E4M3FNType()` and ten others                           | small floats of 4, 6 and 8 bits          |
| `YoIndexType()`                                             | positions: 64 bits with a sign           |

In memory, an element takes the next power of two of its bits: 17 bits take 32, and 3 bits take 4.
Elements with less than 8 bits are packed, the first one in the lowest bits of a byte. So 8 elements
of `YoBoolType()` take one byte. The arithmetic always has the exact width.

What a device has no instructions for is an error when the kernel is compiled. Yo does not imitate
it. `YoContextSupportsType` tells this before.

**Types never change by themselves.** Both operands of an operation have the same type, and the
result has it too. `YoBuildCast` converts numbers, and `YoBuildBitCast` keeps the bits:

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, U8, 100), Y = YO_ARGUMENT(K, F32, 100);

YoTensorRef V = YoBuildCast(X, F32); /* From 0 to 255. */
YoBuildStore(Y, YoBuildDiv(V, YoConstInt(V, 255)));
```

- A cast to a smaller integer keeps the lowest bits.
- A cast from a float to an integer rounds to zero. The result is not certain if it does not fit.
- Integers wrap around when a result is too large, with or without a sign.

## Numbers

`YoConstInt(Like, 3)` and `YoConstReal(Like, 0.5)` make a number with the type of another value,
which is what most operations need. `YoCreateInt(K, I32, 3)` and `YoCreateReal(K, F32, 0.5)` name
the type. An integer is fine for floats, but a number with a fraction needs a type of floats.

## Operations on whole tensors

An argument of a kernel is a *tensor*: an array with a type and a shape. Operations work on each
element, and take tensors of the same shape:

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 4, 8), Y = YO_ARGUMENT(K, F32, 4, 8);

YoTensorRef Sum = YoBuildAdd(X, Y);
YoBuildStore(Y, YoBuildMul(Sum, YoConstReal(Sum, 0.5))); /* Y = (X + Y) / 2 */
```

A single number goes with every tensor, as `0.5` here. There is no other way to combine different
shapes. Axes say which element belongs to which.

The [reference](reference.md#operations) lists all operations: arithmetic, comparisons, bits,
rounding, and functions like `exp`, `sin` and `erf`.

## Axes

An *axis* stands for all indices from 0 to its length - 1. `YO_AT(X, I, J)` is the element of `X` at
the positions `I` and `J`. What is computed from an axis *depends* on it: it has one value for each
index.

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 4, 8);
YoTensorRef Shift = YO_ARGUMENT(K, F32, 8);
YoTensorRef Y = YO_ARGUMENT(K, F32, 4, 8);
YoTensorRef I = YoCreateAxis(K, 4), J = YoCreateAxis(K, 8);

/* Y[I][J] = X[I][J] + Shift[J] for all I and J. */
YoBuildStore(YO_AT(Y, I, J), YoBuildAdd(YO_AT(X, I, J), YO_AT(Shift, J)));
```

In C, this would be two loops around one line. But an axis is not a loop: it has no order. All
indices are computed as if at once, and the compiler decides about the order, threads and vectors.

Use the same axis for things that go together. With two different axes of the same length, all
indices of the first meet all of the second.

## Positions

A position is any value of the type `YoIndexType()`:

- an axis,
- a number, as `YoConstInt(I, 0)`,
- something computed from them, as `YoBuildAdd(I, YoConstInt(I, 1))`,
- the number of an iteration of a loop,
- an element of memory after `YoBuildCast(V, YoIndexType())`.

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 100), Y = YO_ARGUMENT(K, F32, 99);
YoTensorRef I = YoCreateAxis(K, 99);

/* The difference of neighbors. */
YoTensorRef Next = YO_AT(X, YoBuildAdd(I, YoConstInt(I, 1)));
YoBuildStore(YO_AT(Y, I), YoBuildSub(Next, YO_AT(X, I)));
```

The axis has 99 indices and not 100, so that `I + 1` stays below 100.

!!! warning

    Positions have to be inside of the shape. Yo checks those whose range it knows when the kernel
    is built, and none while the kernel runs. All others that are out of bounds read or write other
    memory.

Positions are numbers too: `YoBuildCast(I, F32)` is the index as a float. Arithmetic with positions
must not overflow.

## Reductions

A *reduction* combines a value over all indices of some axes, and takes these axes away.
`YO_SUM(V, J)` is the most frequent one. `YO_REDUCE` takes the operation: `YoAdd`, `YoMul`, `YoMin`,
`YoMax`, `YoAnd`, `YoOr` or `YoXor`.

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 8, 4);
YoTensorRef Most = YO_ARGUMENT(K, F32, 8);
YoTensorRef Total = YoAddArgument(K, F32, NULL, 0);
YoTensorRef I = YoCreateAxis(K, 8), J = YoCreateAxis(K, 4);
YoTensorRef V = YO_AT(X, I, J);

YoBuildStore(YO_AT(Most, I), YO_REDUCE(YoMax, V, J)); /* For each row. */
YoBuildStore(Total, YO_SUM(V, I, J));                 /* For all. */
```

The first result still depends on `I`, so it needs a place for each `I`. The second one depends on
no axis. `Total` has no dimensions, so it is used without `YO_AT`.

A reduction is a value like all others, and can be a part of a larger computation. The
[softmax](cookbook.md#softmax) has two of them.

- The order is not defined, so a sum of floats may differ a little between devices and numbers of
  threads.
- The type stays the same, so a sum of many small integers wraps around. Cast them to a wider type
  before the sum.
- Reductions do not work on positions. Cast them to an integer first.

## Stores

`YoBuildStore(Place, V)` changes the memory of a kernel. `Place` is an argument or variable as a
whole, or an element of it with `YO_AT`. Two rules explain almost all mistakes:

1. The value has the type of the place.
2. All axes that the value depends on are in the positions of the place. If one is not, it is not
   clear which index to store: use a reduction, or an update.

Stores take effect in the order of the calls. A value that was read before keeps the old elements,
also in a store that reads its own memory:

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 100);
YoTensorRef I = YoCreateAxis(K, 100);

/* Reverse X in place. */
YoBuildStore(YO_AT(X, I), YO_AT(X, YoBuildSub(YoConstInt(I, 99), I)));
```

If two indices lead to the same place, one of their values stays, and it is not certain which.

To choose for each element, `YoBuildSelect(Condition, A, B)` takes one of two values, and
`YoBuildStoreIf(Condition, Place, V)` only stores where the condition is true:

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 100);
YoTensorRef I = YoCreateAxis(K, 100);
YoTensorRef V = YO_AT(X, I), Zero = YoConstInt(V, 0);

/* Replace all negative numbers by 0. */
YoBuildStoreIf(YoBuildLt(V, Zero), V, Zero);
```

`YoBuildUpdateIf` does the same for the updates of the next section.

## Updates

`YoBuildUpdate(Op, Place, V)` combines the value with what is there. Any number of indices may lead
to the same place, and none of them gets lost:

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef Group = YO_ARGUMENT(K, U8, 1000);
YoTensorRef Price = YO_ARGUMENT(K, F32, 1000);
YoTensorRef Sums = YO_ARGUMENT(K, F32, 256);
YoTensorRef I = YoCreateAxis(K, 1000);

/* Sums[Group[I]] += Price[I] */
YoTensorRef Place = YO_AT(Sums, YoBuildCast(YO_AT(Group, I), YoIndexType()));
YoBuildStore(Sums, YoConstInt(Sums, 0));
YoBuildUpdate(YoAdd, Place, YO_AT(Price, I));
```

The operations are those of reductions. The place is always an element, except for memory without
dimensions.

## Bound tensors

`YO_BIND(V, J, I)` is the opposite of `YO_AT`: it is the tensor whose element at `J, I` is `V`. It
has to name all axes that `V` depends on. This names an intermediate result, to read it at other
positions:

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 10), Y = YO_ARGUMENT(K, F32, 9);
YoTensorRef I = YoCreateAxis(K, 10), J = YoCreateAxis(K, 9);

YoTensorRef Squares = YO_BIND(YoBuildMul(YO_AT(X, I), YO_AT(X, I)), I);
YoTensorRef Next = YO_AT(Squares, YoBuildAdd(J, YoConstInt(J, 1)));
YoBuildStore(YO_AT(Y, J), YoBuildAdd(YO_AT(Squares, J), Next));
```

A bound tensor does not have to be in memory: the compiler decides whether it stores the elements or
computes them where they are used.

## Variables and constants

`YO_VARIABLE` adds memory to a kernel that lives for one launch. Its elements have no certain value
before the first store. Most kernels need no variables, as each value can be used more than once.
They are for loops, and for memory that is changed step by step.

`YoCreateConstant` makes a tensor whose elements are known when the kernel is built. The data is
copied.

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 98), Y = YO_ARGUMENT(K, F32, 98);
YoTensorRef I = YoCreateAxis(K, 98), L = YoCreateAxis(K, 3);

const int64_t Three = 3;
const float Data[3] = {0.25f, 0.5f, 0.25f};
YoTensorRef Weights = YoCreateConstant(K, F32, &Three, 1, Data);

/* A copy of X with a zero at both ends. */
YoTensorRef Wide = YO_VARIABLE(K, F32, 100);
YoBuildStore(Wide, YoConstInt(Wide, 0));
YoBuildStore(YO_AT(Wide, YoBuildAdd(I, YoConstInt(I, 1))), YO_AT(X, I));

YoTensorRef Point = YO_AT(Wide, YoBuildAdd(I, L));
YoBuildStore(YO_AT(Y, I), YO_SUM(YoBuildMul(Point, YO_AT(Weights, L)), L));
```

Arguments come before variables, and neither can be added inside of a loop.

## Loops

A loop runs its iterations one after another. Everything between `YoBeginLoop` and `YoEndLoop`
belongs to it. Memory brings a value from one iteration to the next:

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef Heat = YO_ARGUMENT(K, F32, 100);
YoTensorRef I = YoCreateAxis(K, 98);
YoTensorRef One = YoConstInt(I, 1), Two = YoConstInt(I, 2);

YoBeginLoop(K, 1000);
YoTensorRef Middle = YO_AT(Heat, YoBuildAdd(I, One));
YoTensorRef Sides = YoBuildAdd(YO_AT(Heat, I), YO_AT(Heat, YoBuildAdd(I, Two)));
YoBuildStore(YO_AT(Heat, YoBuildAdd(I, One)),
             YoBuildAdd(YoBuildMul(Middle, YoConstReal(Middle, 0.5)),
                        YoBuildMul(Sides, YoConstReal(Sides, 0.25))));
YoEndLoop(K);
```

`YoBeginLoop` returns the number of the iteration, which starts with 0. It is a position, and the
same for all axes. Loops can be inside of others, and `YoEndLoop` ends the innermost one. A value
that was computed in a loop cannot be used after it: store it.

Each iteration launches its work again. So it should be a pass over much data, and not a loop over
single elements. For those, use an axis.

A loop of C around the calls works too. It runs while the kernel is built, and adds its body several
times. This is right for a few different steps, as in the [prefix sum](cookbook.md#prefix-sums).

## Conditions

A loop can also go on while something is true, and a block of steps can be left out. Both conditions
are a single value of `YoBoolType()`, without axes:

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 100);
YoTensorRef Halvings = YoAddArgument(K, I32, NULL, 0);
YoTensorRef I = YoCreateAxis(K, 100);
YoTensorRef V = YO_AT(X, I);
YoBuildStore(Halvings, YoConstInt(Halvings, 0));

/* Halve all numbers until none is above 1, but at most 50 times. */
YoTensorRef Most = YO_REDUCE(YoMax, V, I);
YoBeginWhile(K, YoBuildGt(Most, YoConstInt(V, 1)), 50);
YoBuildStore(X, YoBuildMul(X, YoConstReal(X, 0.5)));
YoBuildStore(Halvings, YoBuildAdd(Halvings, YoConstInt(Halvings, 1)));
YoEndLoop(K);

/* Without any halving, all numbers become 1. */
YoBeginIf(K, YoBuildEq(Halvings, YoConstInt(Halvings, 0)));
YoBuildStore(X, YoConstInt(X, 1));
YoEndIf(K);
```

The condition of `YoBeginWhile` is computed again before each iteration, from what the memory in it
contains then. `YoEndLoopWhile(K, Condition)` tests at the end instead, and its condition may use
values of the iteration. `YoBeginElse(K)` starts the other case of a block.

What does not run costs nothing. But each condition needs a result before the next step can start,
so a launch on a GPU waits for it. To choose for single elements, take `YoBuildSelect` or
`YoBuildStoreIf`.

## Dynamic sizes

All lengths are known numbers unless you ask for something else, and the code for them is the
fastest. If a length changes from launch to launch, `YoCreateDynamicSize` leaves it open. Then one
compiled kernel runs for buffers of any size:

```c
YoFunctionRef K = YoCreateKernel(C);
int64_t N = YoCreateDynamicSize(K);
YoTensorRef X = YO_ARGUMENT(K, F32, N, 8), Y = YO_ARGUMENT(K, F32, 8);
YoTensorRef I = YoCreateAxis(K, N), J = YoCreateAxis(K, 8);

/* The mean of each column. */
YoTensorRef Sum = YO_SUM(YO_AT(X, I, J), I);
YoBuildStore(YO_AT(Y, J), YoBuildDiv(Sum, YoBuildCast(YoGetSizeValue(K, N), F32)));
```

- `N` goes wherever a length goes: into shapes, axes and variables. A constant can be added, as in
  `N - 2`, but there is no other arithmetic with it.
- `YoGetSizeValue` is the length as a number to compute with.
- Each launch finds `N` in the shapes of its buffers, so an argument has to have it. All places with
  the same `N` need the same length, and the launch fails otherwise.
- `YoIsDynamicSize` tells which lengths are dynamic.

Known and dynamic lengths can be mixed, as here. [Performance](performance.md#known-and-dynamic-sizes)
tells what a dynamic length costs.

## Functions

A function computes one value from others, and kernels and other functions call it:

```c
YoFunctionRef Mix = YoCreateFunction(C);
YoTensorRef A = YoAddArgument(Mix, F32, NULL, 0);
YoTensorRef B = YoAddArgument(Mix, F32, NULL, 0);
YoTensorRef T = YoAddArgument(Mix, F32, NULL, 0);
YoSetResult(Mix, YoBuildFMA(T, YoBuildSub(B, A), A)); /* A + T * (B - A) */

YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 50), Y = YO_ARGUMENT(K, F32, 50);
YoTensorRef I = YoCreateAxis(K, 50);
YoTensorRef V = YO_AT(X, I);
YoBuildStore(YO_AT(Y, I), YO_CALL(Mix, V, YO_AT(Y, I), YoConstReal(V, 0.25)));
```

The arguments of a function are values and not memory, so there is nothing to store to. They can be
tensors with a shape, and so can the result: `YO_BIND` makes one from axes of the function. A result
must not depend on an axis that is not bound. Arguments of a call have exactly the type and the
shape of those of the function.

A call costs nothing when the kernel runs, as the compiler optimizes both together. A function
cannot call itself.

The first call, compilation or launch *closes* a function or kernel: nothing can be added after
that.

## Launches

`YO_LAUNCH(K, In, Out)` runs a kernel with one buffer for each argument, in the order in which the
arguments were added. The types and shapes have to be the same.

Launches, reads and writes of a context take effect in their order. The processor has finished when
a launch returns. A GPU may still run, and `YoReadBuffer` and `YoContextWait` wait for it. So a
mistake that only the GPU finds may be the result of these functions.

What a kernel stores into must not share memory with another argument of the same launch. Two
arguments that are only read may be the same buffer. To work in place, build a kernel with one
argument that it reads and writes.

`YoCompileKernel` compiles without a launch, to find mistakes early or to have a fast first launch.
Equal kernels of a context are compiled once, and the [cache on disk](devices.md#compiled-kernels)
keeps them for the next process.

## Errors

- Functions that do something return a `YoBool`, which is 0 on success.
- Functions that build or create something return `NULL` after a mistake, and accept `NULL` where
  they take a value.
- `YoGetLastError()` is the text of the last error of this thread.

A kernel remembers its first mistake. So there is no need to check each call: `YoCompileKernel` and
`YoLaunchKernel` fail with the first mistake of the kernel.

```c
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, F32, 4), I = YoCreateAxis(K, 4);
YoBuildStore(YO_AT(X, I), YO_AT(X, YoBuildAdd(I, YoConstInt(I, 1))));
if (YoCompileKernel(K))
  puts(YoGetLastError());
```

```text
'yo.load' op reaches position 4 of a dimension of length 4
```

Some frequent texts, and what to do:

| Text                                                          | Reason                                    |
| ------------------------------------------------------------- | ----------------------------------------- |
| two operands have different types; cast one of them           | types never change by themselves           |
| a value has another type than its memory; cast it             | the same for a store                      |
| the value depends on an axis that the place does not have ... | a reduction or an update is missing       |
| a position needs the type of an index; cast it                | `YoBuildCast(V, YoIndexType())` is missing |
| a scalar that depends on axes is used with a tensor ...       | use `YO_AT` for the tensor too            |
| a function cannot change after its first use                  | it was called, compiled or launched       |
| this device has no instructions for ...                       | cast to a type that the device has        |

These mistakes are **not** found, and the result is not certain:

- positions out of bounds that depend on data,
- divisions of integers by zero, and quotients that do not fit into their type,
- shifts by the width of the type or more,
- reads of memory before the first store.

`YoPrintFunctionToString` returns a function as text, to look at what was built. The [environment
variables](compiler.md#environment-variables) show what the compiler makes of it.

## Limits

- Lengths are known when the kernel is built, or come from the shapes of the buffers. They cannot
  depend on what a buffer contains.
- There are at most 8 dimensions, and none of length 0.
- There is no operation for prefix sums or sorting.
- A context has one device. Kernels live as long as their context.
