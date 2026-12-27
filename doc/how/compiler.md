# The compiler

`yo_compile` turns the description of a kernel into machine code. The compiler is made of passes of
MLIR and LLVM, and of its own passes where these need decisions.

```text
calls of C
  -> dialect yo        values over axes
  -> linalg, tensor    loops without an order
  -> steps             functions that the device runs at once
  -> commands          the order of steps, and a plan for memory
  -> tiles, vectors    loops that fit caches and registers
  -> LLVM              machine code
```

[`YOPI_DUMP`](environment.md#look-at-a-kernel) prints a kernel after each stage.

## 1. The dialect yo

Each call of the interface adds an operation to a function in the dialect `yo` of MLIR. It says all
that the interface can say, and nothing about how it is computed. All values are immutable, also
memory: a store returns a new tensor, and later reads use that one. So an old value can never be
changed by a later store.

The first program of the [quick start](../start.md) looks like this:

```text
module {
  yo.kern @kern0(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %0 = yo.const 2.000000e+00 : f32
    %1 = yo.axis 0 : 4
    %2 = yo.load %arg0[%1] : tensor<4xf32>
    %3 = yo.load %arg1[%1] : tensor<4xf32>
    %4 = yo.mul %0, %2 : f32, f32
    %5 = yo.add %4, %3 : f32, f32
    %6 = yo.store %5, %arg1[%1] : f32, tensor<4xf32>
    yo.ret %arg0, %6 : tensor<4xf32>, tensor<4xf32>
  }
}
```

Definitions are put into their callers here, and equal operations are joined.

## 2. Loops on tensors

Each bound tensor, reduction and store becomes a `linalg.generic`: a set of loops with the
computation of one element. Axes become its loops.

Then computations are joined. If a tensor is read only once, its computation moves into the loops
of the reader, and needs no memory. The same happens if it costs less than memory would. Long
reductions with few results are split, so that threads can share them.

## 3. Steps

The kernel is cut into *steps*. A step is what the device runs at once: loops that write one
tensor. Each one becomes a function of its own, and the kernel only launches them.

## 4. Memory

MLIR decides which tensors can share memory, and copies as little as possible. Tensors that live
inside of the kernel are placed in one block of memory, the *arena*. Those that are not needed at
the same time overlap. The arena belongs to the context, and all its kernels share it.

What is left of the kernel is a list of *commands*: run a step, copy memory, repeat commands, or
exchange two buffers. A loop that computes a tensor from its own old elements gets two buffers and
exchanges them, instead of copying.

## 5. Tiles and vectors

There are three shapes of loops on the processor:

- A sum of products, like a matrix product, computes a block of results at once that fills the
  registers. What it reads most often is copied to memory without gaps first.
- A transposition goes through squares as large as a vector.
- All others run element by element, and LLVM makes vectors of them.

One loop is divided into *units of work*, which the threads share. On a GPU, all parallel loops are
divided, and each work item does one unit.

Elements smaller than a byte are packed at this stage: an access becomes one to a byte, with shifts
and masks.

## 6. Machine code

LLVM optimizes the steps for the processor or GPU of this computer, and writes an object file. Where the C
library has vector functions, as glibc does in `libmvec`, functions like `yo_exp` use them on the
processor.

The object file and the commands go into the [cache](cache.md). A launch goes through the list of
commands and runs the steps.

## Source files

| File                     | What it does                                              |
| ------------------------ | --------------------------------------------------------- |
| `src/ir.td`              | the operations of the dialect                             |
| `src/lower.cpp`          | axes become loops of `linalg.generic`                     |
| `src/fuse.cpp`           | joins computations, and splits long reductions            |
| `src/step.cpp`           | cuts the kernel into steps                                |
| `src/mem.cpp`            | gives tensors memory                                      |
| `src/order.cpp`          | writes the commands, and places memory in the arena       |
| `src/tile.cpp`           | cuts loops to fit registers and caches                    |
| `src/vec.cpp`            | makes vectors                                             |
| `src/flat.cpp`           | turns what is left of linalg into loops                   |
| `src/bits.cpp`           | packs elements that are smaller than a byte               |
| `src/emit.cpp`           | translates the steps to LLVM and to an object file        |
| `src/build.cpp`          | runs all of them, with the caches around                  |
