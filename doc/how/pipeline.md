# From calls to machine code

A kernel passes through the same stages, whether a program in C or in Python describes it.

```text
calls of yo.h
  -> yo                values over axes, a dialect of MLIR
  -> linalg            loops without an order, on tensors
  -> steps             functions that the device runs one after another
  -> loops, vectors    on memory, cut for the device
  -> LLVM              machine code
  -> launch
```

## 1. Values

Each call of the interface adds an operation of the dialect `yo`. All values are immutable, also
memory: a store gives a new tensor. So a value that was loaded before a store keeps the old
elements. Functions become a part of their callers here.

The first stage refuses types that the device cannot compute with.

## 2. Loops without an order

Each bound tensor, reduction and store becomes a `linalg.generic`: a nest of loops whose order is
open. Then the nests change. What this costs or saves follows from the registers and caches of the
device.

- **Join.** The computation of a tensor moves into its reader if the tensor is only read once, or if
  computing it again costs less than memory. An expensive one stays in memory if a long reduction
  would repeat it, like the `exp` of a softmax on a processor. Sums over several axes that lie next
  to each other in all operands become one longer sum.
- **Count bits.** On a processor, a sum of logic on single bits counts whole words of 64 bits.
- **Copy operands.** A product reads its operands many times. One that is not contiguous along the
  vectors, or that has less than 8 bits, is copied first, if it is read often enough. The operand
  that all rows of a large product read is copied once, to panels as wide as the registers, and all
  threads share the copy.
- **Cut long sums.** A long sum with few results is cut into pieces that can run at the same time,
  and that are added at the end.

## 3. Steps

The kernel is cut into _steps_. A step is a function that writes one tensor, with all operations
that belong into the same loops. `yo_fnsteps` tells how many there are. What is left of the kernel
is a list of commands: launch a step, begin a loop, test a condition.

MLIR decides which tensors share memory. Those between the steps lie in one block, the _arena_,
where they overlap if they are not needed at the same time. A loop that computes a tensor from its
own old elements gets two buffers and exchanges them, instead of copying.

## 4. Loops for the device

One loop nest of each step is divided into _units_ of work. A thread runs one unit after another,
and a work item of a GPU runs one. How a unit looks depends on the device; see [Processors and
GPUs](devices.md).

## 5. Vectors and machine code

The innermost loops become vectors, and all others loops over single elements, which LLVM may turn
into vectors. Functions such as `exp` and `sin` are computed in place, so that they become vectors
too. Elements of 1, 2 and 4 bits are read and written by whole bytes or words.

Each step becomes a module of LLVM and an object file, and threads compile several steps at once.
The object files are linked in memory for a processor, and by the linker of ROCm for a GPU. The
result is one block of bytes without pointers, the _image_, which has all that a launch needs. The
cache and `yo_fnsave` write this block.

## Dynamic lengths

A [dynamic length](../c/sizes.md) is an argument of the steps that need it.

- Blocks and vectors keep a fixed size, and the ends of the loops are computed apart.
- Where a decision needs a length, the compiler takes 1024.
- The image has formulas for what depends on the length: the number of units, the size of the arena,
  and lengths that follow from others, such as the number of pieces of a sum. A launch computes
  them, and keeps the results until the shapes change.
- On a processor, a launch joins small units until there are about as many as it would have with
  known lengths.

## Launches

A launch goes through the commands, and runs the steps in their order. If the buffers are those of
the last launch, it does not check them again.

## Caches

| What             | Where                                     | Key                                                     |
| ---------------- | ----------------------------------------- | ------------------------------------------------------- |
| compiled kernels | the context, until it is closed           | the content of the kernel                               |
| compiled kernels | `$HOME/.yo`, or the folder in `YO_HOME`   | a hash of the kernel, the device and the version of Yo  |

- The folder is kept below 512 MiB: the files that were not used for the longest time go first. It
  can be deleted at any time.
- It contains code that will run. So Yo does not use a folder that belongs to another user, or that
  others can write to.
- If the folder cannot be used, kernels are compiled in each process. This is not an error.

## Look inside

Environment variables show what happens to a kernel, and change it:

| Variable      | Effect                                                                           |
| ------------- | -------------------------------------------------------------------------------- |
| `YO_DUMP`     | prints each kernel after the named stages to stderr: a list of them, or `all`    |
| `YO_LOG=1`    | prints whether each kernel was found on disk                                     |
| `YO_VERIFY=1` | checks the kernel after each pass of MLIR                                        |
| `YO_CACHE=0`  | does not use the disk                                                            |
| `YO_HOME`     | the folder of the cache; its parent has to exist                                 |
| `YO_THREADS`  | the number of threads on a processor, instead of one for each physical core      |
| `ROCM_PATH`   | where to look for the libraries of ROCm first                                    |

The stages of `YO_DUMP` are:

| Stage    | What it prints                                                     |
| -------- | ------------------------------------------------------------------ |
| `yo`     | the values, as the program built them                              |
| `linalg` | the loops without an order, after they were joined                 |
| `step`   | the steps, with their loops cut for the device                     |
| `loop`   | the loops on memory, with vectors                                  |
| `llvm`   | the dialect `llvm` of MLIR                                         |
| `ir`     | the code of LLVM after its optimizer                               |
| `asm`    | the machine code as text                                           |

A kernel from the disk is not compiled, so turn the cache off too:

```sh
YO_CACHE=0 YO_DUMP=step,asm ./program
```

## Source

The interface is `include/yo.h`, and the rest is in `src/yo`:

| Files                       | What they do                                                          |
| --------------------------- | --------------------------------------------------------------------- |
| `core.c`, `buf.c`, `run.c`  | errors, types and memory; contexts and buffers; kernels and launches  |
| `pool.c`, `disk.c`          | the threads; the cache on disk                                        |
| `cpu.c`, `rocm.c`           | the two devices                                                       |
| `fn.cc`                     | builds kernels and functions                                          |
| `comp.cc`                   | runs the stages in their order                                        |
| `jit.cc`                    | loads code for the processor                                          |
| `ir/`                       | the dialect `yo`                                                      |
| `pass/`                     | the stages on MLIR, one file for each; `pass.h` lists them            |
| `emit/`                     | from the steps to LLVM and object files                               |

The files in C know nothing about the compiler, and those in C++ are the only ones that use MLIR and
LLVM.
