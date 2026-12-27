# The compiler

```text
calls of the interface
  -> dialect yo        values over axes
  -> linalg, tensor    loops without an order
  -> steps             functions that the device runs at once
  -> commands          the order of steps, and a plan for memory
  -> tiles, vectors    loops that fit caches and registers
  -> LLVM              machine code
```

1. **Values.** Each call adds an operation to a function in the dialect `yo` of MLIR. All values are
   immutable, also memory: a store returns a new tensor. Functions are put into their callers here.
2. **Loops.** Each bound tensor, reduction and store becomes a `linalg.generic`. If a tensor is only
   read once, or costs less than memory would, its computation moves into its reader. Something
   expensive that a long reduction and others need, like the `exp` of a softmax, is kept instead.
   So is all that a product would compute again and again in its innermost loop. Long reductions and
   large updates are split, so that threads can share them. Sums of bits count whole words of 64, and
   the operand that all rows of a large product read is copied once, to panels as wide as the
   registers.
3. **Steps.** The kernel is cut into functions that write one tensor each. Operations on the same
   rows become one step, so that a row stays in the first cache until it is done.
4. **Memory.** MLIR decides which tensors share memory. Those inside of the kernel are in one block,
   the *arena*, where they overlap if they are not needed at the same time. A loop that computes a
   tensor from its own old elements exchanges two buffers instead of copying, and copies only what
   the step does not replace.
5. **Tiles.** On the processor, a matrix product computes a block of results that fills the registers,
   and copies what it reads most often to memory without gaps. A few sums with a common operand, as in
   a matrix times a vector, run at once. A transposition goes through squares of whole cache lines.
   Comparisons and choices between bits and larger elements use vectors of 32 or 64 elements. All else
   runs element by element, and LLVM makes vectors of it.
6. **Threads.** One loop is divided into units of work. Each thread begins with the same units in each
   launch, whose memory is still in its caches, and then helps the others. Units along a row begin at a
   cache line. Short steps run on the
   calling thread alone. On a GPU, each work item does one unit.
7. **Machine code.** LLVM writes an object file. A launch goes through the commands and runs the steps.
   With the same buffers as the last time, it does not check them again.

The folders of the source follow this: `src/yo/IR` has the dialect, `Transforms` one file for each
pass, `Target` the way to machine code, and `Runtime` the devices. `src/yo/Pipeline.h` lists the
passes in their order. `src/yo-c` is the C interface, which only calls that of C++.

## The cache

Compiled kernels stay in the memory of the context, and on disk in `$HOME/.yo`. The name of a file is
a hash of the kernel, the device with its features and caches, and the source of Yo. The folder can be
deleted at any time, and is kept below 512 MiB. It contains code that will run, so Yo does not use a
folder that others can write to. Problems with the cache are not errors.

## Environment variables

| Variable     | Effect                                                                          |
| ------------ | ------------------------------------------------------------------------------- |
| `YO_THREADS` | the number of threads on the processor, instead of one for each core            |
| `YO_HOME`    | the folder of the cache; its parent has to exist                                |
| `YO_CACHE=0` | do not use the disk                                                             |
| `YO_LOG=1`   | print whether each kernel was found on disk                                     |
| `YO_DUMP`    | print the kernel after these stages: a list, or `all`                           |
| `YO_VERIFY=1`| check the kernel after each pass of MLIR                                        |
| `ROCM_PATH`  | where to look for the libraries of ROCm first                                   |

The stages are `yo`, `linalg`, `step`, `loop` (on memory, with vectors), `llvm` (the dialect), `ir`
(after the optimizer of LLVM) and `asm`. A kernel from the cache is not compiled, so turn it off too:

```sh
YO_CACHE=0 YO_DUMP=step,asm ./program
```
