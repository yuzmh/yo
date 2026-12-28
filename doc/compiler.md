# The compiler

```text
calls of yo.h
  -> dialect yo        values over axes
  -> linalg, tensor    loops without an order
  -> steps             functions that the device runs at once
  -> commands          the order of steps, and a plan for memory
  -> tiles, vectors    loops that fit caches and registers
  -> LLVM              machine code
```

## The stages

1. **Values.** Each call of the interface adds an operation to a function in the dialect `yo` of
   MLIR. All values are immutable, also memory: a store returns a new tensor. Functions are put into
   their callers here.
2. **Loops.** Each bound tensor, reduction and store becomes a `linalg.generic`, a loop nest without
   an order. Then the nests are joined and changed, as the next section tells.
3. **Steps.** The kernel is cut into functions that write one tensor each. Operations on the same
   rows become one step, so that a row stays in the first cache until it is done.
4. **Memory.** MLIR decides which tensors share memory. Those inside of the kernel are in one block,
   the *arena*, where they overlap if they are not needed at the same time. A loop that computes a
   tensor from its own old elements exchanges two buffers instead of copying, and copies only what
   the step does not replace.
5. **Tiles and vectors.** Loops are cut to what fits the registers and the caches, and become vectors.
   What cannot becomes loops over single elements, and LLVM makes vectors of these.
6. **Machine code.** LLVM optimizes each step and writes an object file. All of them are linked in
   memory for a processor, and by the linker of ROCm for a GPU.

## Loops

These rules work on any loop nest with the right form, wherever it came from. The costs that they
compare come from the registers and caches of the device.

- **Fusion.** If a tensor is only read once, or costs less than memory would, its computation moves
  into its reader. Something expensive that a long reduction and others need, like the `exp` of a
  softmax on a processor, is kept instead. So is all that a product would compute again and again in its innermost
  loop.
- **Shared reductions.** A long reduction with few results is cut into pieces, so that threads can
  share it. On a GPU, 32 items add every 32nd element of a row, and read whole cache lines together.
  Large updates are split too.
- **Joined sums.** A sum over several axes that lie next to each other in all operands is one longer
  sum.
- **Words of bits.** A sum of logic on single bits counts whole words of 64, whatever dimension the
  sum has.
- **Panels.** The operand that all rows of a large product read is copied once, to panels as wide as
  the registers. All threads share the copy. Smaller operands are only turned or unpacked if their
  elements are read often enough to pay for it.

## Tiles and vectors

- **Products** compute a block of results that fills the registers. The size of the block depends on
  their number and width, and on the loops that the operands do not have.
- **One size for all blocks.** If the last block of a row or column is not whole, or if nobody knows,
  it is computed as a whole one in memory of its own, and only the needed part is kept. So there is
  no slow code for the edges. While the step runs, it decides whether to copy the operands: small
  ones with whole blocks are read where they are.
- **Transpositions** go through squares of whole cache lines.
- **Rows** that are far apart are loaded before they are needed.
- **Pairs.** A product of integers of at most 16 bits with sums of 32 bits takes two iterations at
  once on processors of the x86 family, which have an instruction for it.
- **Small elements** of 1, 2 and 4 bits are read and written by whole bytes or words.
- **Functions** such as `exp` and `sin` are computed in place, so that they become vectors too.

## Machine code

Each step is a module of LLVM of its own, so that threads can compile several steps at once. LLVM runs
its usual optimizations. Yo tells it how often to unroll long sums, and not to unroll loops whose
body is already large.

If the operands of a step are much larger than the last cache, and the step never reads its result
again, the result is written past the caches. This saves reading the old contents of the memory.

With dynamic lengths, the module has both versions, and the launch takes the one that fits.

## Work items

A GPU runs 32 or 64 items as a *wave*, which read and compute at the same time. The compiler gives
them neighboring units, and tells LLVM which numbers all of them have in common. Then an address or
an element that a whole wave needs is computed or read once.

- **Products** give each item a block of up to 128 results, which stay in its registers. Large blocks
  read the operands less often. Short products get smaller blocks, so that all units have work.
- **The last block moves back** if it would not be whole. It computes some results of its neighbor
  again, which is faster than loops for the rest. Steps that add to their result cannot do this.
- **Small elements** are read as whole words. For `yo_i8`, LLVM then finds the instructions that add
  four products at once.
- **Cheap results are computed again**, up to about the cost of `exp`. The memory of a GPU is slower
  than its arithmetic, so this takes less time than to store and to read them.
- **Many updates of few elements**, like those of a histogram, go to a copy in memory of the group
  first. Then the group adds this copy to the result once.

## Dynamic sizes

A dynamic length is an argument of the steps that need it. Blocks, vectors and unrolled loops keep
their fixed size, and loops for the rest follow them. Where a decision needs a length, the compiler
takes 1024. The kernel keeps a formula for all that depends on the length: units of work, the size of
temporary memory, and lengths that follow from others, like the number of pieces of a sum. For
products, a launch joins units until each core has about three, since each unit copies operands. A
launch fills them in, and keeps the result until the shapes change.

## Launches

One loop of each step is divided into units of work. Each thread begins with the same units in each
launch, whose memory is still in its caches, and then helps the others. Units along a row begin at a
cache line. Short steps run on the calling thread alone. On a GPU, each work item does one unit.

A launch goes through the commands and runs the steps. With the same buffers as the last time, it does
not check them again.

## The source

The interface is `include/yo.h`, and the rest is in `src/yo`:

| Files                                                            | Language          | What                                                    |
| ---------------------------------------------------------------- | ----------------- | ------------------------------------------------------- |
| `core.c`, `pool.c`, `buf.c`, `run.c`, `disk.c`, `cpu.c`, `rocm.c` | C17               | contexts, buffers, threads, launches, cache and devices |
| `fn.cc`, `comp.cc`, `jit.cc`                                     | C++20 with MLIR   | build kernels, run the passes, load code                |
| `ir/`                                                            | C++20 with MLIR   | the dialect `yo`                                        |
| `pass/`                                                          | C++20 with MLIR   | one file for each pass                                  |
| `emit/`                                                          | C++20 with LLVM   | the way to machine code                                 |

The parts in C know nothing of the compiler. A compiled kernel is one block of bytes that has all
that a launch needs, without pointers, so to save a kernel is to write this block. The passes are
listed at the top of `pass/pass.h`, and run in the order that `comp.cc` gives them.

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
