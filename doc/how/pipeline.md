# From calls to machine code

A kernel passes through the same stages, whether a program in C or in Python describes it. The
_compiler_ is the part of Yo that turns the calls into machine code, with MLIR and LLVM.

```text
calls of yo.h
  -> yo                values over axes, a dialect of MLIR
  -> linalg            loops without an order, on tensors
  -> steps             functions that the device runs one after another
  -> loops, vectors    on memory, cut for the device
  -> LLVM              machine code
  -> image             one block of bytes, for the cache and the launch
  -> launch
```

This page follows one kernel through all of them. It subtracts the mean of 1000 numbers from each:

```c
yo_kern_t *f = yo_kernel (c, "center");
yo_val_t x = yo_arg (f, yo_f32, 1000), y = yo_arg (f, yo_f32, 1000);
yo_val_t i = yo_axis (f, 1000), v = yo_load (f, x, i);
yo_val_t mean = yo_mul (f, yo_sum (f, v, i), yo_num (f, v, 0.001));

yo_store (f, y, yo_sub (f, v, mean), i);

if (yo_compile (f))
    puts (yo_lasterr ());

assert (yo_ksteps (f) == 2 && yo_ktmp (f) == 64);
```

The output of the stages below comes from `YO_CACHE=0 YO_DUMP=all` on a processor with vectors of
256 bits, and is shortened. More about these variables in [Look inside](#look-inside).

## 1. Values

Each call of the interface adds an operation of the dialect `yo`:

```text
%0 = yo.const 1.000000e-03 : f32
%1 = yo.axis 0 : 1000
%2 = yo.load %arg0, %1 : (tensor<1000xf32>, index) -> f32
%3 = yo.reduce %2, %1 {kind = 0 : i32} : (f32, index) -> f32
%4 = yo.mul %3, %0 : (f32, f32) -> f32
%5 = yo.sub %2, %4 : (f32, f32) -> f32
%7 = yo.store %5, %arg1, %1 : (f32, tensor<1000xf32>, index)
                              -> tensor<1000xf32>
return %arg0, %7 : tensor<1000xf32>, tensor<1000xf32>
```

- All values are immutable, also memory: a store gives a new tensor. So a value that was loaded
  before a store keeps the old elements. The kernel returns what its arguments contain in the end.
- Integers have a sign or not in this dialect, as in `si32` and `ui8`, so that one `yo.div` is
  enough. It says all that the interface can say, and nothing about how it is computed.
- Types, shapes and positions are checked here, while the program builds the kernel. So most
  [mistakes](../c/errors.md) are found before anything is compiled.
- Functions become a part of their callers here, by copies of their operations.
- An update for which each index has an element of its own becomes a load, an operation and a store.
  A `yo_storeif` becomes a choice between the new and the old element in this case.

When the kernel is compiled, these stages begin:

1. Operations are simplified, and equal ones are joined.
2. Types that the device cannot compute with are refused.
3. Operations on whole tensors become operations on their elements. A cheap element of a bound
   tensor, with about 8 cycles or less, is computed where it is loaded.

## 2. Loops without an order

Each bound tensor, reduction and store becomes a `linalg.generic`: a nest of loops whose order is
open. The axes are the loops. An update becomes a `yo.scatter`.

```text
%2 = linalg.generic {... iterator_types = ["reduction"]}
     ins(%arg0 : tensor<1000xf32>) outs(%1 : tensor<f32>) {
^bb0(%in: f32, %out: f32):
  %5 = arith.addf %out, %in fastmath<reassoc,contract> : f32
  linalg.yield %5 : f32
} -> tensor<f32>
%4 = linalg.generic {... iterator_types = ["parallel"]}
     ins(%arg0 : tensor<1000xf32>) outs(%3 : tensor<1000xf32>) {
^bb0(%in: f32, %out: f32):
  %extracted = tensor.extract %2[] : tensor<f32>
  %5 = arith.mulf %extracted, %cst fastmath<contract> : f32
  %6 = arith.subf %in, %5 fastmath<contract> : f32
  linalg.yield %6 : f32
} -> tensor<1000xf32>
```

`contract` allows to round a product and a sum once. `reassoc`, an open order, is only at the sums
of reductions.

Then the nests change, in this order. What this costs or saves follows from the registers and caches
of the device.

- **Join.** The computation of a tensor moves into its reader if the tensor is only read once, or if
  computing it again costs less than memory. An expensive one stays in memory if a long reduction
  would repeat it, like the `exp` of a softmax on a processor. A joined nest reads at most 12
  tensors.
- **Separate pairs.** A sum over all pairs of rows of two operands, such as the sum of a whole
  matrix product, reads both again and again. It becomes a product with a result for each pair, and
  a sum of these, if there are at most 16777216 pairs. Sums over several axes that lie next to each
  other in all operands become one longer sum.
- **Count bits.** A sum of logic on single bits counts whole words of 64 bits.
- **Copy operands.** A product reads its operands many times. One that is not contiguous along the
  vectors, or that has less than 8 bits, is copied first, if each element is read 8 times or more.
  The operand that all rows of a large product read is copied once, to panels as wide as the
  registers, and all threads share the copy.
- **Cut long sums.** A long sum with few results is cut into pieces that can run at the same time,
  and that are added at the end. On a processor, this begins at 131072 terms. On a GPU, it begins at
  512, and 32 neighbors each add every 32nd element.
- **Widen sums.** A sum, `any` or `all` of numbers below a byte uses whole ones until its end.

## 3. Steps

The kernel is cut into _steps_. A step is a function that writes one tensor, with all operations
that belong into the same loops. `yo_ksteps` tells how many there are. What is left of the kernel is
a list of commands:

```text
func.func @k0(%arg0: memref<1000xf32>, %arg1: memref<1000xf32>) {
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<f32>
  yo.step %arg0, %alloc {callee = @k0_1, ...}
  yo.step %arg0, %alloc, %arg1 {callee = @k0_0, ...}
  return
}
```

| Command   | What it does                                                           |
| --------- | ---------------------------------------------------------------------- |
| step      | runs a step                                                            |
| copy      | copies a tensor, or only the parts that the next step does not replace |
| loop, end | repeats the commands in between                                        |
| exchange  | exchanges two places of memory                                         |
| test      | reads a condition from the device, and waits for it                    |
| if, else  | leaves out commands                                                    |

So a loop of a kernel costs no code on the device, and a condition only stops the program that
launches, and not the GPU.

On a processor, operations that compute a row from the same row of other tensors share the loop over
the rows, if a row takes at most 16 KiB. What one leaves for the next stays in the first cache then.
A product with a long sum, which reads the same operand for many results, is a step of its own.

On a GPU, such steps become the _phases_ of one launch, if the rows do not fit into the caches all
together. Each group of work items has one row. It runs one phase after another, and waits between
them until all its items are done. So the memory is read once, and the later phases find the row in
the cache.

### Memory between the steps

MLIR decides which tensors share memory, so that a step works in place if it only needs the old
element at the place that it writes. The tensors that are left lie in one block, the _arena_:

1. Each tensor has a _live range_: from the first command that uses it to the last. What enters or
   leaves a loop is in use for the whole loop.
2. The tensors get their places from the largest to the smallest one. Each goes into the smallest
   gap between those that are in use at the same time, or else behind them. Every place is at a
   multiple of 64 bytes.
3. The end of the last one is the size of the arena, which `yo_ktmp` tells. In the example, it is
   the sum: 4 bytes, which take 64.

A loop that computes a tensor from its own old elements gets two places and exchanges them, instead
of copying. All kernels of a context share one arena, as launches run one after another. It grows
when a kernel needs more.

Small copies inside of a step do not lie in the arena, but on the stack of the thread, with at most
256 KiB each. Constants of `yo_data` are a part of the image, and are copied to the device once.

## 4. Loops for the device

One loop nest of each step is divided into _units_ of work. A thread runs one unit after another,
and a work item of a GPU runs one. The numbers of the first unit and of the one after the last are
the last arguments of the step:

```text
func.func private @k0_0(%arg0: tensor<1000xf32>, %arg1: tensor<f32>,
                        %arg2: tensor<1000xf32>, %arg3: index, %arg4: index)
    attributes {yo.step, yo.units = 1 : i64, yo.work = 157 : i64}
  %0 = arith.muli %arg3, %c1008 : index
  %1 = arith.maxsi %0, %c0 : index
  %2 = arith.muli %arg4, %c1008 : index
  %3 = arith.minsi %2, %c1000 : index
  scf.for %arg5 = %1 to %3 step %c1 ...
```

`yo.work` is about the time of the whole step in nanoseconds on one thread. A step that is this
short gets a single unit. For a GPU, the same step has 1000 units, one for each element. How a unit
looks depends on the device; see [Processors and GPUs](devices.md).

## 5. Vectors and machine code

These stages work on each step alone, and on several steps at the same time:

1. Operations that were cut to the size of registers become operations on vectors.
2. The tensors in a step become memory.
3. All that is left of `linalg` becomes loops over single elements.
4. Functions like `exp` are computed in place, so that they become vectors too. On a processor, the
   functions of the C library do the rest, also for whole vectors where the library has these.
5. On a processor, rows that lie far apart are loaded early.
6. Elements of 1, 2 and 4 bits are read and written by whole bytes or words.
7. Vectors with several dimensions become rows, and on x86, products of small integers are added in
   pairs.

```text
scf.for %arg5 = %1 to %3 step %c1 {
  %4 = memref.load %arg0[%arg5] : memref<1000xf32>
  %5 = memref.load %arg1[] : memref<f32>
  %6 = arith.mulf %5, %cst fastmath<contract> : f32
  %7 = arith.subf %4, %6 fastmath<contract> : f32
  memref.store %7, %arg2[%arg5] : memref<1000xf32>
}
```

Each step becomes a module of LLVM. LLVM optimizes it for exactly this processor or GPU, with its
level `O3`, and makes vectors of the loops over elements. It knows that the memory of the arguments
does not overlap and is aligned to 64 bytes. This is the inner loop of the example, which subtracts
32 numbers at a time:

```text
vmovaps  -96(%r11,%rbx,4), %ymm2
vmovaps  -64(%r11,%rbx,4), %ymm3
...
vsubps   %ymm1, %ymm2, %ymm2
vsubps   %ymm1, %ymm3, %ymm3
...
vmovaps  %ymm2, -96(%r10,%rbx,4)
vmovaps  %ymm3, -64(%r10,%rbx,4)
...
addq     $32, %rbx
cmpq     %rbx, %rcx
jne      .LBB0_4
```

The result is an object file for each step. The files are linked in memory for a processor, and by
`amd_comgr`, the linker of ROCm, for a GPU of AMD. For one of NVIDIA, the files are PTX, which its
driver compiles and links. The cache on disk keeps the result.

## 6. The image

A compiled kernel is one block of bytes without pointers, the _image_. The cache and `yo_ksave`
write this block, and a launch needs nothing else:

| Part               | Contents                                                                |
| ------------------ | ----------------------------------------------------------------------- |
| head               | the version of Yo, a check sum, the size, what the code needs to run    |
| arguments          | types, shapes, and which ones the kernel stores into                    |
| limits             | positions that the launch has to compare with dynamic lengths           |
| lengths and ranges | with dynamic lengths, how to compute others and the size of each tensor |
| slots              | where each memory is: an argument, a place in the arena, or a constant  |
| commands           | the list above                                                          |
| constants          | the tables of `yo_data`                                                 |
| code               | the object files, or one linked file for a GPU                          |

## Dynamic lengths

A [dynamic length](../c/sizes.md) is an argument of the steps that need it.

- Blocks and vectors keep a fixed size, and the ends of the loops are computed apart.
- Where a decision needs a length, the compiler takes 1024.
- The image has formulas for what depends on the length: the number of units, the size of the arena,
  and lengths that follow from others, such as the number of pieces of a sum. A launch computes
  them, places the tensors in the arena, and keeps the results until the shapes change.
- On a processor, a launch joins small units until there are about as many as it would have with
  known lengths.

## Launches

A launch does this:

1. It compares the buffers with those of the last launch of this kernel. If they are the same, it
   goes on with number 5.
2. It checks the number, contexts, types and shapes of the buffers, finds dynamic lengths, and
   checks that no output overlaps with another argument.
3. With new dynamic lengths, it computes what depends on them.
4. It makes the arena larger if this is needed, and finds the address of each slot.
5. It goes through the commands. A processor finishes each step before the next one. For a GPU, a
   step goes into the queue of the context, which runs one after another.

If something was freed in the context since the last launch, the buffers are checked again, as a new
buffer can have the address of an old one.

## Caches

| What             | Where                                   | Key                                                    |
| ---------------- | --------------------------------------- | ------------------------------------------------------ |
| compiled kernels | the context, as long as a kernel has it | the content of the kernel                              |
| compiled kernels | `$HOME/.yo`, or the folder in `YO_HOME` | a hash of the kernel, the device and the version of Yo |

The _key_ has 128 bits. It is a hash of

- the text of the kernel after stage 1, without its name;
- the version of Yo, with a hash of all of its source files, and the version of LLVM;
- the name and all features of the processor, or the chip of the GPU;
- the width of vectors, the sizes of the caches, and the number of threads or compute units.

So a file never fits by accident after an update or on another computer. Another number of threads
makes another file.

On disk, a file is named `llvmcache-` and the key in 32 digits, and contains the image:

- Programs map the file, so all processes share its memory.
- A new file gets its name when it is complete. So processes can write at the same time, and nobody
  sees a half of one. Nobody changes a file later.
- The size and a check sum are tested before a file is used. A damaged one is removed, and the
  kernel is compiled again.
- The folder is kept below 512 MiB: the files that were not used for the longest time go first. Yo
  looks at most every 20 minutes, when it writes a file. The folder can be deleted at any time.
- It contains code that will run. So Yo creates it for its user alone, and does not use a folder
  that belongs to another user, or that others can write to.
- If the folder cannot be used, kernels are compiled in each process. This is not an error, and
  nothing is printed.

The check sum finds damage, and no attack: whoever can write to the folder can run code.

## Look inside

Environment variables show what happens to a kernel, and change it:

| Variable     | Values                                | Effect                                                                                                                     |
| ------------ | ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `YO_DUMP`    | names of stages in any form, or `all` | prints each kernel after these stages to stderr                                                                            |
| `YO_LOG`     | anything but `0` and nothing          | prints whether each kernel was found on disk, to stderr                                                                    |
| `YO_TIME`    | anything but `0` and nothing          | runs each step alone, and prints how long it takes, to stderr                                                              |
| `YO_VERIFY`  | anything but `0` and nothing          | checks the kernel after each pass of MLIR, which takes longer                                                              |
| `YO_CACHE`   | exactly `0`                           | does not use the disk; other values have no effect                                                                         |
| `YO_HOME`    | a folder                              | the folder of the cache; its parent has to exist                                                                           |
| `YO_THREADS` | a number from 1 to 256                | the number of threads on a processor, instead of one for each physical core; others are ignored, and more than 256 are 256 |
| `ROCM_PATH`  | a folder                              | where to look for the libraries of ROCm first, in its `lib`; then come `/opt/rocm/lib` and the folders of the system       |

Set `YO_THREADS`, `YO_TIME` and `ROCM_PATH` before the program opens its first device. The others
are read for each kernel. An empty `YO_HOME` counts as if it was not set.

The stages of `YO_DUMP` are:

| Stage    | What it prints                                     |
| -------- | -------------------------------------------------- |
| `yo`     | the values, as the program built them              |
| `linalg` | the loops without an order, after they were joined |
| `step`   | the steps, with their loops cut for the device     |
| `loop`   | the loops on memory, with vectors                  |
| `llvm`   | the dialect `llvm` of MLIR                         |
| `ir`     | the code of LLVM after its optimizer               |
| `asm`    | the machine code as text                           |

A kernel from the disk is not compiled, so turn the cache off too:

```sh
YO_CACHE=0 YO_DUMP=step,asm ./program
```

`YO_LOG=1` prints one line for each kernel that is looked up on disk, with its key. The first run
and the second one:

```text
yo: missed 3aff0e37c8f6c9d184390b9ab9b8be1a
yo: found 3aff0e37c8f6c9d184390b9ab9b8be1a
```

It prints nothing if the context already has the kernel, if the cache is off, or if its folder
cannot be used.

## Source

The interface is `include/yo.h`, and the rest is in `src/yo`:

| Files                      | What they do                                                         |
| -------------------------- | -------------------------------------------------------------------- |
| `core.c`, `buf.c`, `run.c` | errors, types and memory; contexts and buffers; kernels and launches |
| `pool.c`, `disk.c`         | the threads; the cache on disk                                       |
| `cpu.c`                    | the processor                                                        |
| `gpu.c`                    | GPUs, with the functions of a driver                                 |
| `rocm.c`, `cuda.c`         | the drivers of AMD and NVIDIA                                        |
| `kern.cc`                  | builds kernels and functions                                         |
| `comp.cc`                  | runs the stages in their order                                       |
| `jit.cc`                   | loads code for the processor                                         |
| `ir/`                      | the dialect `yo`                                                     |
| `pass/`                    | the stages on MLIR, one file for each; `pass.h` lists them           |
| `emit/`                    | from the steps to LLVM and object files                              |

The files in C know nothing about the compiler, and those in C++ are the only ones that use MLIR and
LLVM.
