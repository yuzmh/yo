# Performance

Yo decides about loops, threads, vectors and memory. What is left for a program is to describe the
work so that there is something to decide, and to keep what is expensive to make. This page has the
advice that matters, with the reasons. [The compiler](compiler.md) tells more about what happens to
a kernel.

## Build once, launch often

- **The first launch compiles**, which takes much longer than a launch. Call `YoCompileKernel` when
  the program starts, if the first launch has to be fast.
- **Keep the kernel.** Building the same kernel again is found in the context by its content, but
  the program still has to build and compare it.
- **Keep the context.** Compiled kernels, threads and temporary memory belong to it or are found
  through it.
- **Later processes find kernels on disk**, in `$HOME/.yo`. If this folder cannot be used, each
  process compiles again. `YO_LOG=1` prints whether a kernel was found. `YoSaveKernel` keeps kernels
  in a place of your own, see [Devices and memory](devices.md#save-a-kernel).
- **Each known size is another kernel.** If a size changes often, make it
  [dynamic](guide.md#dynamic-sizes).

## Known and dynamic sizes

Known lengths are the default, and the fastest: the compiler chooses blocks and threads for exactly
this kernel. With a dynamic length, it makes code that is good for long ones, and the launch computes
how much each thread gets. These are times on a Ryzen 5 5500 and a Radeon RX 6600, in
microseconds:

| Kernel                               | Processor, known | Processor, dynamic | GPU, known | GPU, dynamic |
| ------------------------------------ | ---------------- | ------------------ | ---------- | ------------ |
| product of 64 x 64, `F32`            | 1.3              | 1.4                | 17         | 24           |
| product of 256 x 256                 | 64               | 67                 | 29         | 45           |
| product of 1024 x 1024               | 3400             | 4100               | 367        | 480          |
| matrix of 1024 x 1024 times vector   | 9.0              | 9.4                | 24         | 28           |
| sum of products of 4 million         | 653              | 630                | 68         | 78           |
| transposition of 2048 x 2048         | 676              | 753                | 65         | 71           |
| `tanh` of 1024 x 1024                | 202              | 186                | 31         | 42           |

- Most kernels take about the same time. Large products take longer, and all products on a GPU.
- Products with few rows, like 8 x 1024 x 1024, stay on few threads if the rows are dynamic: threads
  share the rows then.
- Dynamic products and transpositions take about 120 to 160 ms to compile, and known ones 15 to 40.
- Only leave those lengths open that change. `N` rows of 64 known columns are better than `N` rows of
  `M` columns.
- Elements of less than a byte run on one thread if their length is dynamic.
- On a processor, products of bits have special code for known lengths only.

## Put more into one kernel

This is the most important rule. Inside of one kernel, the compiler can join operations: the
elements stay in registers or in the first cache from one operation to the next, and the threads
start only once. Between two kernels, all intermediate results have to go through buffers.

```c
/* Three operations, and one pass over the memory. */
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, YoF32Type(), 1000000);
YoTensorRef Y = YO_ARGUMENT(K, YoF32Type(), 1000000);
YoTensorRef V = YoBuildMul(X, YoConstReal(X, 0.5));
V = YoBuildAdd(V, YoConstReal(V, 1));
YoBuildStore(Y, YoBuildMax(V, YoConstReal(V, 0)));

if (!YoCompileKernel(K))
  printf("%u step, %zu bytes\n", YoGetNumSteps(K), YoGetTempSize(K));
```

```text
1 step, 0 bytes
```

`YoGetNumSteps` tells how many *steps* a kernel has, which run one after another, and
`YoGetTempSize` how much memory it needs for results in between. Fewer steps are often better, but
not always: the compiler keeps an expensive result in memory if it would be computed again and again
otherwise.

- Use a `YoTensorRef` as often as you need its value. There is no need to store it first.
- Do not store intermediate results in arguments or variables without a reason. The compiler can
  remove a variable, but what is stored into an argument has to be written.
- Do not split a kernel by hand to help the compiler.

## Use axes for elements, and loops for passes

Each iteration of `YoBeginLoop` launches its steps again, one after another. That is right for the
steps of a simulation, where each iteration goes over a whole grid. For single elements, each of
them would cost a launch. Use an axis there, and a reduction or an update instead of a sum that a
loop carries along.

A loop in a kernel is better than a loop around `YoLaunchKernel` that does the same. The kernel is
checked and launched once, and temporary memory changes places without copies.

## Small kernels

A launch has a fixed price. On a processor, waking threads takes several microseconds, so steps that
are shorter than this run on the calling thread alone. On a GPU, each step goes through the driver.
So:

- Do many small things in one launch: add one more axis for them, as for [products of small
  matrices](cookbook.md#matrix-product).
- Launch with the same buffers as the last time, if possible. Yo then skips the checks of the
  arguments. Any buffer that is disposed in between, and `YoContextTrim`, makes the next launch
  check again.
- Compute tiny things in the program itself.

## Buffers

- **Use buffers again.** New memory has to come from the system, and large blocks are only cheap
  when the context still has one from before. A program that launches in a loop should create its
  buffers before the loop.
- **Do not copy on a processor.** `YoGetBufferData` and `YoWrapMemory` give direct access, see
  [Devices and memory](devices.md#memory-without-copies).
- **Do not read results of a GPU too early.** `YoReadBuffer` waits for the GPU. Launch all that can
  be launched first, and keep the data on the GPU between kernels.
- **Use slices instead of copies** to work on parts of a large buffer. They have to begin at
  multiples of 64 bytes. Rows whose size is a multiple of 64 bytes can all begin a slice.

## Layout of data

The last dimension of a shape is contiguous in memory. Caches and vectors work best along it.

- Put what is read or written together next to each other. For a sum over the last dimension,
  neighbors are read as vectors.
- The order in which axes are created or named does not have to be the best order of loops. The
  compiler exchanges loops for products and transpositions.
- Do not transpose a matrix before a product. Describe the product with the matrix as it is, and the
  compiler copies parts if this pays.

## Types

- **Take the smallest type that is exact enough.** More elements fit into a vector and a cache, and
  fewer bytes come from memory.
- **Sums need a wider type.** `YoBuildCast` before a product of small integers, as from 8 to 32
  bits, is what the compiler expects. On processors of the x86 family, it uses an instruction that
  takes two products of integers with at most 16 bits at once.
- **Bits.** Elements of `YoBoolType()` take one bit in memory. Sums of logic on bits, such as the
  [products of bits](cookbook.md#products-of-bits), count 64 of them at once. Data that is already in words
  works with `YoBuildPopCount`.
- **Numbers that are known** should be `YoConstReal`, `YoConstInt` or `YoCreateConstant`, and not
  arguments. The compiler can use their values.
- A plain product and sum may be joined to one operation where the device has it. So `YoBuildFMA` is
  only needed if the result has to be rounded once.

## Threads

- There is one thread for each physical core. `YO_THREADS` changes this for the process, and
  `NumThreads` in `YoContextOptions` for one context.
- All contexts share the threads. While one launch uses them, others run on their calling threads
  alone.

## Measure

- Launch once before you measure, or compile first. Otherwise you measure the compiler.
- On a GPU, call `YoContextWait` before you look at the clock, as a launch may return earlier.
- Write real data to all buffers first. The system often reserves memory only when it is written.
- `YO_DUMP=step` prints the steps of each kernel that is compiled, and `YO_DUMP=asm` the machine
  code. Set `YO_CACHE=0` with it, as a kernel from the disk is not compiled. The [compiler
  page](compiler.md#environment-variables) has all variables.
- `cmake --build build -t bench` runs the measurements of Yo itself.
