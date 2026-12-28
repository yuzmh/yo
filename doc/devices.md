# Devices and memory

This page is about everything around a kernel: which device runs it, what is known about the device,
where the data is, and what stays for the next process. The [guide](guide.md) explains kernels.

## Choose a device

| Name       | Device                                                      |
| ---------- | ----------------------------------------------------------- |
| `"cpu"`    | the processor                                               |
| `"rocm"`   | the first GPU of AMD                                        |
| `"rocm:N"` | GPU number `N` of AMD, counted from 0                       |

`YoGetNumDevices("rocm")` is the number of GPUs, which is 0 if ROCm or its driver is missing. This
program takes a GPU if there is one:

```c
#include "yo-c/Core.h"
#include <stdio.h>

int main(void) {
  YoContextRef C = NULL;
  if (YoGetNumDevices("rocm") > 0)
    C = YoContextCreate("rocm");
  if (!C)
    C = YoContextCreate("cpu");
  if (!C) {
    printf("no device: %s\n", YoGetLastError());
    return 1;
  }

  YoDeviceInfo Info;
  YoContextGetDevice(C, &Info);
  printf("%s (%s), %u cores, vectors of %u bits, %zu MiB of memory\n",
         Info.Name, Info.Chip, Info.NumCores, Info.VectorBits,
         Info.MemoryBytes >> 20);

  YoContextDispose(C);
  return 0;
}
```

The same kernels run on all devices, with the same results apart from the rounding of floats. Only
the types differ.

## What is known about a device

`YoContextGetDevice` fills a `YoDeviceInfo`. A number that is not known is 0.

| Field         | Processor                                     | GPU                                      |
| ------------- | --------------------------------------------- | ---------------------------------------- |
| `Name`        | the name that compilers use, as `znver3`      | the product, as `AMD Radeon RX 6600`     |
| `Chip`        | the same                                      | the name that compilers use, as `gfx1032` |
| `IsGPU`       | 0                                             | 1                                        |
| `NumCores`    | the threads that run a kernel                 | the compute units                        |
| `VectorBits`  | the bits of a vector                          | 32 bits for each work item of a wave     |
| `L1Bytes`     | the first cache of data of a core             | 0                                        |
| `L2Bytes`     | the second cache                              | the second cache                         |
| `L3Bytes`     | the last cache                                | 0                                        |
| `MemoryBytes` | the memory of the computer                    | the memory of the GPU                    |

## Supported types

All devices store, load and choose elements of all types. They compute only with those that they
have instructions for. `YoContextSupportsType` tells which:

| Type                                    | Processor                | GPU of AMD                                  |
| --------------------------------------- | ------------------------ | ------------------------------------------- |
| integers of 1 to 128 bits               | yes                      | yes                                         |
| `F16`, `BF16`, `F32`                    | yes                      | yes                                         |
| `F64`                                   | yes                      | yes, but not functions like `exp` and `sin` |
| `F80`                                   | x86, but not on Windows  | no                                          |
| `F128`                                  | few, such as IBM Z       | no                                          |
| `F8E5M2`, `F8E4M3FN`                    | no                       | casts, on `gfx95` chips                     |
| `F8E5M2FNUZ`, `F8E4M3FNUZ`              | no                       | casts, on `gfx94` chips                     |
| the other small floats                  | no                       | no                                          |

The functions that a GPU does not have for `F64` are `Exp`, `Exp2`, `Expm1`, `Log`, `Log2`, `Log10`,
`Log1p`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`, `Cosh`, `Tanh`, `Asinh`, `Acosh`,
`Atanh`, `Erf`, `Erfc`, `Cbrt`, `Pow` and `Atan2`.

A kernel that computes with another type is an error of `YoCompileKernel`. To use a small float on a
device that cannot convert it, `YoBuildBitCast` gives its bits as an integer.

```c
YoType Ty = YoContextSupportsType(C, YoF80Type()) ? YoF80Type() : YoF64Type();
```

## Settings and threads

`YoContextCreateWithOptions` takes a `YoContextOptions`. Set what is not needed to 0, as an
initializer does:

```c
YoContextOptions Options = {.NumThreads = 2, .NoDiskCache = 1};
YoContextRef Small = YoContextCreateWithOptions("cpu", &Options);
```

`NumThreads` is the number of threads that run kernels on a processor, with the thread that launches
as one of them. For 0, there is one on each physical core, and no context gets more than that. The
environment variable `YO_THREADS` replaces the number of cores for the whole process. Set it before
the program starts.

`NoDiskCache` turns the [cache on disk](#compiled-kernels) off for one context.

## Copies to and from a device

| Function                               | Copies                                                         |
| -------------------------------------- | -------------------------------------------------------------- |
| `YoWriteBuffer`, `YoReadBuffer`        | all bytes, from and to memory of the program                   |
| `YoWriteBufferPart`, `YoReadBufferPart` | some bytes, given by an offset and a size                     |
| `YoCopyBuffer`                         | from one buffer of the context to another, or within one       |
| `YoFillBuffer`                         | one byte to all places, usually 0                              |

All of them take effect in the order of the calls, together with the launches. Offsets and sizes are
in bytes. The memory that was given to a write can be used again as soon as the function returns.

```c
enum { Rows = 100, Columns = 16 };
YoBufferRef Table = YO_BUFFER(C, YoF32Type(), Rows, Columns);
YoBufferRef Backup = YO_BUFFER(C, YoF32Type(), Rows, Columns);
float Row[Columns] = {1, 2, 3};
size_t RowSize = sizeof(Row);

if (YoFillBuffer(Table, 0) ||
    /* Write row 7, copy it to row 8, and read that one. */
    YoWriteBufferPart(Table, Row, 7 * RowSize, RowSize) ||
    YoCopyBuffer(Table, 8 * RowSize, Table, 7 * RowSize, RowSize) ||
    YoReadBufferPart(Table, Row, 8 * RowSize, RowSize) ||
    /* Copy all of it. */
    YoCopyBuffer(Backup, 0, Table, 0, YoGetBufferSize(Table)))
  puts(YoGetLastError());
```

The two parts of a copy must not overlap. A part that reaches out of its buffer is an error, and
nothing is copied.

## Memory without copies

On a processor, a kernel works with the memory of the process, so no copy is needed.

**Read and write a buffer directly.** `YoGetBufferData` is the memory of a buffer:

```c
YoBufferRef B = YO_BUFFER(C, YoF32Type(), 1000);
float *Data = YoGetBufferData(B);
if (Data) {
  for (int I = 0; I < 1000; ++I)
    Data[I] = (float)I;
}
```

On a GPU, it is `NULL`, since the program cannot access that memory. Use `YoWriteBuffer` and
`YoReadBuffer` for programs that run on both.

**Use memory of the program as a buffer.** `YoWrapMemory` makes a buffer from memory that is already
there, such as an array of another library or a file in memory. It has to be aligned to 64 bytes,
and has to live longer than the buffer. Yo does not free it:

```c
/* aligned_alloc needs a size that is a multiple of the alignment. */
const int64_t Count = 1024;
float *Mine = aligned_alloc(64, (size_t)Count * sizeof(float));
YoBufferRef Wrapped = YoWrapMemory(C, YoF32Type(), &Count, 1, Mine);

/* ... launches that use the buffer ... */

YoDisposeBuffer(Wrapped);
free(Mine);
```

For a GPU, the address has to be one of the GPU, as `hipMalloc` returns it. Wait with
`YoContextWait` before you free such memory.

## Slices

`YoSliceBuffer(B, First, Count)` is a buffer for a part of another, without a copy. It has the
elements `First` to `First + Count - 1` of the first dimension. So a kernel for 32 rows can work on
any 32 rows of a large table:

```c
YoBufferRef All = YO_BUFFER(C, YoF32Type(), 320, 16);
YoFunctionRef K = YoCreateKernel(C);
YoTensorRef X = YO_ARGUMENT(K, YoF32Type(), 32, 16);
YoBuildStore(X, YoBuildAdd(X, YoConstInt(X, 1)));

int Failed = YoFillBuffer(All, 0);
for (int64_t First = 0; First < 320 && !Failed; First += 32) {
  YoBufferRef Part = YoSliceBuffer(All, First, 32);
  Failed = YO_LAUNCH(K, Part);
  YoDisposeBuffer(Part);
}
```

- The slice has to begin at a multiple of 64 bytes, as kernels rely on this alignment. In a table of
  `F32`, this is each row if the rows have a multiple of 16 elements. Otherwise only some rows can
  begin a slice.
- A slice has a type and a shape like any other buffer, and a slice of a slice works too.
- Dispose slices before the buffer, or do not use them after it. Disposing a slice does not free
  memory.
- Two slices without common elements can be arguments of one launch, also if the kernel stores into
  them.

## Order and waiting

Launches, copies and fills of a context take effect in the order of the calls. On a processor, all
is done when a function returns. On a GPU, launches, writes, copies and fills may still run, and:

- `YoReadBuffer` waits, as it needs the result,
- `YoContextWait` waits for all work so far, and fails if some of it failed,
- `YoContextIsIdle` tells at once whether all work is done, without waiting.

```c
/* Do something else while a GPU works. */
while (!YoContextIsIdle(C))
  doOtherWork();
if (YoContextWait(C))
  puts(YoGetLastError());
```

## Free memory

`YoDisposeBuffer` can be called at any time, as launches that use the buffer still finish. The
context does not give all freed memory back to the system, because new memory takes long to reserve:

- A processor keeps freed blocks from 1 MiB on, up to 512 MiB together.
- A GPU keeps all freed memory. It gives it back when there is not enough for something new.
- The temporary memory of kernels is shared by all kernels of the context, and stays for the next
  launch. `YoGetTempSize` tells how much a compiled kernel needs.

`YoContextTrim` gives all of this back. Call it before other parts of the program need much memory.
The next launches reserve what they need again.

## Compiled kernels

A kernel is compiled once, and then found again:

1. **In the context.** Equal kernels of one context share their code.
2. **On disk.** Compiled kernels stay in `$HOME/.yo` for later processes. A file is only used for
   the same kernel, device and version of Yo.
3. **As bytes.** `YoSaveKernel` returns a kernel to keep it in a file or program of your own.

The folder on disk is kept below 512 MiB, and can be deleted at any time. Problems with it are not
errors. `YO_HOME` names another folder, and `YO_CACHE=0` turns it off. The [compiler
page](compiler.md#the-cache) has more.

### Save a kernel

`YoLoadKernel` needs no compilation. The kernel is ready to run, and its arguments are those of the
kernel that was saved:

```c
#include "yo-c/Core.h"
#include <stdio.h>

int main(void) {
  YoContextRef C = YoContextCreate("cpu");
  if (!C)
    return puts(YoGetLastError()), 1;

  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, YoSignedType(32), 4);
  YoBuildStore(X, YoBuildMul(X, X));

  size_t Size;
  void *Bytes = YoSaveKernel(K, &Size);
  if (!Bytes)
    return puts(YoGetLastError()), 1;
  /* Write Size bytes to a file here, and read them in another process. */

  YoFunctionRef Loaded = YoLoadKernel(C, Bytes, Size);
  YoDisposeMemory(Bytes);

  int32_t Data[4] = {1, 2, 3, 4};
  YoBufferRef B = YO_BUFFER(C, YoSignedType(32), 4);
  if (!Loaded || YoWriteBuffer(B, Data) || YO_LAUNCH(Loaded, B) ||
      YoReadBuffer(B, Data))
    return puts(YoGetLastError()), 1;
  printf("%d %d %d %d\n", Data[0], Data[1], Data[2], Data[3]);

  YoContextDispose(C);
  return 0;
}
```

```text
1 4 9 16
```

Saved kernels are not a format to give to others. They only work with the same version of Yo and the
same kind of device: a processor with the same name and features, or a GPU with the same chip. All
else is an error of `YoLoadKernel`. So keep the code that builds the kernel, and use it when loading
fails.

!!! danger

    The bytes contain machine code, which runs with all rights of the program. Yo finds damaged
    bytes, but not those that somebody changed on purpose. Only load kernels from places that nobody
    else can write to.

## Together with other HIP code

Work of Yo and of other libraries can share the memory and the order of one GPU, without waiting in
between.

- `YoGetBufferDevicePointer` is the address of a buffer for the device. Other libraries can read and
  write there.
- `YoWrapMemory` makes a buffer from an address of the device that others have reserved.
- `YoContextGetNativeQueue` is the `hipStream_t` that all work of the context goes through. What is
  added to it runs after all launches so far, and before all later ones.

```c
#include "yo-c/Core.h"
#include <hip/hip_runtime.h>
#include <stdio.h>

int main(void) {
  YoContextRef C = YoContextCreate("rocm");
  if (!C)
    return puts(YoGetLastError()), 1;

  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, YoSignedType(32), 1000);
  YoBuildStore(X, YoBuildAdd(X, YoConstInt(X, 1)));

  /* Memory that HIP has reserved. */
  void *Memory;
  const int64_t Count = 1000;
  if (hipMalloc(&Memory, 4000) != hipSuccess)
    return puts("no memory"), 1;
  YoBufferRef B = YoWrapMemory(C, YoSignedType(32), &Count, 1, Memory);

  /* HIP writes, and Yo adds 1 after that. */
  hipStream_t Queue = YoContextGetNativeQueue(C);
  int32_t Data[1000];
  if (hipMemsetD32Async(Memory, 41, 1000, Queue) != hipSuccess ||
      YO_LAUNCH(K, B) || YoReadBuffer(B, Data))
    return puts("failed"), 1;
  printf("%d %d\n", Data[0], Data[999]);

  YoContextDispose(C);
  hipFree(Memory);
  return 0;
}
```

```text
42 42
```

Work in other streams does not know about the order of this one. Use the events of HIP, or
`YoContextWait`. If there are several GPUs, make the one of the context current with `hipSetDevice`
before you call HIP yourself. Yo leaves the current device of the thread as it was.

On a processor, the queue is `NULL`, and the address is that of `YoGetBufferData`.

## Several contexts and threads

Only one thread may use a context at a time. This includes its kernels, values and buffers. There
are two ways to use Yo from several threads:

- **One context for each thread.** They share nothing but the cache on disk, and need no locks.
- **One context with a lock** around everything that uses it.

```c
#include "yo-c/Core.h"
#include <pthread.h>
#include <stdio.h>

/* Fill 4 numbers with the one that Argument points to, times 10. */
static void *work(void *Argument) {
  int32_t Number = *(int *)Argument, Data[4] = {0};
  YoContextRef C = YoContextCreate("cpu");
  if (!C)
    return NULL;

  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef X = YO_ARGUMENT(K, YoSignedType(32), 4);
  YoBuildStore(X, YoConstInt(X, 10 * Number));

  YoBufferRef B = YO_BUFFER(C, YoSignedType(32), 4);
  if (YO_LAUNCH(K, B) || YoReadBuffer(B, Data))
    fprintf(stderr, "%s\n", YoGetLastError()); /* That of this thread. */
  *(int *)Argument = Data[3];

  YoContextDispose(C);
  return NULL;
}

int main(void) {
  pthread_t Threads[2];
  int Numbers[2] = {1, 2};
  for (int I = 0; I < 2; ++I)
    pthread_create(&Threads[I], NULL, work, &Numbers[I]);
  for (int I = 0; I < 2; ++I)
    pthread_join(Threads[I], NULL);
  printf("%d %d\n", Numbers[0], Numbers[1]);
  return 0;
}
```

```text
10 20
```

A process has one group of threads for kernels on the processor, which all contexts share. While one
launch uses the group, others run on their calling threads alone.

To use a processor and a GPU together, or several GPUs, open one context for each. Objects of one
context cannot be used in another: build the kernel in each context, and copy the data through
memory of the program with `YoReadBuffer` and `YoWriteBuffer`.

Keep the number of *processes* that use one GPU small. With eight at once, we saw copies that never
arrived, also in a program that only used HIP and not Yo. Tests of Yo on a GPU therefore run one
after another.
