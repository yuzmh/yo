<div align="center">

<img src="doc/assets/logo.svg" alt="The logo of Yo, the letter Y" width="112">

# Yo

[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![C99](https://img.shields.io/badge/C-99-blue)](doc/reference.md)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)](doc/cpp.md)
[![LLVM 23](https://img.shields.io/badge/LLVM-23-blue)](doc/install.md)

</div>

Yo is a small library to build, compile and run compute kernels. A program describes a kernel, and
Yo compiles it while the program runs, for the processor or for a GPU of AMD. MLIR and LLVM do the
hard part. The interface is one header of C. There is also one for C++, with the same features.

```c
#include "yo-c/Core.h"
#include <stdio.h>

int main(void) {
  float X[4] = {1, 2, 3, 4}, Y[4] = {10, 20, 30, 40};

  YoContextRef C = YoContextCreate("cpu");
  if (!C)
    return puts(YoGetLastError()), 1;

  /* Y[I] = 2 * X[I] + Y[I] for all I from 0 to 3. */
  YoFunctionRef K = YoCreateKernel(C);
  YoTensorRef A = YO_ARGUMENT(K, YoF32Type(), 4);
  YoTensorRef B = YO_ARGUMENT(K, YoF32Type(), 4);
  YoTensorRef I = YoCreateAxis(K, 4);
  YoTensorRef Twice = YoBuildMul(YO_AT(A, I), YoConstInt(A, 2));
  YoBuildStore(YO_AT(B, I), YoBuildAdd(Twice, YO_AT(B, I)));

  YoBufferRef In = YO_BUFFER(C, YoF32Type(), 4);
  YoBufferRef Out = YO_BUFFER(C, YoF32Type(), 4);
  if (YoWriteBuffer(In, X) || YoWriteBuffer(Out, Y) || YO_LAUNCH(K, In, Out) ||
      YoReadBuffer(Out, Y))
    return puts(YoGetLastError()), 1;

  printf("%g %g %g %g\n", Y[0], Y[1], Y[2], Y[3]); /* 12 24 36 48 */
  YoContextDispose(C);
  return 0;
}
```

A kernel is made of *axes*, which stand for all their indices at once, and of operations on single
elements. The compiler decides about the order, threads, vectors and memory. This is a matrix
product:

```c
YoTensorRef Product = YoBuildMul(YO_AT(A, I, L), YO_AT(B, L, J));
YoBuildStore(YO_AT(R, I, J), YO_SUM(Product, L));
```

## The same in C++

`#include "yo/Yo.h"` has operators and shorter names:

```cpp
yo::Kernel K = Ctx->createKernel();
yo::Tensor A = K.addArgument(yo::F32, {4});
yo::Tensor B = K.addArgument(yo::F32, {4});
yo::Tensor I = K.createAxis(4);
store(B(I), 2 * A(I) + B(I));
```

[C++](doc/cpp.md) has the whole program.

## The same in Python

The module `yothon` has kernels that look like formulas, and arrays like those of NumPy:

```python
import yothon as yo

@yo.kernel
def axpy(a, b):
    i = yo.axis(a.shape[0])
    b[i] = 2 * a[i] + b[i]

dev = yo.device("cpu")
x, y = dev.array([1.0, 2, 3, 4]), dev.array([10.0, 20, 30, 40])
axpy(x, y)
print(y.tolist(), (x * y).sum().item())  # [12.0, 24.0, 36.0, 48.0] 360.0
```

[Python](doc/python.md) has more.

## Features

|            |                                                                                              |
| ---------- | -------------------------------------------------------------------------------------------- |
| Devices    | `cpu`, and `rocm` or `rocm:N` for GPUs of AMD                                                |
| Integers   | 1 to 128 bits, with and without a sign; those of 1, 2 or 4 bits are packed in memory         |
| Floats     | `F16`, `BF16`, `F32`, `F64`, `F80`, `F128`, and eleven formats of 4, 6 and 8 bits            |
| Operations | arithmetic, bits, comparisons, functions like `exp` and `erf`, reductions, gather and scatter |
| Structure  | loops, `while`, `if`, variables, constants, and functions that kernels call                  |
| Sizes      | known for the fastest code, or dynamic for one kernel that takes any size                    |
| Memory     | buffers, memory of the program without a copy, slices, partial copies                        |
| Kernels    | kept on disk in `$HOME/.yo` for the next process, or saved as bytes                          |
| Together   | the queue and the addresses of a GPU, for other libraries that use HIP                       |

What a device does not support is an error. The one exception is `BF16`: a processor without
instructions for it computes with `F32` and rounds.

## Build

This takes CMake 3.25, LLVM 23 with MLIR, and the compiler that built them, GCC or Clang:

```sh
cmake --preset release
cmake --build build
ctest --test-dir build -j4
sudo cmake --install build
```

[Install](doc/install.md) has the details, also for macOS and the BSD family.

## Compile a program

With pkg-config:

```sh
cc program.c $(pkg-config --cflags --libs yo) -o program
```

With CMake:

```cmake
find_package(Yo REQUIRED)
target_link_libraries(program PRIVATE Yo::Yo)
```

## Documentation

- [Guide](doc/guide.md): how to write kernels, from the start.
- [Cookbook](doc/cookbook.md): complete kernels to copy, from `axpy` to attention.
- [Devices and memory](doc/devices.md): choice of devices, threads, copies, slices and saved
  kernels.
- [Performance](doc/performance.md): what makes kernels fast.
- [C reference](doc/reference.md): every type, function and macro.
- [C++](doc/cpp.md): the other interface, and how the names of both go together.
- [Python](doc/python.md): kernels, functions and arrays of the module `yothon`.
- [The compiler](doc/compiler.md): what happens to a kernel, the cache, and how to look inside.

Yo is young, and its interface still changes.

## License

[MIT](LICENSE)
