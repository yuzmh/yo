<div align="center">

<img src="doc/assets/logo.svg" alt="The logo of Yo, the letter Y" width="112">

# Yo

[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)](doc/reference.md)
[![LLVM 23](https://img.shields.io/badge/LLVM-23-blue)](doc/install.md)

</div>

Yo is a small library to build, compile and run compute kernels, with an interface for C++ and one
for C. A program describes a kernel, and Yo compiles it while the program runs, for the processor
or for a GPU of AMD. MLIR and LLVM do the hard part.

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
  if (!In || !Out || !In.write(X) || !Out.write(Y) || !K(In, Out) ||
      !Out.read(Y))
    return puts(yo::getLastError()), 1;

  printf("%g %g %g %g\n", Y[0], Y[1], Y[2], Y[3]); // 12 24 36 48
}
```

A kernel is made of *axes*, which stand for all their indices at once, and of operations on single
elements. The compiler decides about the order, threads, vectors and memory. This is a matrix
product:

```cpp
store(C(I, J), sum(A(I, L) * B(L, J), {L}));
```

|          |                                                                                                |
| -------- | ---------------------------------------------------------------------------------------------- |
| Devices  | `cpu`, and `rocm` or `rocm:N` for GPUs of AMD                                                  |
| Integers | 1 to 128 bits, with and without a sign; those of 1, 2 or 4 bits are packed in memory           |
| Floats   | `F16`, `BF16`, `F32`, `F64`, `F80`, `F128`, and eleven formats of 4, 6 and 8 bits              |
| Cache    | compiled kernels stay in `$HOME/.yo`, so that the next process does not compile them           |

What a device does not support is an error. Yo does not imitate it.

## Build

This takes CMake 3.25, LLVM 23 with MLIR, and the compiler that built them, GCC or Clang:

```sh
cmake --preset release
cmake --build build
ctest --test-dir build -j4
sudo cmake --install build
```

[Install](doc/install.md) has the details, also for macOS, Windows and the BSD family.

## Documentation

- [Guide](doc/guide.md): all parts of the interface, with examples.
- [Reference](doc/reference.md): types and operations, and the names in C.
- [The compiler](doc/compiler.md): what happens to a kernel, the cache, and how to look inside.

Yo is young, and its interface still changes.

## License

[MIT](LICENSE)
