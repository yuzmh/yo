<div align="center">

<img src="doc/assets/logo.svg" alt="The logo of Yo, the letter Y" width="112">

# Yo

[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![C17](https://img.shields.io/badge/C-17-blue)](doc/reference.md)
[![LLVM 23](https://img.shields.io/badge/LLVM-23-blue)](doc/install.md)

</div>

Yo is a small library to build, compile and run compute kernels. A program describes a kernel, and
Yo compiles it while the program runs, for the processor or for a GPU of AMD. MLIR and LLVM do the
hard part. The interface is one header for C and C++, `yo.h`.

```c
#include <stdio.h>
#include <yo.h>

int
main (void)
{
    float x[4] = { 1, 2, 3, 4 }, y[4] = { 10, 20, 30, 40 };
    yo_ctx_t *c = yo_open ("cpu");

    if (!c)
        return puts (yo_error ()), 1;

    /* b[i] = 2 * a[i] + b[i] for all i from 0 to 3.  */
    yo_fn_t *f = yo_kernel (c, "axpy");
    yo_val_t a = yo_arg (f, yo_f32, 4), b = yo_arg (f, yo_f32, 4);
    yo_val_t i = yo_axis (f, 4);
    yo_val_t twice = yo_mul (f, yo_load (f, a, i), yo_num (f, a, 2));

    yo_store (f, b, yo_add (f, twice, yo_load (f, b, i)), i);

    yo_buf_t *in = yo_bufnew (c, yo_f32, 4), *out = yo_bufnew (c, yo_f32, 4);

    if (yo_bufwrite (in, 0, x, sizeof x) || yo_bufwrite (out, 0, y, sizeof y)
        || yo_launch (f, in, out) || yo_bufread (out, 0, y, sizeof y))
        return puts (yo_error ()), 1;

    printf ("%g %g %g %g\n", y[0], y[1], y[2], y[3]); /* 12 24 36 48 */
    yo_close (c);

    return 0;
}
```

A kernel is made of *axes*, which stand for all their indices at once, and of operations on single
elements. The compiler decides about the order, threads, vectors and memory. This is a matrix
product:

```c
yo_val_t ab = yo_mul (f, yo_load (f, a, i, k), yo_load (f, b, k, j));
yo_store (f, y, yo_sum (f, ab, k), i, j);
```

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
| Floats     | `f16`, `bf16`, `f32`, `f64`, `f80`, `f128`, and eleven formats of 4, 6 and 8 bits            |
| Operations | arithmetic, bits, comparisons, functions like `exp` and `erf`, reductions, gather and scatter |
| Structure  | loops, `while`, `if`, variables, constants, and functions that kernels call                  |
| Sizes      | known for the fastest code, or dynamic for one kernel that takes any size                    |
| Memory     | buffers, memory of the program without a copy, slices, partial copies                        |
| Kernels    | kept on disk in `$HOME/.yo` for the next process, or saved as bytes                          |
| Together   | the queue and the addresses of a GPU, for other libraries that use HIP                       |

What a device does not support is an error. The one exception is `bf16`: a processor without
instructions for it computes with `f32` and rounds.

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
- [Reference](doc/reference.md): every type, function and macro.
- [Python](doc/python.md): kernels, functions and arrays of the module `yothon`.
- [The compiler](doc/compiler.md): what happens to a kernel, the cache, and how to look inside.

Yo is young, and its interface still changes.

## License

[MIT](LICENSE)
