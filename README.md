<div align="center">

<img src="doc/assets/logo.svg" alt="The logo of Yo, a hummingbird" width="144">

# Yo

[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Version 0.4](https://img.shields.io/badge/version-0.4-blue)](CHANGELOG.md)
[![Python 3.13](https://img.shields.io/badge/Python-3.13%20%7C%203.14-blue)](doc/python/index.md)
[![C17](https://img.shields.io/badge/C-17-blue)](doc/c/index.md)
[![LLVM 23](https://img.shields.io/badge/LLVM-23-blue)](doc/install.md)

</div>

Yo compiles kernels written in Python to vectorized, multithreaded machine code for CPUs, and to
code for GPUs of AMD. It also has arrays with the operators of NumPy, whose expressions become
kernels. The library is small, has an interface in C, and uses MLIR and LLVM.

```python
import yothon as yo


@yo.kernel
def matmul(a, b, y):
    i, j, k = yo.axes(y, b.shape[0])
    y[i, j] = yo.sum(a[i, k] * b[k, j], k)


dev = yo.device("cpu")
a = dev.ones((256, 512))
b = dev.full((512, 128), 2.0)
y = dev.empty((256, 128))

matmul(a, b, y)
assert y[0, 0].item() == 1024.0
```

An _axis_ stands for all positions below a length. The kernel only says what each element of `y` is.
Yo decides about the order, threads, vectors, tiles and the memory between. It compiles the kernel
at the first call, and later calls with the same types and shapes start the compiled code.

This is version 0.4. The interface is not stable yet and may still change, but large changes before
the stable version are not expected. The [changes](CHANGELOG.md) of each version are listed.

[Installation](#installation) | [Quick start](doc/start.md) | [Python](doc/python/index.md) |
[C](doc/c/index.md)

## Kernels

An element can be updated from many positions at once. Nothing gets lost between threads:

```python
@yo.kernel
def histogram(x, counts):
    i = yo.axis(x)
    counts[x[i]] += 1


counts = dev.zeros(4, "i32")
histogram(dev.array([0, 1, 1, 3, 1, 0]), counts)
assert counts.tolist() == [2, 3, 0, 1]
```

Elements next to an array have a value too, and a loop can end when the result is good enough:

```python
@yo.kernel
def relax(x, most):
    old = yo.var(x)
    i = yo.axis(x)
    for _ in yo.loop(most):
        x[i] = (old.at(i - 1, edge=0) + old.at(i + 1, edge=1)) / 2
        yo.until(yo.max(x - old, old - x).max() < 1e-6)
        old[...] = x


x = dev.zeros(3)
relax(x, 1000)
assert abs(x[1].item() - 0.5) < 1e-3
```

There are also conditions, scans, sorting, and functions for math and bits.

## Kernels that return

A kernel can also return new arrays. Such a call waits until its result is needed, and joins what
needs it. So small kernels cost no more than one large one:

```python
@yo.kernel
def softmax(x):
    e = yo.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@yo.kernel
def attention(q, k, v):
    return softmax(q @ k.T / q.shape[-1] ** 0.5) @ v


q = dev.ones((16, 32))
assert attention(q * 2, q, q).shape == (16, 32)
```

## Any type, any length

Type parameters leave a type or a length open. A name in quotes is a _dynamic_ length: one compiled
kernel serves all of them.

```python
@yo.kernel
def polynomial[T: yo.Float, N](x: yo.Array[T, "n"], c: yo.Array[T, N]):
    out = T(0)
    for i in range(N):
        out = out * x + c[i]
    return out


for n in (2, 3, 4):
    y = polynomial(dev.arange(n, dtype="f32"), dev.array([1.0, 2.0, 3.0]))
    assert y.tolist() == [k * k + 2 * k + 3 for k in range(n)]
```

## Arrays

Arrays compute without a kernel too. An expression runs when its result is needed, and Yo fuses its
operations:

```python
x = dev.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
centered = x - x.mean(1, keepdims=True)
assert centered.tolist() == [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]
```

`dev.array` takes NumPy arrays, and `x.numpy()` returns one.

## In C

Python uses the same library that programs in C do. This is a complete one:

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
    yo_kern_t *f = yo_kernel (c, "axpy");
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

## Platforms and types

|          |                                                                                      |
| -------- | ------------------------------------------------------------------------------------ |
| Devices  | `cpu`, and `rocm` for GPUs of AMD on Linux                                           |
| Systems  | Linux                                                                                |
| Python   | 3.13 or newer                                                                        |
| Integers | 1 to 128 bits, with and without a sign; those of 1, 2 or 4 bits are packed in memory |
| Floats   | `f16`, `bf16`, `f32`, `f64`, `f80`, `f128`, and eleven formats of 4, 6 and 8 bits    |

What a device cannot compute with is an error. The one exception is `bf16`: a processor without
instructions for it computes with `f32` and rounds.

## Installation

A release has wheels for Linux with glibc 2.39 or newer. They contain what Yo uses of LLVM and MLIR,
so nothing else is needed:

```sh
pip install yothon-0.4.1-*.whl
```

To build Yo from its source takes CMake 3.25, Ninja, LLVM 23 with MLIR, and the compiler that built
them:

```sh
cmake --preset release
cmake --build build
export PYTHONPATH=$PWD/build/python
```

See [Install](doc/install.md) for the packages, and for programs in C.

## Contributing

See [Contributing](CONTRIBUTING.md) for the tests and the rules.

## License

[MIT](LICENSE)
