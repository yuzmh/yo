<div align="center">

<img src="https://raw.githubusercontent.com/yuzmh/yopi/main/doc/assets/logo.svg" alt="The logo of YoPi" width="112">

# YoPi

[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![C17](https://img.shields.io/badge/C-17-blue)](https://yuzmh.github.io/yopi/reference/)
[![LLVM 23](https://img.shields.io/badge/LLVM-23-blue)](https://yuzmh.github.io/yopi/install/)

</div>

YoPi is a small C interface to build, compile and run compute kernels. A program describes a
kernel with calls of C functions. YoPi compiles it while the program runs, for the processor or
for a GPU of AMD. MLIR and LLVM do the hard part.

```c
#include <stdio.h>
#include <yopi.h>

int main(void)
{
    float x[4] = {1, 2, 3, 4}, y[4] = {10, 20, 30, 40};

    yo_ctx *c = yo_open("cpu");
    if (!c)
        return fprintf(stderr, "%s\n", yo_error()), 1;

    /* y[i] = 2 * x[i] + y[i] for all i from 0 to 3.  */
    yo_kern *k = yo_newkern(c);
    yo_ten *a = yo_arg(k, YO_F32, YO_SHAPE(4));
    yo_ten *b = yo_arg(k, YO_F32, YO_SHAPE(4));
    yo_ten *i = yo_axis(k, 4);
    yo_ten *ai = yo_at(a, i), *bi = yo_at(b, i);
    yo_store(bi, yo_add(yo_mul(yo_float(ai, 2), ai), bi));

    yo_buf *in = yo_newbuf(c, YO_F32, YO_SHAPE(4));
    yo_buf *out = yo_newbuf(c, YO_F32, YO_SHAPE(4));

    if (!in || !out || yo_write(in, x) || yo_write(out, y) ||
        yo_launch(k, in, out) || yo_read(out, y))
        return fprintf(stderr, "%s\n", yo_error()), 1;

    printf("%g %g %g %g\n", y[0], y[1], y[2], y[3]); /* 12 24 36 48 */
    yo_close(c);
}
```

A kernel is made of *axes*, which stand for all their indices at once, and of operations on
single elements. The compiler decides about the order, threads, vectors and memory.

YoPi is young, and its interface still changes.

[Installation](#installation) | [Quick start](https://yuzmh.github.io/yopi/start/) | [Documentation](https://yuzmh.github.io/yopi/)

## Reductions

`yo_reduce` combines a value over axes. This is a matrix product:

```c
yo_ten *i = yo_axis(k, 64), *j = yo_axis(k, 64), *p = yo_axis(k, 64);
yo_ten *product = yo_mul(yo_at(a, i, p), yo_at(b, p, j));

yo_store(yo_at(out, i, j), yo_reduce(YO_ADD, product, p));
```

## Definitions

A definition computes a value and has no effects. Kernels and other definitions call it, and the
compiler optimizes both together:

```c
yo_def *square = yo_newdef(c);
yo_ten *v = yo_arg(square, YO_F32, YO_SCALAR);
yo_ret(square, yo_mul(v, v));

yo_store(yo_at(out, i), yo_call(square, yo_at(x, i)));
```

## Types and devices

|               |                                                                                       |
| ------------- | ------------------------------------------------------------------------------------- |
| Devices       | `cpu`, and `rocm` or `rocm:N` for GPUs of AMD                                         |
| Integers      | 1 to 128 bits, with and without a sign                                                |
| Floats        | `YO_F16`, `YO_BF16`, `YO_F32`, `YO_F64`                                               |
| Small numbers | integers of 1, 2 or 4 bits are packed in memory, and `YO_I(3)` takes 4 bits           |
| Cache         | compiled kernels stay in `$HOME/.yopi`, so that the next process does not compile them |

Shapes are fixed when a kernel is built, and accesses are not checked while it runs. See
[Limits](https://yuzmh.github.io/yopi/limits/).

## Installation

YoPi is built from its source, on Linux. This takes LLVM 23 with MLIR, GNU Make, and GCC or Clang:

```sh
git clone https://github.com/yuzmh/yopi
cd yopi
make -j
sudo make install
cc program.c $(pkg-config --cflags --libs yopi) -o program
```

See [Install](https://yuzmh.github.io/yopi/install/) if LLVM is not in `/usr`, and to find out
which compiler fits your MLIR.

## License

[MIT](LICENSE)
