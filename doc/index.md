# Yo

Yo is a small library to build, compile and run compute kernels. A program describes a kernel, and Yo
compiles it while the program runs, for the processor or for a GPU of AMD. MLIR and LLVM do the hard
part. The interface is one header of C, `yo.h`, which also works from C++.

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

    /* b[i] = 2 * a[i] + b[i] for all i from 0 to 3. */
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
elements. The compiler decides about the order, threads, vectors and memory.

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

There is also a module for [Python](python.md), with kernels that look like formulas, and arrays like
those of NumPy.

## Where to go

- [Install](install.md): build Yo and use it in a project.
- [Guide](guide.md): how to write kernels, from the start.
- [Cookbook](cookbook.md): complete kernels to copy, from `axpy` to attention.
- [Devices and memory](devices.md): choice of devices, threads, copies, slices and saved kernels.
- [Performance](performance.md): what makes kernels fast.
- [Reference](reference.md): every type, function and macro.
- [The compiler](compiler.md): what happens to a kernel, the cache, and how to look inside.

Yo is young, and its interface still changes.
