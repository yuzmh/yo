# Quick start

This page explains one small program. It needs an [installed](install.md) library.

Save this as `first.c`:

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

Compile and run it:

```sh
cc first.c $(pkg-config --cflags --libs yopi) -o first
./first
```

## Open a device

`yo_open("cpu")` returns a *context*: the device with everything that belongs to it. To use a GPU
of AMD, write `"rocm"` instead. The rest of the program stays the same.

## Describe the kernel

- `yo_newkern` begins a kernel. Nothing runs yet: each of the following calls adds something to its
  description.
- `yo_arg` adds an argument: memory of 4 floats with 32 bits. The two arguments have no names. They
  are known by their order.
- `yo_axis(k, 4)` is an *axis*. It stands for all indices from 0 to 3.
- `yo_at(a, i)` is the element of `a` at the index `i`, for each `i` at once.
- `yo_float(ai, 2)` is the number 2 in the type of `ai`. `yo_mul` and `yo_add` compute with single
  elements.
- `yo_store` writes the sum into the element of `b` at `i`, for all `i`.

There is no loop over `i`. The compiler chooses the order, and what runs in parallel.

## Run it

- `yo_newbuf` reserves memory on the device, and `yo_write` copies the numbers into it.
- `yo_launch(k, in, out)` runs the kernel with one buffer for each argument. The first launch
  compiles the kernel. Later launches use the same machine code.
- `yo_read` waits for the launch and copies the result back.
- `yo_close` frees the context with its kernels and buffers.

The compiled kernel is also kept [on disk](how/cache.md), and the next run of the program finds it
there.

## Mistakes

The functions that describe a kernel return `NULL` after a mistake, and accept `NULL` as a value.
So only the last step has to be checked. Here, `yo_launch` returns -1, and `yo_error` has the text
of the first mistake. More in [Errors](guide/errors.md).

Go on with the [guide](guide/index.md), or with the [examples](examples.md).
