# YoPi

YoPi is a small C interface to build, compile and run compute kernels. A program describes a kernel
with calls of C functions. YoPi compiles it while the program runs, for the processor or for a GPU
of AMD. MLIR and LLVM do the hard part.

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

The [quick start](start.md) explains this program line by line.

YoPi is young, and its interface still changes.

## Where to go next

| You want to                       | Read                                                                  |
| --------------------------------- | --------------------------------------------------------------------- |
| build YoPi                        | [Install](install.md)                                                 |
| understand the first kernel       | [Quick start](start.md)                                               |
| learn all parts of the interface  | [Guide](guide/index.md)                                               |
| see whole programs                | [Examples](examples.md)                                               |
| look up a function                | [Reference](reference.md)                                             |
| know what happens to a kernel     | [The compiler](how/compiler.md), and [the cache](how/cache.md)        |
| know what YoPi cannot do          | [Limits](limits.md)                                                   |
