# Examples

Each example is a whole program. Compile it with

```sh
cc example.c $(pkg-config --cflags --libs yopi) -o example
```

## Matrix product

`p` is the axis over which the products are added. The compiler recognizes this shape of a sum, and
computes it in blocks.

```c
#include <stdio.h>
#include <stdlib.h>
#include <yopi.h>

enum { M = 2, N = 3, P = 4 };

static void check(int bad)
{
    if (bad) {
        fprintf(stderr, "%s\n", yo_error());
        exit(1);
    }
}

int main(void)
{
    yo_ctx *c = yo_open("cpu");
    check(!c);

    yo_kern *k = yo_newkern(c);
    yo_ten *a = yo_arg(k, YO_F32, YO_SHAPE(M, P));
    yo_ten *b = yo_arg(k, YO_F32, YO_SHAPE(P, N));
    yo_ten *out = yo_arg(k, YO_F32, YO_SHAPE(M, N));
    yo_ten *i = yo_axis(k, M), *j = yo_axis(k, N), *p = yo_axis(k, P);
    yo_ten *product = yo_mul(yo_at(a, i, p), yo_at(b, p, j));

    yo_store(yo_at(out, i, j), yo_reduce(YO_ADD, product, p));
    check(yo_compile(k));

    float x[M][P] = {{1, 2, 3, 4}, {5, 6, 7, 8}};
    float y[P][N] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}};
    float z[M][N];
    yo_buf *bx = yo_newbuf(c, YO_F32, YO_SHAPE(M, P));
    yo_buf *by = yo_newbuf(c, YO_F32, YO_SHAPE(P, N));
    yo_buf *bz = yo_newbuf(c, YO_F32, YO_SHAPE(M, N));
    check(!bx || !by || !bz);

    check(yo_write(bx, x) || yo_write(by, y) || yo_launch(k, bx, by, bz) ||
          yo_read(bz, z));

    for (int r = 0; r < M; r++) /* 5 6 7, and 13 14 15 */
        printf("%g %g %g\n", z[r][0], z[r][1], z[r][2]);
    yo_close(c);
}
```

## Stencil

This spreads heat along a rod. Each iteration of the loop computes all inner points from the points
of the iteration before. The two ends stay as they are.

The axis has two indices less than the rod, so `i`, `i + 1` and `i + 2` are always inside. The
store reads and writes the same memory: all its values are read before, so no second array is
needed in the kernel.

```c
#include <stdio.h>
#include <stdlib.h>
#include <yopi.h>

enum { N = 9, STEPS = 1000 };

static void check(int bad)
{
    if (bad) {
        fprintf(stderr, "%s\n", yo_error());
        exit(1);
    }
}

int main(void)
{
    yo_ctx *c = yo_open("cpu");
    check(!c);

    yo_kern *k = yo_newkern(c);
    yo_ten *heat = yo_arg(k, YO_F64, YO_SHAPE(N));

    yo_for(k, STEPS);
    yo_ten *i = yo_axis(k, N - 2);
    yo_ten *here = yo_add(i, yo_int(i, 1));
    yo_ten *left = yo_at(heat, i);
    yo_ten *mid = yo_at(heat, here);
    yo_ten *right = yo_at(heat, yo_add(i, yo_int(i, 2)));

    /* mid + (left - 2 * mid + right) / 4  */
    yo_ten *around = yo_mul(yo_add(left, right), yo_float(mid, 0.25));
    yo_store(yo_at(heat, here), yo_add(yo_mul(mid, yo_float(mid, 0.5)), around));
    yo_end(k);
    check(yo_compile(k));

    double rod[N] = {0, 0, 0, 0, 0, 0, 0, 0, 80};
    yo_buf *b = yo_newbuf(c, YO_F64, YO_SHAPE(N));
    check(!b || yo_write(b, rod) || yo_launch(k, b) || yo_read(b, rod));

    for (int n = 0; n < N; n++) /* 0.0 10.0 20.0 and so on, up to 80.0 */
        printf("%.1f ", rod[n]);
    puts("");
    yo_close(c);
}
```

## Histogram

The place depends on data, and many elements lead to the same one. So this needs `yo_update` and
not `yo_store`.

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <yopi.h>

enum { N = 1024 };

static void check(int bad)
{
    if (bad) {
        fprintf(stderr, "%s\n", yo_error());
        exit(1);
    }
}

int main(void)
{
    yo_ctx *c = yo_open("cpu");
    check(!c);

    yo_kern *k = yo_newkern(c);
    yo_ten *text = yo_arg(k, YO_U8, YO_SHAPE(N));
    yo_ten *counts = yo_arg(k, YO_U32, YO_SHAPE(256));
    yo_ten *i = yo_axis(k, N);
    yo_ten *place = yo_cast(yo_at(text, i), YO_INDEX);

    yo_store(counts, yo_int(counts, 0));
    yo_update(YO_ADD, yo_at(counts, place), yo_int(counts, 1));
    check(yo_compile(k));

    unsigned char bytes[N] = {0};
    uint32_t result[256];
    strcpy((char *)bytes, "a kernel counts the letters of this text");
    yo_buf *in = yo_newbuf(c, YO_U8, YO_SHAPE(N));
    yo_buf *out = yo_newbuf(c, YO_U32, YO_SHAPE(256));
    check(!in || !out || yo_write(in, bytes) || yo_launch(k, in, out) ||
          yo_read(out, result));

    printf("e: %u, t: %u\n", result['e'], result['t']); /* e: 6, t: 7 */
    yo_close(c);
}
```

## Bits

This finds out in how many bits a row of bits differs from each row of a table. Rows are 256 bits,
as four numbers of 64 bits. `yo_xor` leaves the bits that differ, and `yo_popcnt` counts them.

```c
#include <stdio.h>
#include <stdlib.h>
#include <yopi.h>

enum { ROWS = 3, WORDS = 4 };

static void check(int bad)
{
    if (bad) {
        fprintf(stderr, "%s\n", yo_error());
        exit(1);
    }
}

int main(void)
{
    yo_ctx *c = yo_open("cpu");
    check(!c);

    yo_kern *k = yo_newkern(c);
    yo_ten *table = yo_arg(k, YO_U64, YO_SHAPE(ROWS, WORDS));
    yo_ten *query = yo_arg(k, YO_U64, YO_SHAPE(WORDS));
    yo_ten *far = yo_arg(k, YO_U32, YO_SHAPE(ROWS));
    yo_ten *row = yo_axis(k, ROWS), *word = yo_axis(k, WORDS);

    yo_ten *differ = yo_xor(yo_at(table, row, word), yo_at(query, word));
    yo_ten *count = yo_cast(yo_popcnt(differ), YO_U32);
    yo_store(yo_at(far, row), yo_reduce(YO_ADD, count, word));
    check(yo_compile(k));

    uint64_t t[ROWS][WORDS] = {{0}, {1, 1, 1, 1}, {~0ull, ~0ull, ~0ull, ~0ull}};
    uint64_t q[WORDS] = {1, 0, 0, 0};
    uint32_t d[ROWS];
    yo_buf *bt = yo_newbuf(c, YO_U64, YO_SHAPE(ROWS, WORDS));
    yo_buf *bq = yo_newbuf(c, YO_U64, YO_SHAPE(WORDS));
    yo_buf *bd = yo_newbuf(c, YO_U32, YO_SHAPE(ROWS));
    check(!bt || !bq || !bd || yo_write(bt, t) || yo_write(bq, q));
    check(yo_launch(k, bt, bq, bd) || yo_read(bd, d));

    printf("%u %u %u\n", d[0], d[1], d[2]); /* 1 3 255 */
    yo_close(c);
}
```

## A shared definition

`dot` takes two whole tensors. One kernel computes the length of a vector with it, and the other
the cosine of the angle between two of them.

```c
#include <stdio.h>
#include <stdlib.h>
#include <yopi.h>

enum { N = 4 };

static void check(int bad)
{
    if (bad) {
        fprintf(stderr, "%s\n", yo_error());
        exit(1);
    }
}

static yo_def *newdot(yo_ctx *c)
{
    yo_def *d = yo_newdef(c);
    yo_ten *a = yo_arg(d, YO_F32, YO_SHAPE(N));
    yo_ten *b = yo_arg(d, YO_F32, YO_SHAPE(N));
    yo_ten *i = yo_axis(d, N);

    yo_ret(d, yo_reduce(YO_ADD, yo_mul(yo_at(a, i), yo_at(b, i)), i));

    return d;
}

int main(void)
{
    yo_ctx *c = yo_open("cpu");
    check(!c);

    yo_def *dot = newdot(c);

    yo_kern *length = yo_newkern(c);
    yo_ten *v = yo_arg(length, YO_F32, YO_SHAPE(N));
    yo_ten *l = yo_arg(length, YO_F32, YO_SCALAR);
    yo_store(l, yo_sqrt(yo_call(dot, v, v)));

    yo_kern *cosine = yo_newkern(c);
    yo_ten *x = yo_arg(cosine, YO_F32, YO_SHAPE(N));
    yo_ten *y = yo_arg(cosine, YO_F32, YO_SHAPE(N));
    yo_ten *r = yo_arg(cosine, YO_F32, YO_SCALAR);
    yo_ten *both = yo_mul(yo_call(dot, x, x), yo_call(dot, y, y));
    yo_store(r, yo_div(yo_call(dot, x, y), yo_sqrt(both)));

    float p[N] = {3, 0, 4, 0}, q[N] = {4, 0, 3, 0}, result;
    yo_buf *bp = yo_newbuf(c, YO_F32, YO_SHAPE(N));
    yo_buf *bq = yo_newbuf(c, YO_F32, YO_SHAPE(N));
    yo_buf *br = yo_newbuf(c, YO_F32, YO_SCALAR);
    check(!bp || !bq || !br || yo_write(bp, p) || yo_write(bq, q));

    check(yo_launch(length, bp, br) || yo_read(br, &result));
    printf("%g\n", result); /* 5 */
    check(yo_launch(cosine, bp, bq, br) || yo_read(br, &result));
    printf("%.2f\n", result); /* 0.96 */
    yo_close(c);
}
```
