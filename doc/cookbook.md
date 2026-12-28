# Cookbook

Complete kernels to copy and change. Each recipe is a function that builds a kernel for given sizes.
The caller launches it. The recipes need `#include <yo.h>`, and attention also `#include <math.h>`.
The [guide](guide.md) explains the parts.

## How to use a recipe

This program has the first recipe and all that is needed to run it. The others take the same steps:
open a context, build the kernel, create one buffer for each argument, write, launch and read.

```c
#include <stdio.h>
#include <yo.h>

/* y = a * x + y for n numbers. a is a single number. */
static yo_fn_t *
axpy (yo_ctx_t *c, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "axpy");
    yo_val_t a = yo_arg (f, yo_f32);
    yo_val_t x = yo_arg (f, yo_f32, n), y = yo_arg (f, yo_f32, n);

    yo_store (f, y, yo_add (f, yo_mul (f, x, a), y));

    return f;
}

int
main (void)
{
    float a = 10, x[5] = { 1, 2, 3, 4, 5 }, y[5] = { 1, 1, 1, 1, 1 };
    yo_ctx_t *c = yo_open ("cpu");

    if (!c)
        return puts (yo_error ()), 1;

    yo_fn_t *f = axpy (c, 5);
    yo_buf_t *ab = yo_bufnew (c, yo_f32);
    yo_buf_t *xb = yo_bufnew (c, yo_f32, 5), *yb = yo_bufnew (c, yo_f32, 5);

    if (yo_bufwrite (ab, 0, &a, sizeof a) || yo_bufwrite (xb, 0, x, sizeof x)
        || yo_bufwrite (yb, 0, y, sizeof y) || yo_launch (f, ab, xb, yb)
        || yo_bufread (yb, 0, y, sizeof y))
        return puts (yo_error ()), 1;

    printf ("%g %g %g %g %g\n", y[0], y[1], y[2], y[3], y[4]);
    yo_close (c);

    return 0;
}
```

```text
11 21 31 41 51
```

A number that changes between launches, like `a` here, is an argument without dimensions. A number
that is always the same is better as `yo_num` or `yo_real`, since the compiler can then use its value.

## Matrix product

`r[i][j]` is the sum of `a[i][k] * b[k][j]` over all `k`.

```c
/* r = a * b, for an m x k matrix a and a k x n matrix b. */
static yo_fn_t *
product (yo_ctx_t *c, int64_t m, int64_t k, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "product");
    yo_val_t a = yo_arg (f, yo_f32, m, k), b = yo_arg (f, yo_f32, k, n);
    yo_val_t r = yo_arg (f, yo_f32, m, n);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n), l = yo_axis (f, k);
    yo_val_t ab = yo_mul (f, yo_load (f, a, i, l), yo_load (f, b, l, j));

    yo_store (f, r, yo_sum (f, ab, l), i, j);

    return f;
}
```

Other products only differ in the positions. `yo_load (f, b, j, l)` reads `b` transposed. One more
axis `t` in all three, as in `yo_load (f, a, t, i, l)`, makes many products of small matrices at once.

## Matrix times vector

```c
/* y = a * x, for an m x n matrix a. */
static yo_fn_t *
matvec (yo_ctx_t *c, int64_t m, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "matvec");
    yo_val_t a = yo_arg (f, yo_f32, m, n), x = yo_arg (f, yo_f32, n);
    yo_val_t y = yo_arg (f, yo_f32, m);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n);
    yo_val_t ax = yo_mul (f, yo_load (f, a, i, j), yo_load (f, x, j));

    yo_store (f, y, yo_sum (f, ax, j), i);

    return f;
}
```

## Transposition

```c
/* b[j][i] = a[i][j], for an m x n matrix a of any type. */
static yo_fn_t *
transpose (yo_ctx_t *c, yo_type_t type, int64_t m, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "transpose");
    yo_val_t a = yo_arg (f, type, m, n), b = yo_arg (f, type, n, m);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n);

    yo_store (f, b, yo_load (f, a, i, j), j, i);

    return f;
}
```

A square matrix can also be transposed in place, with one argument `a` and
`yo_store (f, a, yo_load (f, a, i, j), j, i)`: the value is read before anything is stored.

## Convolution

A position may be a sum of axes. This one computes only the results for which the whole window lies in
the image, so that no position is out of bounds.

```c
/* Convolve an image of h x w points and d channels with s x s windows. The
   result has h - s + 1 rows, w - s + 1 columns and e channels. */
static yo_fn_t *
convolution (yo_ctx_t *c, int64_t h, int64_t w, int64_t d, int64_t s, int64_t e)
{
    int64_t rows = h - s + 1, columns = w - s + 1;
    yo_fn_t *f = yo_kernel (c, "convolution");
    yo_val_t image = yo_arg (f, yo_f32, h, w, d);
    yo_val_t weights = yo_arg (f, yo_f32, s, s, d, e);
    yo_val_t result = yo_arg (f, yo_f32, rows, columns, e);
    yo_val_t y = yo_axis (f, rows), x = yo_axis (f, columns);
    yo_val_t u = yo_axis (f, s), v = yo_axis (f, s);
    yo_val_t in = yo_axis (f, d), out = yo_axis (f, e);
    yo_val_t row = yo_add (f, y, u), column = yo_add (f, x, v);
    yo_val_t point = yo_load (f, image, row, column, in);
    yo_val_t term = yo_mul (f, point, yo_load (f, weights, u, v, in, out));

    yo_store (f, result, yo_sum (f, term, u, v, in), y, x, out);

    return f;
}
```

To get a result of the same size as the image, move the points outside to the closest edge.
`yo_clamp` keeps a position between two others:

```c
/* The mean of the 3 x 3 points around each point of an h x w image. */
static yo_fn_t *
blur (yo_ctx_t *c, int64_t h, int64_t w)
{
    yo_fn_t *f = yo_kernel (c, "blur");
    yo_val_t image = yo_arg (f, yo_f32, h, w), result = yo_arg (f, yo_f32, h, w);
    yo_val_t y = yo_axis (f, h), x = yo_axis (f, w);
    yo_val_t u = yo_axis (f, 3), v = yo_axis (f, 3);
    yo_val_t zero = yo_num (f, y, 0), one = yo_num (f, y, 1);
    yo_val_t row = yo_sub (f, yo_add (f, y, u), one);
    yo_val_t column = yo_sub (f, yo_add (f, x, v), one);

    row = yo_clamp (f, row, zero, yo_num (f, y, h - 1));
    column = yo_clamp (f, column, zero, yo_num (f, x, w - 1));

    yo_val_t sum = yo_sum (f, yo_load (f, image, row, column), u, v);

    yo_store (f, result, yo_div (f, sum, yo_num (f, sum, 9)), y, x);

    return f;
}
```

## Stencil in a loop

The values are read before any is stored, so one array is enough. The points at the edge stay as they
are.

```c
/* Let heat flow on a grid of n x n points, for a number of steps, in place. */
static yo_fn_t *
heat (yo_ctx_t *c, int64_t n, int64_t steps)
{
    yo_fn_t *f = yo_kernel (c, "heat");
    yo_val_t grid = yo_arg (f, yo_f32, n, n);

    yo_loop (f, steps);

    yo_val_t i = yo_axis (f, n - 2), j = yo_axis (f, n - 2);
    yo_val_t one = yo_num (f, i, 1), two = yo_num (f, i, 2);
    yo_val_t y = yo_add (f, i, one), x = yo_add (f, j, one);
    yo_val_t left = yo_load (f, grid, y, j);
    yo_val_t right = yo_load (f, grid, y, yo_add (f, j, two));
    yo_val_t up = yo_load (f, grid, i, x);
    yo_val_t down = yo_load (f, grid, yo_add (f, i, two), x);
    yo_val_t around = yo_add (f, yo_add (f, left, right), yo_add (f, up, down));
    yo_val_t middle = yo_load (f, grid, y, x);
    yo_val_t half = yo_mul (f, middle, yo_num (f, middle, 0.5));
    yo_val_t rest = yo_mul (f, around, yo_num (f, around, 0.125));

    yo_store (f, grid, yo_add (f, half, rest), y, x);
    yo_endloop (f);

    return f;
}
```

## Softmax

The largest number of a row is taken away first, so that `exp` never overflows.

```c
/* The softmax of each row of an m x n matrix. */
static yo_fn_t *
softmax (yo_ctx_t *c, int64_t m, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "softmax");
    yo_val_t x = yo_arg (f, yo_f32, m, n), y = yo_arg (f, yo_f32, m, n);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n);
    yo_val_t v = yo_load (f, x, i, j);
    yo_val_t e = yo_exp (f, yo_sub (f, v, yo_maxof (f, v, j)));

    yo_store (f, y, yo_div (f, e, yo_sum (f, e, j)), i, j);

    return f;
}
```

## Layer normalization

```c
/* Give each row of an m x n matrix the mean 0 and the variance 1, and then
   scale and shift each column. */
static yo_fn_t *
layernorm (yo_ctx_t *c, int64_t m, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "layernorm");
    yo_val_t x = yo_arg (f, yo_f32, m, n);
    yo_val_t scale = yo_arg (f, yo_f32, n), shift = yo_arg (f, yo_f32, n);
    yo_val_t y = yo_arg (f, yo_f32, m, n);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n);
    yo_val_t v = yo_load (f, x, i, j), count = yo_num (f, v, n);
    yo_val_t far = yo_sub (f, v, yo_div (f, yo_sum (f, v, j), count));
    yo_val_t squares = yo_sum (f, yo_mul (f, far, far), j);
    yo_val_t variance = yo_div (f, squares, count);
    yo_val_t factor = yo_rsqrt (f, yo_add (f, variance, yo_num (f, v, 1e-5)));
    yo_val_t unit = yo_mul (f, far, factor);
    yo_val_t a = yo_load (f, scale, j), b = yo_load (f, shift, j);

    yo_store (f, y, yo_fma (f, unit, a, b), i, j);

    return f;
}
```

## Attention

`t` tokens have queries, keys and values for `h` heads of `d` numbers each. The weights are used for
all `d` numbers of a result, so `yo_bind` makes a tensor of them. With `causal`, a token only sees
itself and those before it.

```c
#include <math.h>

/* r[i][g] = the sum over j of softmax(q[i][g] . key[j][g] / sqrt(d)) * v[j][g],
   for each head g. */
static yo_fn_t *
attention (yo_ctx_t *c, int64_t t, int64_t h, int64_t d, int causal)
{
    yo_fn_t *f = yo_kernel (c, "attention");
    yo_val_t query = yo_arg (f, yo_f32, t, h, d);
    yo_val_t key = yo_arg (f, yo_f32, t, h, d);
    yo_val_t value = yo_arg (f, yo_f32, t, h, d);
    yo_val_t r = yo_arg (f, yo_f32, t, h, d);
    yo_val_t i = yo_axis (f, t), j = yo_axis (f, t);
    yo_val_t g = yo_axis (f, h), e = yo_axis (f, d);
    yo_val_t q = yo_load (f, query, i, g, e), k = yo_load (f, key, j, g, e);
    yo_val_t s = yo_sum (f, yo_mul (f, q, k), e);

    s = yo_mul (f, s, yo_num (f, s, 1 / sqrt (d)));

    if (causal)
        s = yo_select (f, yo_le (f, j, i), s, yo_num (f, s, -INFINITY));

    yo_val_t x = yo_exp (f, yo_sub (f, s, yo_maxof (f, s, j)));
    yo_val_t share = yo_div (f, x, yo_sum (f, x, j));
    yo_val_t weights = yo_bind (f, share, g, i, j);
    yo_val_t term = yo_mul (f, yo_load (f, weights, g, i, j),
                            yo_load (f, value, j, g, e));

    yo_store (f, r, yo_sum (f, term, j), i, g, e);

    return f;
}
```

## Histogram

Several indices lead to the same bin, so this needs an update. A store would lose some of them.

```c
/* Count how often each of the 256 values is in n bytes. */
static yo_fn_t *
histogram (yo_ctx_t *c, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "histogram");
    yo_val_t x = yo_arg (f, yo_u8, n), bins = yo_arg (f, yo_u32, 256);
    yo_val_t i = yo_axis (f, n);
    yo_val_t bin = yo_cast (f, yo_load (f, x, i), yo_index);

    yo_store (f, bins, yo_num (f, bins, 0));
    yo_update (f, yo_op_add, bins, yo_int (f, yo_u32, 1), bin);

    return f;
}
```

## Products of small integers

The result of an operation has the type of its operands, so a sum of products of 8 bits would wrap
around. Cast before the product:

```c
/* r = a * b with elements of 8 bits, and sums of 32 bits. */
static yo_fn_t *
product8 (yo_ctx_t *c, int64_t m, int64_t k, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "product8");
    yo_val_t a = yo_arg (f, yo_i8, m, k), b = yo_arg (f, yo_i8, k, n);
    yo_val_t r = yo_arg (f, yo_i32, m, n);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n), l = yo_axis (f, k);
    yo_val_t x = yo_cast (f, yo_load (f, a, i, l), yo_i32);
    yo_val_t y = yo_cast (f, yo_load (f, b, l, j), yo_i32);

    yo_store (f, r, yo_sum (f, yo_mul (f, x, y), l), i, j);

    return f;
}
```

The way back to 8 bits needs a factor, rounding and limits, since `yo_cast` alone keeps the lowest
bits of a number that is too large:

```c
/* y = x * factor, rounded and limited to 8 bits, for n numbers. */
static yo_fn_t *
quantize (yo_ctx_t *c, int64_t n, double factor)
{
    yo_fn_t *f = yo_kernel (c, "quantize");
    yo_val_t x = yo_arg (f, yo_i32, n), y = yo_arg (f, yo_i8, n);
    yo_val_t v = yo_cast (f, x, yo_f32);
    yo_val_t low = yo_num (f, v, -128), high = yo_num (f, v, 127);

    v = yo_round (f, yo_mul (f, v, yo_num (f, v, factor)));
    yo_store (f, y, yo_cast (f, yo_clamp (f, v, low, high), yo_i8));

    return f;
}
```

## Products of bits

If the bits of a word stand for the numbers 1 and -1, the product of two rows is a count of equal
bits. Here, all rows of `a` meet all rows of `b`.

```c
/* r[i][j] = the number of equal bits in row i of a and row j of b. a has m
   rows, b has n rows, and each row has w words of 64 bits. */
static yo_fn_t *
equalbits (yo_ctx_t *c, int64_t m, int64_t n, int64_t w)
{
    yo_fn_t *f = yo_kernel (c, "equalbits");
    yo_val_t a = yo_arg (f, yo_u64, m, w), b = yo_arg (f, yo_u64, n, w);
    yo_val_t r = yo_arg (f, yo_u32, m, n);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n), l = yo_axis (f, w);
    yo_val_t same = yo_not (f, yo_xor (f, yo_load (f, a, i, l),
                                       yo_load (f, b, j, l)));
    yo_val_t count = yo_cast (f, yo_popcount (f, same), yo_u32);

    yo_store (f, r, yo_sum (f, count, l), i, j);

    return f;
}
```

The product of the rows as numbers is `2 * r[i][j] - 64 * w`.

Single bits work too: with `yo_bool`, memory has 8 elements in each byte. This is a product of two
matrices of bits, where `and` is the product:

```c
/* r[i][j] = the number of l for which a[i][l] and b[l][j] are both 1. */
static yo_fn_t *
product1 (yo_ctx_t *c, int64_t m, int64_t k, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "product1");
    yo_val_t a = yo_arg (f, yo_bool, m, k), b = yo_arg (f, yo_bool, k, n);
    yo_val_t r = yo_arg (f, yo_u32, m, n);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n), l = yo_axis (f, k);
    yo_val_t both = yo_and (f, yo_load (f, a, i, l), yo_load (f, b, l, j));

    yo_store (f, r, yo_sum (f, yo_cast (f, both, yo_u32), l), i, j);

    return f;
}
```

## Position of the largest number

There is no operation for this, but two reductions do it: the first finds the largest number, and the
second the first position that has it. Reductions do not work on positions, so this casts them to
integers of 64 bits.

```c
/* p[i] = the first position of the largest number in row i. If the row has a
   NaN, p[i] is n. */
static yo_fn_t *
argmax (yo_ctx_t *c, int64_t m, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "argmax");
    yo_val_t x = yo_arg (f, yo_f32, m, n), p = yo_arg (f, yo_i64, m);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, n);
    yo_val_t v = yo_load (f, x, i, j);
    yo_val_t ismost = yo_eq (f, v, yo_maxof (f, v, j));
    yo_val_t position = yo_cast (f, j, yo_i64);

    position = yo_select (f, ismost, position, yo_num (f, position, n));
    yo_store (f, p, yo_minof (f, position, j), i);

    return f;
}
```

## Prefix sums

There is no operation for prefix sums either. This kernel adds each element to the one 1 after it,
then 2 after it, then 4, and so on. A store reads the old elements, so it works in place.

```c
/* x[i] = the sum of x[0] to x[i], for n numbers. */
static yo_fn_t *
prefixsum (yo_ctx_t *c, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "prefixsum");
    yo_val_t x = yo_arg (f, yo_i32, n);

    for (int64_t distance = 1; distance < n; distance *= 2)
    {
        yo_val_t i = yo_axis (f, n - distance);
        yo_val_t to = yo_add (f, i, yo_num (f, i, distance));
        yo_val_t sum = yo_add (f, yo_load (f, x, to), yo_load (f, x, i));

        yo_store (f, x, sum, to);
    }

    return f;
}
```

This is more work than one pass over the array: about `log2(n)` passes. A plain loop in C can be the
better choice for a prefix sum alone. The loop in the recipe is one of C, which runs while the kernel
is built.

## Access by an index

A position may come from memory. It has to be cast to `yo_index`, and Yo does not check whether it is
inside of the shape. This reads rows of a table, as for the embeddings of tokens:

```c
/* out[i] = table[rows[i]], for m rows out of a table of n rows with d
   numbers. */
static yo_fn_t *
gather (yo_ctx_t *c, int64_t m, int64_t n, int64_t d)
{
    yo_fn_t *f = yo_kernel (c, "gather");
    yo_val_t table = yo_arg (f, yo_f32, n, d), rows = yo_arg (f, yo_i32, m);
    yo_val_t out = yo_arg (f, yo_f32, m, d);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, d);
    yo_val_t row = yo_cast (f, yo_load (f, rows, i), yo_index);

    yo_store (f, out, yo_load (f, table, row, j), i, j);

    return f;
}
```

This is the opposite, which adds rows into a table. The same row may come several times:

```c
/* table[rows[i]] += in[i], for m rows. */
static yo_fn_t *
scatter (yo_ctx_t *c, int64_t m, int64_t n, int64_t d)
{
    yo_fn_t *f = yo_kernel (c, "scatter");
    yo_val_t in = yo_arg (f, yo_f32, m, d), rows = yo_arg (f, yo_i32, m);
    yo_val_t table = yo_arg (f, yo_f32, n, d);
    yo_val_t i = yo_axis (f, m), j = yo_axis (f, d);
    yo_val_t row = yo_cast (f, yo_load (f, rows, i), yo_index);

    yo_update (f, yo_op_add, table, yo_load (f, in, i, j), row, j);

    return f;
}
```

## Random numbers

There is no generator with a state, as all elements are computed at once. Instead, mix the bits of the
position and of a seed. This is the generator SplitMix64, whose state is only a counter:

```c
/* Fill x with n random numbers from 0 to 1, without 1. Each seed gives other
   numbers, and the same seed always the same ones. */
static yo_fn_t *
randoms (yo_ctx_t *c, int64_t n)
{
    yo_fn_t *f = yo_kernel (c, "randoms");
    yo_val_t seed = yo_arg (f, yo_u64), x = yo_arg (f, yo_f32, n);
    yo_val_t i = yo_axis (f, n);
    yo_val_t step = yo_int (f, yo_u64, 0x9e3779b97f4a7c15u);
    yo_val_t one = yo_int (f, yo_u64, 1);
    yo_val_t count = yo_add (f, yo_cast (f, i, yo_u64), one);
    yo_val_t z = yo_add (f, seed, yo_mul (f, count, step));

    z = yo_xor (f, z, yo_shr (f, z, yo_num (f, z, 30)));
    z = yo_mul (f, z, yo_int (f, yo_u64, 0xbf58476d1ce4e5b9u));
    z = yo_xor (f, z, yo_shr (f, z, yo_num (f, z, 27)));
    z = yo_mul (f, z, yo_int (f, yo_u64, 0x94d049bb133111ebu));
    z = yo_xor (f, z, yo_shr (f, z, yo_num (f, z, 31)));

    /* The upper 24 bits fit into a float without rounding. */
    yo_val_t v = yo_cast (f, yo_shr (f, z, yo_num (f, z, 40)), yo_f32);

    yo_store (f, x, yo_mul (f, v, yo_num (f, v, 0x1p-24)), i);

    return f;
}
```
