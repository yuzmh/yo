# Dynamic lengths

A _dynamic length_ is a length of a kernel that only the launch knows, from the shapes of its
buffers. So one compiled kernel runs on buffers of any length. `yo_dyn` returns one:

```c
_Alignas (64) float x[6] = { 1, 10, 2, 20, 6, 60 }, y[2];

/* The mean of each column of a matrix with n rows.  */
yo_fn_t *f = yo_kernel (c, "columns");
int64_t n = yo_dyn (f);
yo_val_t a = yo_arg (f, yo_f32, n, 2), r = yo_arg (f, yo_f32, 2);
yo_val_t i = yo_axis (f, n), j = yo_axis (f, 2);
yo_val_t sum = yo_sum (f, yo_load (f, a, i, j), i);
yo_val_t count = yo_cast (f, yo_len (f, n), yo_f32);

yo_store (f, r, yo_div (f, sum, count), j);

yo_buf_t *out = yo_bufwrap (c, y, yo_f32, 2);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 3, 2), out))
    puts (yo_error ());

assert (y[0] == 3 && y[1] == 30);

/* The same kernel with two rows.  */
if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2, 2), out))
    puts (yo_error ());

assert (y[0] == 1.5f && y[1] == 15);
```

- `n` is a number that stands for the length. It goes wherever a length goes: into the shapes of
  arguments and variables, into axes and into loops.
- `yo_len (f, n)` is the length as a [position](memory.md#positions), to compute with it in the
  kernel.
- `yo_isdyn (n)` is 1 for a dynamic length, also with a number added, and 0 for a known one.

| Where                                               | Dynamic lengths                                     |
| --------------------------------------------------- | --------------------------------------------------- |
| `yo_arg`, `yo_var`, `yo_axis`, `yo_len`             | yes, also as `n + 1` or `n - 1`                     |
| `yo_loop`, `yo_while`                               | no; see [another way](loops.md#a-loop-for-each-row) |
| `yo_data`                                           | no                                                  |
| arguments and variables of functions from `yo_func` | no                                                  |
| `yo_bufnew` and other buffers                       | no, as buffers have known lengths                   |

`yo_dim` and `yo_argdim` return the same number `n` for such a dimension.

## Rules

- Each dynamic length is a dimension of at least one argument. Otherwise nobody could know it, and
  the kernel fails to compile.
- A whole number can be added to the length or taken away, as in `yo_axis (f, n - 1)`. No other
  arithmetic works on it in C. Use `yo_len` for that.
- All places with the same `n` have the same length. The launch fails if the buffers do not agree,
  and if a dimension such as `n - 1` would be 0.
- A kernel has at most 1024 dynamic lengths. They belong to this kernel, and not to others.
- The shape of an argument proves that `n` is above 0, but not that `n - 5` is. A store over an axis
  of such a length does nothing if it is not. A variable of such a length is undefined then, so
  check the buffers before the launch.
- A reduction over a dynamic axis needs a value that loads elements along this axis. A sum of
  numbers or of positions alone fails to compile, with `a step needs too much memory of its own`.
  To count all elements, use `yo_len`.
- Positions with dynamic lengths are checked when the kernel is built, or else when a launch has new
  shapes; see [Out of bounds](memory.md#out-of-bounds).

```c
yo_fn_t *f = yo_kernel (c, "difference");
int64_t n = yo_dyn (f);
yo_val_t x = yo_arg (f, yo_f32, n), y = yo_arg (f, yo_f32, n - 1);
yo_val_t i = yo_axis (f, n - 1);
yo_val_t next = yo_load (f, x, yo_add (f, i, yo_num (f, i, 1)));

yo_store (f, y, yo_sub (f, next, yo_load (f, x, i)), i);

yo_buf_t *four = yo_bufnew (c, yo_f32, 4), *three = yo_bufnew (c, yo_f32, 3);

assert (!yo_buffill (four, 0) && !yo_launch (f, four, three));
assert (yo_launch (f, four, four)); /* The second one is too long.  */
```

The launch finds `n` in the first buffer that has it, and compares all others. It fails before the
kernel runs, with one of these texts:

| Text                                                                         | Reason                                         |
| ---------------------------------------------------------------------------- | ---------------------------------------------- |
| buffer 1 does not fit to the others: its dimension of length 4 should have 3 | two buffers do not agree about `n`             |
| a dimension of buffer 1 is too short                                         | an argument has `n + 2`, and the buffer 1 or 2 |
| the kernel reaches position 8 of a dimension of length 3                     | an axis is longer than what it loads from      |

If nobody knows a length, compiling fails with `no argument has the dynamic length 0`, counted in
the order of `yo_dyn`.

## New shapes

The first launch with new shapes finds the memory between the steps and the units of work anew. This
is short, and nothing is compiled. The numbers are kept as long as the shapes stay the same.
`yo_fntmp` is 0 before the first launch, and tells about the last one afterwards.

## Known or dynamic

Known lengths make faster code, since the compiler chooses blocks and threads for exactly these
sizes. Each known size is another kernel, which has to be compiled. So leave only those lengths open
that change often: `n` rows of 64 known columns are better than `n` rows of `m` columns. More in
[Dynamic lengths in the compiler](../how/pipeline.md#dynamic-lengths).
