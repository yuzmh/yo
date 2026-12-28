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
- `yo_isdyn (n)` is 1 for a dynamic length, and 0 for a known one.

## Rules

- Each dynamic length is a dimension of at least one argument. Otherwise nobody could know it, and
  the kernel fails to compile.
- A whole number can be added to the length or taken away, as in `yo_axis (f, n - 1)`. No other
  arithmetic works on it in C. Use `yo_len` for that.
- All places with the same `n` have the same length. The launch fails if the buffers do not agree,
  and if a dimension such as `n - 1` would be 0.
- Only kernels have dynamic lengths, and `yo_data` needs known ones.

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

## Known or dynamic

Known lengths make faster code, since the compiler chooses blocks and threads for exactly these
sizes. Each known size is another kernel, which has to be compiled. So leave only those lengths open
that change often: `n` rows of 64 known columns are better than `n` rows of `m` columns. More in
[Dynamic lengths in the compiler](../how/pipeline.md#dynamic-lengths).
