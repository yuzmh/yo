# Memory access

A kernel loads elements of its arguments, variables and other tensors, and stores to its arguments
and variables. The places are given by _positions_, one for each dimension.

```c
_Alignas (64) int32_t x[5] = { 1, 4, 9, 16, 25 }, y[4];

/* The difference of neighbors.  */
yo_fn_t *f = yo_kernel (c, "difference");
yo_val_t a = yo_arg (f, yo_i32, 5), r = yo_arg (f, yo_i32, 4);
yo_val_t i = yo_axis (f, 4);
yo_val_t next = yo_load (f, a, yo_add (f, i, yo_num (f, i, 1)));

yo_store (f, r, yo_sub (f, next, yo_load (f, a, i)), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_i32, 5), yo_bufwrap (c, y, yo_i32, 4)))
    puts (yo_error ());

assert (y[0] == 3 && y[1] == 5 && y[2] == 7 && y[3] == 9);
```

## Positions

A position is any scalar of the type `yo_index`:

- an axis;
- a number, as `yo_int (f, yo_index, 0)`;
- the number of an iteration of a [loop](loops.md), or a [length](sizes.md) from `yo_len`;
- an integer after `yo_cast (f, v, yo_index)`, also one from memory;
- the result of arithmetic on positions.

Positions are numbers of 64 bits with a sign. `yo_cast (f, i, yo_f32)` makes a float of one.

## Out of bounds

A position has to be from 0 to below the length of its dimension; negative ones do not count from
the end. The axis in the example has 4 indices, and not 5, so that `i + 1` stays below 5.

Yo finds positions out of bounds if it knows their range: for sums of axes and numbers, when the
kernel is built, or at the launch if a length is [dynamic](sizes.md). Nothing is checked while the
kernel runs. A position from memory that is out of bounds loads or changes other memory, and can
stop the process.

`yo_clamp` keeps a position between two others. This repeats the last element at the end:

```c
_Alignas (64) float x[4] = { 1, 2, 3, 4 };

yo_fn_t *f = yo_kernel (c, "left");
yo_val_t a = yo_arg (f, yo_f32, 4);
yo_val_t i = yo_axis (f, 4);
yo_val_t next = yo_add (f, i, yo_num (f, i, 1));

next = yo_clamp (f, next, yo_num (f, i, 0), yo_num (f, i, 3));
yo_store (f, a, yo_load (f, a, next), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 4)))
    puts (yo_error ());

assert (x[0] == 2 && x[1] == 3 && x[2] == 4 && x[3] == 4);
```

## Conditions

`yo_storeif (f, cond, a, v, i)` only stores where the `yo_bool` `cond` is true, and leaves the other
elements as they are:

```c
_Alignas (64) float x[4] = { -1, 2, -3, 4 };

yo_fn_t *f = yo_kernel (c, "positive");
yo_val_t a = yo_arg (f, yo_f32, 4);
yo_val_t i = yo_axis (f, 4);
yo_val_t v = yo_load (f, a, i), zero = yo_num (f, v, 0);

yo_storeif (f, yo_lt (f, v, zero), a, zero, i);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 4)))
    puts (yo_error ());

assert (x[0] == 0 && x[1] == 2 && x[2] == 0 && x[3] == 4);
```

The condition does not make a load safe: `v` is computed for all indices, so its positions have to
be inside of the bounds for all of them. To choose between two values, use
[`yo_select`](values.md#operations). To leave out a whole step of a kernel, use
[`yo_if`](loops.md#conditions).

## Updates

If two indices of a store lead to the same element, one of the values stays, and it is undefined
which. An _update_ combines all of them with the element instead:

```c
_Alignas (64) uint8_t group[5] = { 0, 2, 0, 1, 2 };
_Alignas (64) float price[5] = { 1, 2, 3, 4, 5 }, sums[3];

/* sums[group[i]] += price[i]  */
yo_fn_t *f = yo_kernel (c, "groups");
yo_val_t g = yo_arg (f, yo_u8, 5), p = yo_arg (f, yo_f32, 5);
yo_val_t s = yo_arg (f, yo_f32, 3);
yo_val_t i = yo_axis (f, 5);
yo_val_t at = yo_cast (f, yo_load (f, g, i), yo_index);

yo_store (f, s, yo_num (f, s, 0));
yo_update (f, yo_op_add, s, yo_load (f, p, i), at);

if (yo_launch (f, yo_bufwrap (c, group, yo_u8, 5),
               yo_bufwrap (c, price, yo_f32, 5),
               yo_bufwrap (c, sums, yo_f32, 3)))
    puts (yo_error ());

assert (sums[0] == 4 && sums[1] == 4 && sums[2] == 7);
```

- The operation is one of `yo_op_add`, `yo_op_mul`, `yo_op_min`, `yo_op_max`, `yo_op_and`,
  `yo_op_or` and `yo_op_xor`. The last three are for integers.
- The value may depend on axes that the positions do not have.
- `yo_updateif (f, op, cond, a, v, i)` only does this where the condition is true.

## Gather and scatter

A _gather_ loads at positions from memory, and a _scatter_ updates at them. Both need a cast to
`yo_index`:

```c
_Alignas (64) float table[3][2] = { { 1, 2 }, { 3, 4 }, { 5, 6 } }, y[4][2];
_Alignas (64) int32_t rows[4] = { 2, 0, 0, 1 };

yo_fn_t *f = yo_kernel (c, "gather");
yo_val_t t = yo_arg (f, yo_f32, 3, 2), n = yo_arg (f, yo_i32, 4);
yo_val_t r = yo_arg (f, yo_f32, 4, 2);
yo_val_t i = yo_axis (f, 4), j = yo_axis (f, 2);
yo_val_t row = yo_cast (f, yo_load (f, n, i), yo_index);

yo_store (f, r, yo_load (f, t, row, j), i, j);

if (yo_launch (f, yo_bufwrap (c, table, yo_f32, 3, 2),
               yo_bufwrap (c, rows, yo_i32, 4),
               yo_bufwrap (c, y, yo_f32, 4, 2)))
    puts (yo_error ());

assert (y[0][0] == 5 && y[1][1] == 2 && y[2][1] == 2 && y[3][0] == 3);
```

The `groups` kernel above is a scatter. The [cookbook](cookbook.md#access-by-an-index) has both for
tables of any size.

## Variables

`yo_var` adds memory to a kernel that lives for one launch. It is loaded from and stored to like an
argument, and its elements are undefined before the first store. This makes a copy with a zero at
each end:

```c
_Alignas (64) float x[3] = { 1, 2, 3 }, y[3];

yo_fn_t *f = yo_kernel (c, "around");
yo_val_t a = yo_arg (f, yo_f32, 3), r = yo_arg (f, yo_f32, 3);
yo_val_t wide = yo_var (f, yo_f32, 5);
yo_val_t i = yo_axis (f, 3);
yo_val_t mid = yo_add (f, i, yo_num (f, i, 1));
yo_val_t right = yo_add (f, i, yo_num (f, i, 2));

yo_store (f, wide, yo_num (f, wide, 0));
yo_store (f, wide, yo_load (f, a, i), mid);

yo_val_t left = yo_load (f, wide, i);

yo_store (f, r, yo_add (f, left, yo_load (f, wide, right)), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 3), yo_bufwrap (c, y, yo_f32, 3)))
    puts (yo_error ());

assert (y[0] == 2 && y[1] == 4 && y[2] == 2);
```

Most kernels need no variables, as a value can be used any number of times. They are for memory that
changes step by step, mostly in [loops](loops.md). Variables come after the arguments, and before
the loops that use them.
