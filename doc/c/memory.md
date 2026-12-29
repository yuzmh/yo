# Memory access

A kernel loads elements of its arguments, variables and other tensors, and stores to its arguments
and variables. The places are given by _positions_, one for each dimension.

```c
_Alignas (64) int32_t x[5] = { 1, 4, 9, 16, 25 }, y[4];

/* The difference of neighbors.  */
yo_kern_t *f = yo_kernel (c, "difference");
yo_val_t a = yo_arg (f, yo_i32, 5), r = yo_arg (f, yo_i32, 4);
yo_val_t i = yo_axis (f, 4);
yo_val_t next = yo_load (f, a, yo_add (f, i, yo_num (f, i, 1)));

yo_store (f, r, yo_sub (f, next, yo_load (f, a, i)), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_i32, 5), yo_bufwrap (c, y, yo_i32, 4)))
    puts (yo_lasterr ());

assert (y[0] == 3 && y[1] == 5 && y[2] == 7 && y[3] == 9);
```

## Positions

A position is any scalar of the type `yo_index`:

- an axis;
- a number, as `yo_int (f, yo_index, 0)`;
- the number of an iteration of a [loop](loops.md), or a [length](sizes.md) from `yo_len`;
- an integer after `yo_cast (f, v, yo_index)`, also one from memory;
- the result of arithmetic on positions.

Positions are numbers of 64 bits with a sign. `yo_cast (f, i, yo_f32)` makes a float of one, and
arithmetic, `min`, `max` and comparisons work on them. A number of another type is the mistake
`a position needs the type of an index; cast it`.

There is one position for each dimension. A memory with no dimensions, as from `yo_arg (f, yo_f32)`,
takes none.

## Loads

`yo_load (f, a, ...)` returns the element of `a` at some positions. `a` is an argument, a variable,
or any other tensor, such as the result of `yo_bind`, `yo_data` or an operation. The result is a
scalar with the type of `a`, and depends on all axes of the positions.

Without positions, `yo_load (f, a)` is all of `a` as it is now; see [Before and after a
store](#before-and-after-a-store).

## Stores

`yo_store (f, a, v, ...)` stores the scalar `v` to the element of `a` at some positions, for all
indices of their axes. `a` is an argument or a variable of a kernel, and nothing else.

- `v` has the type of `a`.
- All axes that `v` depends on are in the positions. An axis in the positions that `v` does not
  depend on is fine: each index stores the same value.
- Elements that no index reaches keep what they have. So a store may write a row, every element
  behind the first, or a diagonal, with `yo_store (f, a, v, i, i)`.
- If two indices reach the same element, one of the values stays, and it is undefined which. Use an
  [update](#updates) to combine them.
- Without positions, `yo_store (f, a, v)` stores to all of `a`. `v` is a tensor of the same shape,
  or a single number for each element. It must not depend on an axis.

## Before and after a store

Stores take effect in the order of the calls. An argument or a variable stands for its memory as it
is at that place of the kernel. Every other value is computed from what the memory contained when
the value was made, also if it is used later:

| Value               | Which elements it has                      |
| ------------------- | ------------------------------------------ |
| `a`, an argument    | those that `a` has where the value is used |
| `yo_load (f, a)`    | those that `a` had at this call            |
| `yo_load (f, a, i)` | those that `a` had at this call            |
| `yo_add (f, a, b)`  | those that `a` and `b` had at this call    |

So `yo_load (f, a)` keeps the old elements. This exchanges two arrays:

```c
_Alignas (64) float x[2] = { 1, 2 }, y[2] = { 3, 4 };

yo_kern_t *f = yo_kernel (c, "exchange");
yo_val_t a = yo_arg (f, yo_f32, 2), b = yo_arg (f, yo_f32, 2);
yo_val_t old = yo_load (f, a);

yo_store (f, a, b);
yo_store (f, b, old);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2), yo_bufwrap (c, y, yo_f32, 2)))
    puts (yo_lasterr ());

assert (x[0] == 3 && x[1] == 4 && y[0] == 1 && y[1] == 2);
```

- A store loads all old elements before it changes any, also if it loads from the memory that it
  stores to. So `x[i + 1] = x[i]` moves all elements by one.
- This costs a copy only if the old elements are still needed after a store. The compiler finds out,
  and works in place if it can.

## Out of bounds

A position has to be from 0 to below the length of its dimension; negative ones do not count from
the end. The axis in the example has 4 indices, and not 5, so that `i + 1` stays below 5.

Yo knows the range of a position that only consists of axes and numbers, joined by `yo_add`,
`yo_sub` and `yo_mul`. If it reaches out of the dimension for any index, this is a mistake when the
kernel is built:

```text
'yo.load' op reaches position 4 of a dimension of length 4
```

| Position                                                                            | Check                       |
| ----------------------------------------------------------------------------------- | --------------------------- |
| axes and numbers, with known lengths                                                | when the kernel is built    |
| the same, with one [dynamic](sizes.md) length for both                              | when the kernel is built    |
| the same, if the axis and the dimension have other lengths, of which one is dynamic | at a launch with new shapes |
| from memory, from `yo_len`, from the number of an iteration                         | none                        |
| after `yo_div`, `yo_mod`, `yo_min`, `yo_clamp` or others                            | none                        |

The same holds for stores and updates. A condition does not count: the range is that of all indices.
A position out of bounds that is not found is undefined. It loads or changes other memory, and can
stop the process.

`yo_clamp` keeps a position between two others. This repeats the last element at the end:

```c
_Alignas (64) float x[4] = { 1, 2, 3, 4 };

yo_kern_t *f = yo_kernel (c, "left");
yo_val_t a = yo_arg (f, yo_f32, 4);
yo_val_t i = yo_axis (f, 4);
yo_val_t next = yo_add (f, i, yo_num (f, i, 1));

next = yo_clamp (f, next, yo_num (f, i, 0), yo_num (f, i, 3));
yo_store (f, a, yo_load (f, a, next), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 4)))
    puts (yo_lasterr ());

assert (x[0] == 2 && x[1] == 3 && x[2] == 4 && x[3] == 4);
```

## Conditions

`yo_storeif (f, cond, a, v, i)` only stores where the `yo_bool` `cond` is true, and leaves the other
elements as they are:

```c
_Alignas (64) float x[4] = { -1, 2, -3, 4 };

yo_kern_t *f = yo_kernel (c, "positive");
yo_val_t a = yo_arg (f, yo_f32, 4);
yo_val_t i = yo_axis (f, 4);
yo_val_t v = yo_load (f, a, i), zero = yo_num (f, v, 0);

yo_storeif (f, yo_lt (f, v, zero), a, zero, i);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 4)))
    puts (yo_lasterr ());

assert (x[0] == 0 && x[1] == 2 && x[2] == 0 && x[3] == 4);
```

- The condition is a `yo_bool`, and depends only on axes that are in the positions.
- Without positions, `yo_storeif (f, cond, a, v)` stores to all of `a`. Then `cond` is a single
  number, or a tensor with the shape of `a`.
- A position may be out of bounds where the condition is false, if it comes from memory. Nothing is
  stored there then.
- The condition does not make a load safe: `v` is computed for all indices, so its positions have to
  be inside of the bounds for all of them.

To choose between two values, use [`yo_select`](operations.md#choice). To leave out a whole step of
a kernel, use [`yo_if`](loops.md#conditions).

## Updates

If two indices of a store lead to the same element, one of the values stays, and it is undefined
which. An _update_ combines all of them with the element instead:

```c
_Alignas (64) uint8_t group[5] = { 0, 2, 0, 1, 2 };
_Alignas (64) float price[5] = { 1, 2, 3, 4, 5 }, sums[3];

/* sums[group[i]] += price[i]  */
yo_kern_t *f = yo_kernel (c, "groups");
yo_val_t g = yo_arg (f, yo_u8, 5), p = yo_arg (f, yo_f32, 5);
yo_val_t s = yo_arg (f, yo_f32, 3);
yo_val_t i = yo_axis (f, 5);
yo_val_t at = yo_cast (f, yo_load (f, g, i), yo_index);

yo_store (f, s, yo_num (f, s, 0));
yo_update (f, yo_op_add, s, yo_load (f, p, i), at);

if (yo_launch (f, yo_bufwrap (c, group, yo_u8, 5),
               yo_bufwrap (c, price, yo_f32, 5),
               yo_bufwrap (c, sums, yo_f32, 3)))
    puts (yo_lasterr ());

assert (sums[0] == 4 && sums[1] == 4 && sums[2] == 7);
```

- The operation is one of `yo_op_add`, `yo_op_mul`, `yo_op_min`, `yo_op_max`, `yo_op_and`,
  `yo_op_or` and `yo_op_xor`. They do what the same [operation](operations.md) does: integers wrap
  around, and a NaN stays.
- The value and the condition may depend on axes that the positions do not have. Each index counts.
- The elements of `a` that the value itself loads are the old ones, from before the whole update.
- What was in `a` before counts too. Store a 0 first, or for `min` and `max` the greatest or least
  number, to begin anew.
- The order is undefined. So a sum of floats that comes from many indices may round in another way.
- For memory with no dimensions, there are no positions: `yo_update (f, yo_op_add, n, v)`. For other
  memory, there is one for each dimension.
- Floats have no `and`, `or` and `xor`, and `yo_index` has no updates at all. This is the mistake
  `an update does not exist for its type`.
- `yo_updateif (f, op, cond, a, v, i)` only does this where the condition is true. Elsewhere, a
  position from memory may be out of bounds.

If each index has an element of its own, an update is as fast as a load and a store. If not, a
processor does the updates on one thread, or in a copy for each thread if there are many more
updates than elements. A GPU does them all at once, with atomic operations. A
[reduction](values.md#reductions) is faster where it is possible, so do not use an update for a
plain sum.

## Gather and scatter

A _gather_ loads at positions from memory, and a _scatter_ updates at them. Both need a cast to
`yo_index`:

```c
_Alignas (64) float table[3][2] = { { 1, 2 }, { 3, 4 }, { 5, 6 } }, y[4][2];
_Alignas (64) int32_t rows[4] = { 2, 0, 0, 1 };

yo_kern_t *f = yo_kernel (c, "gather");
yo_val_t t = yo_arg (f, yo_f32, 3, 2), n = yo_arg (f, yo_i32, 4);
yo_val_t r = yo_arg (f, yo_f32, 4, 2);
yo_val_t i = yo_axis (f, 4), j = yo_axis (f, 2);
yo_val_t row = yo_cast (f, yo_load (f, n, i), yo_index);

yo_store (f, r, yo_load (f, t, row, j), i, j);

if (yo_launch (f, yo_bufwrap (c, table, yo_f32, 3, 2),
               yo_bufwrap (c, rows, yo_i32, 4),
               yo_bufwrap (c, y, yo_f32, 4, 2)))
    puts (yo_lasterr ());

assert (y[0][0] == 5 && y[1][1] == 2 && y[2][1] == 2 && y[3][0] == 3);
```

The `groups` kernel above is a scatter. The [cookbook](cookbook.md#access-by-an-index) has both for
tables of any size.

## Variables

`yo_var` adds memory to a kernel that lives for one launch. It is loaded from and stored to like an
argument, and its elements are undefined before the first store of each launch. This makes a copy
with a zero at each end:

```c
_Alignas (64) float x[3] = { 1, 2, 3 }, y[3];

yo_kern_t *f = yo_kernel (c, "around");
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
    puts (yo_lasterr ());

assert (y[0] == 2 && y[1] == 4 && y[2] == 2);
```

Most kernels need no variables, as a value can be used any number of times. They are for memory that
changes step by step, mostly in [loops](loops.md).

- Variables come after the arguments, and before all loops and conditions, wherever they are used.
- Only kernels have variables. `yo_var (f, yo_f32)` is a single number.
- The memory is not part of a buffer. All launches of a context share one block for it, which grows
  to what the largest kernel needs. `yo_ktmp` is the number of bytes for a kernel.
- A variable that the compiler does not need takes no memory.

## Several arguments with the same memory

A launch fails if an argument that the kernel stores into shares a byte with another argument. The
error is `the kernel stores into buffer 1, which shares memory with buffer 0`. The compiler relies
on this. It counts for whole buffers, also if the kernel would only use different parts of them.

- To work in place, build the kernel with one argument, and load from and store to it.
- Arguments that are only loaded from may share memory, or be the same buffer.
- Two parts of one buffer without common bytes are fine; see [Slices](buffers.md#slices).
