# Values

A `yo_val_t` is a value of a kernel. It has a type, and is either a tensor with a shape, or a
_scalar_: one number, or one for each index of the axes that it depends on. Operations make new
values from others.

```c
_Alignas (64) uint8_t x[3] = { 0, 51, 255 };
_Alignas (64) float y[3];

/* From 0 to 255, to 0 to 1.  */
yo_kern_t *f = yo_kernel (c, "scale");
yo_val_t a = yo_arg (f, yo_u8, 3), r = yo_arg (f, yo_f32, 3);
yo_val_t i = yo_axis (f, 3);
yo_val_t v = yo_cast (f, yo_load (f, a, i), yo_f32);

yo_store (f, r, yo_div (f, v, yo_num (f, v, 255)), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_u8, 3), yo_bufwrap (c, y, yo_f32, 3)))
    puts (yo_lasterr ());

assert (y[0] == 0 && y[1] == 0.2f && y[2] == 1);
```

## What a value is

A `yo_val_t` is a `struct` with the number `id`, and is passed around like a number. It stands for
what the kernel will compute, so no element can be seen while the kernel is built.

- It belongs to the kernel or function that made it, and lives as long. Nothing has to free it.
- The id 0 stands for a mistake. All functions take such a value, and give another one. So only
  `yo_compile` or `yo_launch` has to be checked; see [Errors](errors.md).
- A value never changes, and can be used any number of times. The compiler computes it where that is
  the fastest: once, or again for each use. A value that nobody uses costs nothing.
- An argument and a variable are different: they stand for memory, and so for what is in it at the
  place where they are used. More in [Before and after a store](memory.md#before-and-after-a-store).
- A value from inside of a loop or a condition cannot be used after its end.

## Types

| Types                                   | Elements                                  |
| --------------------------------------- | ----------------------------------------- |
| `yo_i8`, `yo_i16`, `yo_i32`, `yo_i64`   | integers with a sign                      |
| `yo_u8`, `yo_u16`, `yo_u32`, `yo_u64`   | integers without a sign                   |
| `yo_sint (bits)`, `yo_uint (bits)`      | integers of any width from 1 to 128 bits  |
| `yo_bool`                               | 0 or 1, the same as `yo_uint (1)`         |
| `yo_f16`, `yo_bf16`, `yo_f32`, `yo_f64` | floats                                    |
| `yo_index`                              | positions, see [Memory access](memory.md) |

Types never change by themselves: both operands of an operation have one type, and different ones
are the mistake `two operands have different types; cast one of them`. `yo_cast (f, v, type)`
converts a number, and `yo_bitcast (f, v, type)` keeps its bits. More in [Types and
conversions](types.md), also about larger and smaller floats.

## Ask about a value

| Function                       | Answer                                                        |
| ------------------------------ | ------------------------------------------------------------- |
| `yo_typeof (f, v)`             | the type, or 0 for a mistake                                  |
| `yo_rank (f, v)`               | the number of dimensions, 0 for a scalar, or -1 for a mistake |
| `yo_dim (f, v, i)`             | the length of dimension `i`, or -1 if there is none           |
| `yo_axesof (f, v, most, axes)` | how many axes `v` depends on, or -1 for a mistake             |

`yo_axesof` also writes the axes to the array `axes`, but at most `most` of them. They come in the
order in which `yo_axis` made them, whatever `v` does with them. If there are more than `most`, the
number still counts all. A tensor and a number depend on none. A reduction takes its axes away.

These functions work before and after the kernel is compiled. They do not check that `v` belongs to
`f`. The length may be a [dynamic](sizes.md) one, which `yo_isdyn` tells.

With `yo_axesof`, a function of the program can sum over all axes of a value but one:

```c
_Alignas (64) float x[2][3] = { { 1, 2, 3 }, { 4, 5, 6 } }, y[3];

yo_kern_t *f = yo_kernel (c, "others");
yo_val_t a = yo_arg (f, yo_f32, 2, 3), r = yo_arg (f, yo_f32, 3);
yo_val_t i = yo_axis (f, 2), j = yo_axis (f, 3);
yo_val_t v = yo_load (f, a, i, j), axes[8], others[8];
int count = yo_axesof (f, v, 8, axes), rest = 0;

for (int k = 0; k < count; k++)
    if (axes[k].id != j.id)
        others[rest++] = axes[k];

yo_store (f, r, yo_reducev (f, yo_op_add, v, rest, others), j);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2, 3),
               yo_bufwrap (c, y, yo_f32, 3)))
    puts (yo_lasterr ());

assert (count == 2 && rest == 1);
assert (y[0] == 5 && y[1] == 7 && y[2] == 9);
```

## Numbers

| Function                    | Value                                              |
| --------------------------- | -------------------------------------------------- |
| `yo_num (f, v, 0.5)`        | the number, with the type of the value `v`         |
| `yo_int (f, yo_u8, 3)`      | a whole number of a type                           |
| `yo_real (f, yo_f32, 0.5)`  | a number of a type of floats                       |
| `yo_data (f, p, yo_f32, 3)` | a tensor whose elements are a copy of those at `p` |

- `yo_num` only takes the type of `v`. The result is a single number, also if `v` is a tensor.
- A number that does not fit into a type of integers keeps its lowest bits: 300 is 44 as `yo_u8`,
  and -1 is the largest number of a type without a sign.
- A fraction, a NaN or an infinity for a type of integers is the mistake
  `a number with a fraction needs a type of floats`. The same holds for `yo_num` with a whole number
  from 2^63 on, and for `yo_real` with a type of integers.
- For floats, the number is rounded to the nearest one of the type.
- `yo_num` takes a `double`, which has all whole numbers up to 2^53. Use `yo_int` for larger ones.
- Numbers of more than 64 bits come from `yo_data`, or from `yo_int` with a shift.

`yo_data` is for tables that are known when the kernel is built. The elements lie as in a buffer,
also those that are [packed](types.md#elements-in-memory). They are copied during the call, and
become a part of the compiled kernel. So a large table is better as an argument. All lengths are
known ones, and a pointer that is `NULL` is a mistake.

```c
const float third[3] = { 0.25f, 0.5f, 0.25f };
_Alignas (64) float x[5] = { 0, 4, 8, 4, 0 }, y[3];

yo_kern_t *f = yo_kernel (c, "smooth");
yo_val_t a = yo_arg (f, yo_f32, 5), r = yo_arg (f, yo_f32, 3);
yo_val_t weights = yo_data (f, third, yo_f32, 3);
yo_val_t i = yo_axis (f, 3), k = yo_axis (f, 3);
yo_val_t near = yo_load (f, a, yo_add (f, i, k));
yo_val_t term = yo_mul (f, near, yo_load (f, weights, k));

yo_store (f, r, yo_sum (f, term, k), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 5), yo_bufwrap (c, y, yo_f32, 3)))
    puts (yo_lasterr ());

assert (y[0] == 4 && y[1] == 6 && y[2] == 4);
```

## Operations

Each operation is a function, such as `yo_add (f, a, b)` and `yo_exp (f, a)`:

| Operations                                                                 | Types                          |
| -------------------------------------------------------------------------- | ------------------------------ |
| `add`, `sub`, `mul`, `neg`, `abs`, `min`, `max`                            | integers, floats and positions |
| `div`, `rem`, `floordiv`, `mod`                                            | integers, floats and positions |
| `eq`, `ne`, `lt`, `le`, `gt`, `ge`                                         | integers, floats and positions |
| `and`, `or`, `xor`, `not`, `shl`, `shr`, `mulhi`, `popcount`, `clz`, `ctz` | integers                       |
| `floor`, `ceil`, `round`, `trunc`                                          | floats                         |
| `sqrt`, `exp`, `log`, `sin`, `tanh`, `pow` and others                      | floats                         |

A few more take three values:

- `yo_select (f, cond, a, b)` is `a` where the `yo_bool` `cond` is true, and `b` elsewhere.
- `yo_clamp (f, v, low, high)` is `v`, but at least `low` and at most `high`.
- `yo_fma (f, a, b, c)` is `a * b + c` for floats, rounded once.

Integers wrap around if a result is too large. [Operations](operations.md) tells the exact result of
each one, also for negative numbers, NaN and zero.

## Shapes

Operations also take whole tensors, and compute each element. Both operands have the same shape, or
one of them is a single number, which goes with every element:

```c
_Alignas (64) float x[2][2] = { { 1, 2 }, { 3, 4 } };
_Alignas (64) float y[2][2] = { { 3, 4 }, { 5, 0 } };

yo_kern_t *f = yo_kernel (c, "mean");
yo_val_t a = yo_arg (f, yo_f32, 2, 2), b = yo_arg (f, yo_f32, 2, 2);
yo_val_t sum = yo_add (f, a, b);

yo_store (f, b, yo_mul (f, sum, yo_num (f, sum, 0.5)));

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2, 2),
               yo_bufwrap (c, y, yo_f32, 2, 2)))
    puts (yo_lasterr ());

assert (y[0][0] == 2 && y[0][1] == 3 && y[1][0] == 4 && y[1][1] == 2);
```

There is no other broadcasting: `two tensors have different shapes` is the mistake, also for a
length of 1. For different shapes, axes say which elements belong together, as in [the first
kernel](kernels.md). A scalar that depends on axes cannot be used with a tensor: load an element of
the tensor instead.

The result of such an operation is a tensor, which can be loaded from at any position. It is the
same as a [bound tensor](#bound-tensors) of the elements.

## Reductions

A _reduction_ combines a value over all indices of some axes, and takes these axes away:

```c
_Alignas (64) float x[2][3] = { { 1, 5, 2 }, { 4, 3, 6 } }, most[2], total[1];

yo_kern_t *f = yo_kernel (c, "reduce");
yo_val_t a = yo_arg (f, yo_f32, 2, 3);
yo_val_t m = yo_arg (f, yo_f32, 2), t = yo_arg (f, yo_f32);
yo_val_t i = yo_axis (f, 2), j = yo_axis (f, 3);
yo_val_t v = yo_load (f, a, i, j);

yo_store (f, m, yo_maxof (f, v, j), i); /* One for each row.  */
yo_store (f, t, yo_sum (f, v, i, j));   /* One for all.  */

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2, 3),
               yo_bufwrap (c, most, yo_f32, 2), yo_bufwrap (c, total, yo_f32)))
    puts (yo_lasterr ());

assert (most[0] == 5 && most[1] == 6 && total[0] == 21);
```

| Reduction                        | Result                                         |
| -------------------------------- | ---------------------------------------------- |
| `yo_sum`, `yo_prod`              | the sum, the product                           |
| `yo_minof`, `yo_maxof`           | the least and the greatest value               |
| `yo_allof`, `yo_anyof`           | the bits that are set in all values, or in any |
| `yo_reduce (f, yo_op_xor, v, i)` | the same with an operation up to `yo_op_xor`   |

- The value is a scalar. To reduce a tensor, load its element at the axes.
- The result is a value like others, and can be a part of a larger computation. It still depends on
  the axes that were not named, and has the type of `v`. Cast small integers to a wider type before
  a sum, since sums wrap around: eight ones of `yo_uint (3)` give 0.
- Each axis is named once. A position that is no axis, such as `i + 1`, is a mistake.
- If `v` does not depend on a named axis, it still counts for each index: the sum of 2 over an axis
  of length 5 is 10. Without axes, the result is `v`.
- `and`, `or` and `xor` do not work on floats, and nothing works on `yo_index`: cast positions to
  `yo_i64` before.

The order is undefined, and values are combined in groups. This changes nothing for integers, and
for `min` and `max`. For floats:

- a sum or a product can differ a little between devices, numbers of threads and lengths;
- a sum may be infinite in one order and not in another one, if it comes close to the largest
  number;
- one NaN makes the result NaN, for all four operations;
- a sum of nothing but -0 is 0.

## Bound tensors

`yo_bind (f, v, i, j)` is the opposite of `yo_load`: the tensor whose element at `i, j` is `v`. It
names a result in between, to load it at other positions:

```c
_Alignas (64) float x[3] = { 1, 2, 3 }, y[2];

yo_kern_t *f = yo_kernel (c, "squares");
yo_val_t a = yo_arg (f, yo_f32, 3), r = yo_arg (f, yo_f32, 2);
yo_val_t i = yo_axis (f, 3), j = yo_axis (f, 2);
yo_val_t v = yo_load (f, a, i);
yo_val_t squares = yo_bind (f, yo_mul (f, v, v), i);
yo_val_t next = yo_load (f, squares, yo_add (f, j, yo_num (f, j, 1)));

yo_store (f, r, yo_add (f, yo_load (f, squares, j), next), j);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 3), yo_bufwrap (c, y, yo_f32, 2)))
    puts (yo_lasterr ());

assert (y[0] == 5 && y[1] == 13);
```

- It names all axes that `v` depends on, each of them once. An axis that `v` does not depend on
  makes a dimension of equal elements. Without axes, the result is a tensor with no dimensions.
- The order of the axes is that of the dimensions: `yo_bind (f, v, j, i)` is transposed.
- The result cannot be stored to. Use a [variable](memory.md#variables) for that.
- A bound tensor is not always in memory: the compiler stores its elements, or computes them where
  they are used. `yo_ktmp` tells how much a launch stores.
