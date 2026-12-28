# Values

A `yo_val_t` is a value of a kernel. It has a type, and is either a tensor with a shape, or a
_scalar_: one number, or one for each index of the axes that it depends on. Operations make new
values from others.

```c
_Alignas (64) uint8_t x[3] = { 0, 51, 255 };
_Alignas (64) float y[3];

/* From 0 to 255, to 0 to 1.  */
yo_fn_t *f = yo_kernel (c, "scale");
yo_val_t a = yo_arg (f, yo_u8, 3), r = yo_arg (f, yo_f32, 3);
yo_val_t i = yo_axis (f, 3);
yo_val_t v = yo_cast (f, yo_load (f, a, i), yo_f32);

yo_store (f, r, yo_div (f, v, yo_num (f, v, 255)), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_u8, 3), yo_bufwrap (c, y, yo_f32, 3)))
    puts (yo_error ());

assert (y[0] == 0 && y[1] == 0.2f && y[2] == 1);
```

## Types

| Types                                       | Elements                                          |
| ------------------------------------------- | ------------------------------------------------- |
| `yo_i8`, `yo_i16`, `yo_i32`, `yo_i64`       | integers with a sign                              |
| `yo_u8`, `yo_u16`, `yo_u32`, `yo_u64`       | integers without a sign                           |
| `yo_sint (bits)`, `yo_uint (bits)`          | integers of any width from 1 to 128 bits          |
| `yo_bool`                                   | 0 or 1, the same as `yo_uint (1)`                 |
| `yo_f16`, `yo_bf16`, `yo_f32`, `yo_f64`     | floats                                            |
| `yo_index`                                  | positions, see [Memory access](memory.md)         |

There are also larger floats, and floats of 4 to 8 bits; see the
[reference](reference.md#types-of-elements). A device computes only with the types that it has
instructions for, which `yo_supports` tells. Buffers can have all types. More in [Supported
types](devices.md#supported-types).

Types never change by themselves. Both operands of an operation have one type, and the result has it
too, apart from comparisons, which give a `yo_bool`. Different types are an error.

## Numbers

| Function                  | Value                                                          |
| ------------------------- | -------------------------------------------------------------- |
| `yo_num (f, v, 0.5)`      | the number, with the type of the value `v`                     |
| `yo_int (f, yo_u8, 3)`    | a whole number of a type                                       |
| `yo_real (f, yo_f32, 0.5)` | a number of a type of floats                                  |
| `yo_data (f, p, yo_f32, 3)` | a tensor whose elements are a copy of those at `p`           |

A number with a fraction needs a type of floats. `yo_num` takes a `double`, which has all whole
numbers up to 2^53. Use `yo_int` for larger ones.

`yo_data` is for tables that are known when the kernel is built:

```c
const float third[3] = { 0.25f, 0.5f, 0.25f };
_Alignas (64) float x[5] = { 0, 4, 8, 4, 0 }, y[3];

yo_fn_t *f = yo_kernel (c, "smooth");
yo_val_t a = yo_arg (f, yo_f32, 5), r = yo_arg (f, yo_f32, 3);
yo_val_t weights = yo_data (f, third, yo_f32, 3);
yo_val_t i = yo_axis (f, 3), k = yo_axis (f, 3);
yo_val_t near = yo_load (f, a, yo_add (f, i, k));
yo_val_t term = yo_mul (f, near, yo_load (f, weights, k));

yo_store (f, r, yo_sum (f, term, k), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 5), yo_bufwrap (c, y, yo_f32, 3)))
    puts (yo_error ());

assert (y[0] == 4 && y[1] == 6 && y[2] == 4);
```

## Operations

Each operation is a function, such as `yo_add (f, a, b)` and `yo_exp (f, a)`:

| Operations                                                                 | Types                |
| -------------------------------------------------------------------------- | -------------------- |
| `add`, `sub`, `mul`, `div`, `rem`, `neg`, `abs`, `min`, `max`              | integers and floats  |
| `eq`, `ne`, `lt`, `le`, `gt`, `ge`                                         | integers and floats  |
| `and`, `or`, `xor`, `not`, `shl`, `shr`, `mulhi`, `popcount`, `clz`, `ctz` | integers             |
| `floor`, `ceil`, `round`, `trunc`                                          | floats               |
| `sqrt`, `exp`, `log`, `sin`, `tanh`, `pow` and others                      | floats               |

The [reference](reference.md#operations) has all of them, with what they do at the edges. A few more
take three values:

- `yo_select (f, cond, a, b)` is `a` where the `yo_bool` `cond` is true, and `b` elsewhere.
- `yo_clamp (f, v, low, high)` is `v`, but at least `low` and at most `high`.
- `yo_fma (f, a, b, c)` is `a * b + c` for floats, rounded once.

Integers wrap around if a result is too large.

## Shapes

Operations also take whole tensors, and compute each element. Both operands have the same shape, or
one of them is a single number, which goes with every element:

```c
_Alignas (64) float x[2][2] = { { 1, 2 }, { 3, 4 } };
_Alignas (64) float y[2][2] = { { 3, 4 }, { 5, 0 } };

yo_fn_t *f = yo_kernel (c, "mean");
yo_val_t a = yo_arg (f, yo_f32, 2, 2), b = yo_arg (f, yo_f32, 2, 2);
yo_val_t sum = yo_add (f, a, b);

yo_store (f, b, yo_mul (f, sum, yo_num (f, sum, 0.5)));

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2, 2),
               yo_bufwrap (c, y, yo_f32, 2, 2)))
    puts (yo_error ());

assert (y[0][0] == 2 && y[0][1] == 3 && y[1][0] == 4 && y[1][1] == 2);
```

There is no other broadcasting. For different shapes, axes say which elements belong together, as in
[the first kernel](kernels.md). A scalar that depends on axes cannot be used with a tensor: load an
element of the tensor instead.

`yo_typeof`, `yo_rank` and `yo_dim` tell the type and the shape of a value.

## Casts

`yo_cast (f, v, type)` converts a number:

- An integer that becomes smaller keeps its lowest bits. So a cast to `yo_bool` takes the lowest
  bit; compare with 0 to test a number.
- A float becomes an integer by rounding to zero. The result is undefined if it does not fit.
- An integer becomes the closest float.

`yo_bitcast (f, v, type)` keeps the bits, and gives them another type of the same width:

```c
_Alignas (64) float x[2] = { 1, -2.75f };
_Alignas (64) uint32_t bits[2];
_Alignas (64) int32_t whole[2];

yo_fn_t *f = yo_kernel (c, "casts");
yo_val_t a = yo_arg (f, yo_f32, 2);
yo_val_t b = yo_arg (f, yo_u32, 2), w = yo_arg (f, yo_i32, 2);

yo_store (f, b, yo_bitcast (f, a, yo_u32));
yo_store (f, w, yo_cast (f, a, yo_i32));

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2), yo_bufwrap (c, bits, yo_u32, 2),
               yo_bufwrap (c, whole, yo_i32, 2)))
    puts (yo_error ());

assert (bits[0] == 0x3f800000 && whole[0] == 1 && whole[1] == -2);
```

## Reductions

A _reduction_ combines a value over all indices of some axes, and takes these axes away:

```c
_Alignas (64) float x[2][3] = { { 1, 5, 2 }, { 4, 3, 6 } }, most[2], total[1];

yo_fn_t *f = yo_kernel (c, "reduce");
yo_val_t a = yo_arg (f, yo_f32, 2, 3);
yo_val_t m = yo_arg (f, yo_f32, 2), t = yo_arg (f, yo_f32);
yo_val_t i = yo_axis (f, 2), j = yo_axis (f, 3);
yo_val_t v = yo_load (f, a, i, j);

yo_store (f, m, yo_maxof (f, v, j), i); /* One for each row.  */
yo_store (f, t, yo_sum (f, v, i, j));   /* One for all.  */

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2, 3),
               yo_bufwrap (c, most, yo_f32, 2), yo_bufwrap (c, total, yo_f32)))
    puts (yo_error ());

assert (most[0] == 5 && most[1] == 6 && total[0] == 21);
```

| Reduction                            | Result                                                |
| ------------------------------------ | ----------------------------------------------------- |
| `yo_sum`, `yo_prod`                  | the sum, the product                                  |
| `yo_minof`, `yo_maxof`               | the least and the greatest value                      |
| `yo_allof`, `yo_anyof`               | the bits that are set in all values, or in any        |
| `yo_reduce (f, yo_op_xor, v, i)`     | the same with an operation up to `yo_op_xor`          |

- The result is a value like others, and can be a part of a larger computation. It still depends on
  the axes that were not named.
- The order is undefined, so a sum of floats can differ a little between devices and numbers of
  threads.
- The type stays the same. Cast small integers to a wider type before a sum.
- Positions cannot be reduced. Cast them to an integer first.

## Bound tensors

`yo_bind (f, v, i, j)` is the opposite of `yo_load`: the tensor whose element at `i, j` is `v`. It
names a result in between, to load it at other positions:

```c
_Alignas (64) float x[3] = { 1, 2, 3 }, y[2];

yo_fn_t *f = yo_kernel (c, "squares");
yo_val_t a = yo_arg (f, yo_f32, 3), r = yo_arg (f, yo_f32, 2);
yo_val_t i = yo_axis (f, 3), j = yo_axis (f, 2);
yo_val_t v = yo_load (f, a, i);
yo_val_t squares = yo_bind (f, yo_mul (f, v, v), i);
yo_val_t next = yo_load (f, squares, yo_add (f, j, yo_num (f, j, 1)));

yo_store (f, r, yo_add (f, yo_load (f, squares, j), next), j);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 3), yo_bufwrap (c, y, yo_f32, 2)))
    puts (yo_error ());

assert (y[0] == 5 && y[1] == 13);
```

It names all axes that `v` depends on. A bound tensor is not always in memory: the compiler stores
its elements, or computes them where they are used.
