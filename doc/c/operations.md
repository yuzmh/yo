# Operations

An _operation_ computes a new value from one, two or three others. Each one is a function whose
first argument is the kernel, such as `yo_add (f, a, b)`. This page tells the exact result of each.

```c
_Alignas (64) int32_t x[4] = { -7, 7, -7, 7 }, y[4] = { 2, 2, -2, -2 };
_Alignas (64) int32_t zero[4], down[4];

yo_kern_t *f = yo_kernel (c, "divide");
yo_val_t a = yo_arg (f, yo_i32, 4), b = yo_arg (f, yo_i32, 4);
yo_val_t q = yo_arg (f, yo_i32, 4), r = yo_arg (f, yo_i32, 4);

yo_store (f, q, yo_div (f, a, b));
yo_store (f, r, yo_floordiv (f, a, b));

if (yo_launch (f, yo_bufwrap (c, x, yo_i32, 4), yo_bufwrap (c, y, yo_i32, 4),
               yo_bufwrap (c, zero, yo_i32, 4),
               yo_bufwrap (c, down, yo_i32, 4)))
    puts (yo_lasterr ());

assert (zero[0] == -3 && zero[1] == 3 && zero[2] == 3 && zero[3] == -3);
assert (down[0] == -4 && down[1] == 3 && down[2] == 3 && down[3] == -4);
```

## Rules for operands

- All operands have the same type, apart from the condition of `yo_select`. Nothing is converted.
- The result has the type of the operands. Comparisons, `yo_isnan`, `yo_isinf` and `yo_isfinite`
  give a `yo_bool`.
- Two tensors have the same shape, and the result has it too. A length of 1 does not count for all
  others.
- A single number goes with a tensor, and counts for each element. An argument with one element and
  no dimensions is such a number.
- A scalar that depends on axes does not go with a tensor. Load an element of the tensor instead.
- A mistake is found at once, and gives a value with the id 0. More in [Errors](errors.md).

## Arithmetic

For integers of any width, for floats, and for `yo_index`:

| Operation          | Result                                                                     |
| ------------------ | -------------------------------------------------------------------------- |
| `yo_add`, `yo_sub` | the sum, the difference                                                    |
| `yo_mul`           | the product                                                                |
| `yo_neg (f, a)`    | `a` with the other sign; integers as `0 - a`                               |
| `yo_abs (f, a)`    | `a` without its sign; integers without a sign stay as they are             |
| `yo_min`, `yo_max` | the smaller one, the greater one                                           |
| `yo_clamp`         | `yo_min (f, yo_max (f, v, low), high)`, so `high` if `low` is above `high` |

- **Integers wrap around**: a result has the lowest bits of the exact one, with and without a sign.
  So `yo_neg` and `yo_abs` of the lowest number, such as -128 of `yo_i8`, are that number itself.
- Positions that leave the range of 64 bits are undefined.
- `yo_add` of two `yo_bool` is `yo_xor`, since `1 + 1` wraps to 0.
- **Floats** round to the nearest number, and of two to the one with an even fraction.
- `yo_min` and `yo_max` are NaN if one operand is, and take -0 as smaller than 0. The functions
  `fmin` and `fmax` of C differ in both.
- `yo_neg` and `yo_abs` only change the sign bit, also of a NaN and of zero.

## Division

| Operation               | Integers and positions                          | Floats                           |
| ----------------------- | ----------------------------------------------- | -------------------------------- |
| `yo_div (f, a, b)`      | the quotient, rounded to zero                   | the quotient                     |
| `yo_rem (f, a, b)`      | the rest of `yo_div`, with the sign of `a`      | the exact rest, as `fmod` of C   |
| `yo_floordiv (f, a, b)` | the quotient, rounded down                      | `yo_floor (f, yo_div (f, a, b))` |
| `yo_mod (f, a, b)`      | the rest of `yo_floordiv`, with the sign of `b` | the rest, with the sign of `b`   |

| `a`, `b` | `div` | `rem` | `floordiv` | `mod` |
| -------- | ----- | ----- | ---------- | ----- |
| 7, 2     | 3     | 1     | 3          | 1     |
| -7, 2    | -3    | -1    | -4         | 1     |
| 7, -2    | -3    | 1     | -4         | -1    |
| -7, -2   | 3     | -1    | 3          | -1    |

- An integer division by 0 is undefined, and can stop the process. So is the lowest number divided
  by -1. This holds for all four operations, and also for elements that `yo_select` does not take:
  to skip a division, choose another divisor.
- For floats, `x / 0` is infinite and `0 / 0` is NaN. The rest of a division by 0 or of an infinite
  number is NaN.
- `yo_floordiv` of floats takes the floor of the rounded quotient. So `1` by `0.1f` is 10, while
  `yo_mod` gives almost `0.1f`.
- A rest of 0 has the sign of `a`, also from `yo_mod`.
- `yo_mod` of a finite number by an infinite one with the other sign is infinite.
- `yo_floordiv` and `yo_mod` are as fast as `yo_div` and `yo_rem` if no operand can be negative: for
  integers without a sign, and for positions that are made of axes, lengths, numbers of iterations
  and constants from 0 on by `add`, `mul`, `min`, `max`, `div`, `rem` and `select`. By a constant
  power of two, they are a shift and an `and`. Otherwise they need a comparison more.

`yo_mod` keeps a position in a ring, also one that is negative before:

```c
_Alignas (64) int32_t x[4] = { 1, 2, 3, 4 };

/* Turn the array by one: x[i] = x[(i - 1) mod 4].  */
yo_kern_t *f = yo_kernel (c, "turn");
yo_val_t a = yo_arg (f, yo_i32, 4), i = yo_axis (f, 4);
yo_val_t before = yo_sub (f, i, yo_num (f, i, 1));

yo_store (f, a, yo_load (f, a, yo_mod (f, before, yo_num (f, i, 4))), i);

if (yo_launch (f, yo_bufwrap (c, x, yo_i32, 4)))
    puts (yo_lasterr ());

assert (x[0] == 4 && x[1] == 1 && x[2] == 2 && x[3] == 3);
```

## Comparisons

`yo_eq`, `yo_ne`, `yo_lt`, `yo_le`, `yo_gt` and `yo_ge` compare integers, floats and positions, and
give a `yo_bool`.

- With a NaN, only `yo_ne` is true. So `yo_ne (f, v, v)` is true for NaN alone.
- 0 and -0 are equal.
- `yo_gt (f, a, b)` is `yo_lt (f, b, a)`, and `yo_ge (f, a, b)` is `yo_le (f, b, a)`. For a NaN,
  `yo_not (f, yo_lt (f, a, b))` is true, and `yo_ge (f, a, b)` is not.

## Choice

`yo_select (f, cond, a, b)` is `a` where the `yo_bool` `cond` is true, and `b` elsewhere. It works
for all types that a kernel can load, also for small floats. `cond` may be a single number or a
tensor, like `a` and `b`. Both sides are computed for all elements, so a load on the side that is
not chosen has to be inside of its tensor too.

## Bits

For all integers, but not for `yo_index` and floats:

| Operation                   | Result                                                                        |
| --------------------------- | ----------------------------------------------------------------------------- |
| `yo_and`, `yo_or`, `yo_xor` | bit by bit; for `yo_bool`, the logic of conditions                            |
| `yo_not (f, a)`             | all bits turned; for `yo_bool`, 1 becomes 0                                   |
| `yo_shl (f, a, b)`          | the bits moved up by `b`, with zeros from below                               |
| `yo_shr (f, a, b)`          | the bits moved down by `b`, with the sign from above, or zeros without a sign |
| `yo_mulhi (f, a, b)`        | the upper half of the product, which has twice the width                      |
| `yo_popcount (f, a)`        | how many bits are 1                                                           |
| `yo_clz (f, a)`             | how many zeros are above the highest 1; the width if `a` is 0                 |
| `yo_ctz (f, a)`             | how many zeros are below the lowest 1; the width if `a` is 0                  |

- `b` of a shift has the type of `a`, and is from 0 to below the width. Others are undefined.
- `yo_shr` of a negative number rounds down: -7 by 1 is -4.
- The results of `yo_popcount`, `yo_clz` and `yo_ctz` have the type of `a`. In a type with few bits
  they wrap around too: `yo_popcount` of `yo_uint (2)` has room for 3, but `yo_sint (2)` has not.
- To add up counts, cast them to a wider type first.

## Rounding

For floats, with a float as the result:

| Operation  | 2.5 | -2.5 | -0.2 | Result                                                |
| ---------- | --- | ---- | ---- | ----------------------------------------------------- |
| `yo_floor` | 2   | -3   | -1   | the next whole number below                           |
| `yo_ceil`  | 3   | -2   | -0   | the next whole number above                           |
| `yo_trunc` | 2   | -2   | -0   | the next whole number towards zero                    |
| `yo_round` | 2   | -2   | -0   | the nearest whole number, and the even one for a half |

NaN, infinities and whole numbers stay as they are. The `round` of C moves halves away from zero;
`yo_round` is its `rint`.

## Functions of floats

| Operation                             | Result                                                           |
| ------------------------------------- | ---------------------------------------------------------------- |
| `yo_sqrt`                             | the root, rounded correctly on processors; -0 for -0             |
| `yo_rsqrt`                            | `1 / sqrt (a)`: infinite for 0, 0 for infinity                   |
| `yo_cbrt`                             | the cube root, also of negative numbers                          |
| `yo_exp`, `yo_exp2`                   | e and 2 to the power `a`                                         |
| `yo_expm1`                            | `exp (a) - 1`, exact for small `a`                               |
| `yo_log`, `yo_log2`, `yo_log10`       | the logarithms: -infinity for 0                                  |
| `yo_log1p`                            | `log (1 + a)`, exact for small `a`: -infinity for -1             |
| `yo_sin`, `yo_cos`, `yo_tan`          | of an angle in radians                                           |
| `yo_asin`, `yo_acos`, `yo_atan`       | the angle; the first two from -1 to 1                            |
| `yo_atan2 (f, y, x)`                  | the angle of the point `x, y`, from -pi to pi                    |
| `yo_sinh`, `yo_cosh`, `yo_tanh`       | the hyperbolic functions                                         |
| `yo_asinh`, `yo_acosh`, `yo_atanh`    | their inverses; `acosh` from 1 on, `atanh` from -1 to 1          |
| `yo_erf`, `yo_erfc`                   | the error function, and `1 - erf (a)`, exact for large `a`       |
| `yo_pow (f, a, b)`                    | `a` to the power `b`: 1 if `b` is 0 or `a` is 1, also with a NaN |
| `yo_copysign (f, a, b)`               | `a` with the sign bit of `b`, also for NaN                       |
| `yo_fma (f, a, b, c)`                 | `a * b + c`, rounded once                                        |
| `yo_isnan`, `yo_isinf`, `yo_isfinite` | a `yo_bool`; an infinity of both signs is infinite               |

- They only take floats. For an integer, cast it before.
- Outside of its domain, a function gives NaN: `yo_sqrt` and `yo_log` of negative numbers, `yo_asin`
  above 1, `yo_pow` of a negative number to a power that is not whole. This is no error.
- A NaN gives a NaN, apart from the cases of `yo_pow` in the table. Which bits a NaN has is
  undefined.
- What Yo computes in place has errors below 5 units in the last place. These are all functions on
  GPUs, and most of `yo_f32` on processors. There, the logarithms, `yo_sin`, `yo_cos`, `yo_tan`,
  `yo_pow` and some others come from the C library, and so do all functions of `yo_f64`.
- `yo_rem` is exact, for numbers of any size.
- Floats with 16 bits are computed as `yo_f32`, and then rounded.
- `yo_sin`, `yo_cos` and `yo_tan` are right for angles of any size.
- A GPU has no functions for `yo_f64`; see [Supported types](devices.md#supported-types).

## Rounded once

The compiler may join a product and a sum of floats to one operation, which rounds only the result.
This is a _contraction_. It is faster and more exact, but `a * b - c` need not be 0 if `c` is the
rounded `a * b`. There is no setting that turns this off.

- `yo_fma` always rounds once.
- Nothing else changes: sums and products keep the order in which the kernel has them, a division
  stays a division, and NaN, infinities, -0 and very small numbers count.
- Only [reductions](values.md#reductions) have an open order.

## Operations as numbers

`yo_unary (f, op, a)` and `yo_binary (f, op, a, b)` take the operation as a number, `yo_op_exp` or
`yo_op_add`. All functions above with one or two operands are short for these. `yo_unops (x)` and
`yo_binops (x)` expand the macro `x` for each name, to make tables of them:

```c
#define NAME(name) #name,
static const char *const unary[] = { yo_unops (NAME) };
static const char *const binary[] = { yo_binops (NAME) };

assert (!strcmp (unary[yo_op_sqrt], "sqrt"));
assert (!strcmp (binary[yo_op_xor], "xor"));
```

- The numbers of `yo_op_add` to `yo_op_xor` are the first seven. They are the ones that
  [reductions](values.md#reductions) and [updates](memory.md#updates) take.
- `yo_gt`, `yo_ge`, `yo_clamp`, `yo_select`, `yo_fma`, `yo_cast` and `yo_bitcast` have no number.
- A number that is no operation is the mistake `there is no unary operation 99`.
- The numbers may change in other versions, so do not save them.
