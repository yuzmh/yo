# Operations and types

## Types

A type is a kind and a number of bits:

| Type                                     | Elements                                             |
| ---------------------------------------- | ---------------------------------------------------- |
| `YO_BOOL`                                | 0 or 1; the same as `YO_U(1)`                        |
| `YO_U8`, `YO_U16`, `YO_U32`, `YO_U64`    | integers without a sign                              |
| `YO_I8`, `YO_I16`, `YO_I32`, `YO_I64`    | integers with a sign, in two's complement            |
| `YO_U(n)`, `YO_I(n)`                     | integers of `n` bits, from 1 to 128                  |
| `YO_F16`, `YO_F32`, `YO_F64`             | floats of IEEE 754                                   |
| `YO_BF16`                                | floats of 16 bits with the exponent of `YO_F32`      |
| `YO_INDEX`                               | axes and positions: 64 bits with a sign              |

`YO_KINDOF(t)` and `YO_BITSOF(t)` take a type apart, and `yo_typeof(v)` is the type of a value.

Both operands of an operation have the same type. YoPi never converts by itself.

## Packed elements

In memory, an integer takes the next power of two of bits. `YO_U(17)` takes 32 bits, and `YO_I(3)`
takes 4. Elements with less than 8 bits are packed, and the first one is in the lowest bits. So one
byte holds two elements of `YO_I(3)`, or eight of `YO_BOOL`:

```c
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_I8, YO_SHAPE(4));
yo_ten *y = yo_arg(k, YO_I(3), YO_SHAPE(4));
yo_store(y, yo_cast(x, YO_I(3)));

yo_buf *in = yo_newbuf(c, YO_I8, YO_SHAPE(4));
yo_buf *out = yo_newbuf(c, YO_I(3), YO_SHAPE(4));
assert(in && out && yo_size(out) == 2);

int8_t from[4] = {1, 2, 3, -4};
uint8_t to[2];
assert(!yo_write(in, from) && !yo_launch(k, in, out) && !yo_read(out, to));
assert(to[0] == 0x21 && to[1] == 0xc3);
```

The arithmetic has the exact width: the largest number of `YO_I(3)` is 3, and adding 1 to it gives
-4. The bits of memory that a type does not use are a copy of the sign after a store, or 0 without
a sign. A read ignores them.

The bytes of larger elements are in the order of the machine.

## Operations

| Functions                                                    | Types    | Result                                            |
| ------------------------------------------------------------ | -------- | ------------------------------------------------- |
| `yo_add`, `yo_sub`, `yo_mul`                                 | all      | integers wrap around                              |
| `yo_div`                                                     | all      | rounds to zero for integers                       |
| `yo_rem`                                                     | all      | has the sign of the first operand                 |
| `yo_min`, `yo_max`                                           | all      | NaN if an operand is NaN                          |
| `yo_neg`, `yo_abs`                                           | all      |                                                   |
| `yo_and`, `yo_or`, `yo_xor`, `yo_not`                        | integers | on each bit                                       |
| `yo_shl`, `yo_shr`                                           | integers | `yo_shr` copies the sign bit of signed integers   |
| `yo_popcnt`                                                  | integers | the number of bits that are 1, in the same type   |
| `yo_sqrt`, `yo_exp`, `yo_log`, `yo_sin`, `yo_cos`, `yo_tanh` | floats   |                                                   |
| `yo_floor`, `yo_ceil`, `yo_round`                            | floats   | `yo_round` takes the even one of two nearest integers |
| `yo_eq`, `yo_ne`, `yo_lt`, `yo_le`, `yo_gt`, `yo_ge`         | all      | `YO_BOOL`                                         |
| `yo_select(c, a, b)`                                         | all      | `a` where `c` is 1, and `b` elsewhere             |

The functions for bits do not take `YO_INDEX`.

These have no defined result:

- a division of integers by zero;
- a shift by the width of the type or more;
- a cast of a float to an integer type that does not have the number;
- a position of type `YO_INDEX` whose computation overflows.

On a GPU, `yo_exp`, `yo_log`, `yo_sin`, `yo_cos` and `yo_tanh` do not work with `YO_F64`. The
compilation fails then.

## Conversions

`yo_cast` keeps the number, and `yo_bits` keeps the bits:

```c
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(100));
yo_ten *z = yo_arg(k, YO_U32, YO_SHAPE(100));

yo_store(y, yo_cast(x, YO_I32));                   /* 1.5 becomes 1.  */
yo_store(z, yo_shr(yo_bits(x, YO_U32), yo_int(z, 23))); /* Sign and exponent.  */
assert(!yo_compile(k));
```

A cast to a smaller integer keeps the low bits. This is also true for `YO_BOOL`: the cast of 2 is
0. To ask whether a number is not zero, write `yo_ne(v, yo_int(v, 0))`.

`yo_bits` needs two types with the same number of bits.

## Numbers

`yo_int(like, v)` and `yo_float(like, v)` are a number in the type of the value `like`. `yo_int`
works with all types, and `yo_float` only with floats.

## Floats

Floats follow IEEE 754, with two exceptions that the compiler may use:

- the order of a [reduction](reductions.md) is not defined;
- a product may be joined with a sum, without rounding in between.
