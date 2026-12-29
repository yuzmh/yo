# Types and conversions

The _type_ of an element says how many bits it has, and which number they mean. A `yo_type_t` is a
number of 32 bits: the upper 8 are the _kind_, and the lower 24 the _width_ in bits.

```c
_Alignas (64) float x[4] = { 1.9f, -1.9f, 2, 200 };
_Alignas (64) int8_t y[4];
char name[16];

yo_kern_t *f = yo_kernel (c, "round");
yo_val_t a = yo_arg (f, yo_f32, 4), r = yo_arg (f, yo_i8, 4);
yo_val_t low = yo_num (f, a, -128), high = yo_num (f, a, 127);

yo_store (f, r, yo_cast (f, yo_clamp (f, a, low, high), yo_i8));

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 4), yo_bufwrap (c, y, yo_i8, 4)))
    puts (yo_lasterr ());

assert (y[0] == 1 && y[1] == -1 && y[2] == 2 && y[3] == 127);
assert (yo_width (yo_i8) == 8 && !strcmp (yo_typename (yo_i8, name), "i8"));
```

## Integers

| Type                                  | Numbers                                               |
| ------------------------------------- | ----------------------------------------------------- |
| `yo_uint (n)`                         | 0 to 2^n - 1, for `n` from 1 to 128                   |
| `yo_sint (n)`                         | -2^(n-1) to 2^(n-1) - 1, for `n` from 1 to 128        |
| `yo_u8`, `yo_u16`, `yo_u32`, `yo_u64` | the same as `yo_uint (8)` and so on                   |
| `yo_i8`, `yo_i16`, `yo_i32`, `yo_i64` | the same as `yo_sint (8)` and so on                   |
| `yo_bool`                             | 0 and 1; it is `yo_uint (1)`                          |
| `yo_index`                            | positions: 64 bits with a sign, but a type of its own |

- `yo_sint (1)` has the numbers 0 and -1. It is not `yo_bool`.
- Results of any width wrap around at exactly this width, also those like `yo_uint (7)`.
- `yo_index` is no integer for the operations on bits: `and`, `or`, `xor`, `not`, `shl`, `shr`,
  `mulhi`, `popcount`, `clz` and `ctz` do not take it, and neither do reductions, updates and
  `yo_bitcast`. Arithmetic, `min`, `max`, `yo_select` and comparisons do. Buffers can have it.

## Floats

| Type      | Exponent, fraction | Largest number | Infinity, NaN | Negative zero |
| --------- | ------------------ | -------------- | ------------- | ------------- |
| `yo_f16`  | 5, 10              | 65504          | both          | yes           |
| `yo_bf16` | 8, 7               | about 3.39e38  | both          | yes           |
| `yo_f32`  | 8, 23              | about 3.40e38  | both          | yes           |
| `yo_f64`  | 11, 52             | about 1.80e308 | both          | yes           |
| `yo_f80`  | 15, 64             | about 1e4932   | both          | yes           |
| `yo_f128` | 15, 112            | about 1e4932   | both          | yes           |

`yo_f80` is the `long double` of x86. It takes 16 bytes in memory, like all types with 65 to 128
bits. Kernels for a GPU cannot use it, not even to load and store it.

## Small floats

These have at most 8 bits. The letters behind the width are the bits of the exponent and of the
fraction. `f` means that there are no infinities, `n` that NaN has an own form, `uz` that the only
zero is the positive one, and `b11` that the exponent begins lower.

| Type               | Largest number | Infinity | NaN | Negative zero |
| ------------------ | -------------- | -------- | --- | ------------- |
| `yo_f8e5m2`        | 57344          | yes      | yes | yes           |
| `yo_f8e4m3`        | 240            | yes      | yes | yes           |
| `yo_f8e3m4`        | 15.5           | yes      | yes | yes           |
| `yo_f8e4m3fn`      | 448            | no       | yes | yes           |
| `yo_f8e5m2fnuz`    | 57344          | no       | yes | no            |
| `yo_f8e4m3fnuz`    | 240            | no       | yes | no            |
| `yo_f8e4m3b11fnuz` | 30             | no       | yes | no            |
| `yo_f8e8m0fnu`     | 2^127          | no       | yes | no            |
| `yo_f6e3m2fn`      | 28             | no       | no  | yes           |
| `yo_f6e2m3fn`      | 7.5            | no       | no  | yes           |
| `yo_f4e2m1fn`      | 6              | no       | no  | yes           |

- `yo_f8e8m0fnu` has no sign and no zero: its numbers are the powers of two from 2^-127 to 2^127.
- `yo_real` and `yo_num` make constants of all of them. The number is rounded to the nearest one.
  One that is too large becomes infinite, or NaN if there is no infinity, or the largest number if
  there is no NaN either.
- Kernels load, store and select small floats on every device. Of the operations, only `yo_cast`
  takes them, on the few GPUs that can do it. More in [Supported types](devices.md#supported-types).
- `yo_bitcast` to `yo_u8`, `yo_uint (6)` or `yo_uint (4)` gives their bits on every device.

## Elements in memory

The elements of a buffer lie one after another, with the last dimension next to each other, and
without gaps between rows.

- An element takes the next power of two of its width: 3 bits take 4, 6 take 8, 17 take 32, and 80
  take 128.
- Elements of 1, 2 and 4 bits are _packed_: a byte has 8, 4 or 2 of them. The first one is in the
  lowest bits. Rows are not filled up to whole bytes, so a row may begin inside of a byte.
- Larger elements lie in memory as the processor has them, so the lowest byte comes first.
- `yo_typesize (type, count)` is the number of bytes for `count` elements, rounded up to a whole
  byte. It is 0 if the type is wrong, the count is below 1, or the size is above 2^46 bytes.
- If an element has fewer bits than it takes, a load ignores the upper ones, and a store fills them
  with the sign, or with 0 for integers without a sign.
- The bits behind the last element in the last byte are undefined after a store.

```c
/* The bits of 5 elements: 1, 0, 1, 1, 0.  */
_Alignas (64) uint8_t bits[1] = { 0x0d };
_Alignas (64) int32_t y[5];

yo_kern_t *f = yo_kernel (c, "unpack");
yo_val_t a = yo_arg (f, yo_bool, 5), r = yo_arg (f, yo_i32, 5);

yo_store (f, r, yo_cast (f, a, yo_i32));

if (yo_launch (f, yo_bufwrap (c, bits, yo_bool, 5),
               yo_bufwrap (c, y, yo_i32, 5)))
    puts (yo_lasterr ());

assert (y[0] == 1 && y[1] == 0 && y[2] == 1 && y[3] == 1 && y[4] == 0);
assert (yo_typesize (yo_bool, 5) == 1 && yo_typesize (yo_uint (3), 5) == 3);
assert (yo_typesize (yo_uint (17), 5) == 20);
```

## Casts

`yo_cast (f, v, type)` returns the number `v` as another type. `v` is a scalar or a tensor, and the
result has the same shape. A cast to the same type changes nothing.

| From       | To               | Result                                                       |
| ---------- | ---------------- | ------------------------------------------------------------ |
| integer    | narrower integer | the lowest bits: 300 as `yo_u8` is 44                        |
| integer    | wider integer    | the same number; -1 as `yo_u32` is 2^32 - 1                  |
| integer    | float            | the nearest number, and of two the one with an even fraction |
| float      | integer          | rounded to zero, and undefined if it does not fit, or is NaN |
| float      | wider float      | the same number                                              |
| float      | narrower float   | the nearest one, as above; too large ones become infinite    |
| anything   | `yo_bool`        | as to any integer: the lowest bit of the whole number        |
| `yo_bool`  | anything         | 0 or 1                                                       |
| `yo_index` | anything         | as from `yo_i64`                                             |
| anything   | `yo_index`       | as to `yo_i64`                                               |

- An integer becomes wider by the sign of its own type: `yo_i8` keeps its sign, and `yo_u8` is
  filled with 0. The type of the result does not matter for this.
- To test a number, compare it with 0. A cast to `yo_bool` makes 0 of 2 and of 0.5.
- A device may not limit a float that is too large for the integer. Use `yo_clamp` before the cast,
  as in the first example. For a NaN, use `yo_select` with `yo_isnan`.
- To round to the nearest integer, use `yo_round` before the cast.

## Casts of bits

`yo_bitcast (f, v, type)` keeps the bits, and reads them as another type of the same width. It takes
no time. Both types have the same `yo_width`, or else this is the mistake
`a cast of bits needs a type of the same width`. To change the number of elements too, use a
[view](buffers.md#views) of the buffer.

```c
_Alignas (64) float x[2] = { 1, -2.75f };
_Alignas (64) uint32_t bits[2];

yo_kern_t *f = yo_kernel (c, "bits");
yo_val_t a = yo_arg (f, yo_f32, 2), b = yo_arg (f, yo_u32, 2);

yo_store (f, b, yo_bitcast (f, a, yo_u32));

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 2),
               yo_bufwrap (c, bits, yo_u32, 2)))
    puts (yo_lasterr ());

assert (bits[0] == 0x3f800000 && bits[1] == 0xc0300000);
```

## Names

`yo_typename (type, name)` writes the name of a type to an array of 16 characters, and returns the
array. The names are those of the constants without `yo_`, such as `f32`, `bool` and `index`, and
`u7` or `i12` for other integers. A wrong type is `invalid`.

`yo_typeby (name)` is the way back. It only knows the names that `yo_typename` writes: `u1`, `u07`,
`U8` and `NULL` give 0, which is no type.

```c
char name[16];

assert (!strcmp (yo_typename (yo_uint (7), name), "u7"));
assert (!strcmp (yo_typename (yo_uint (1), name), "bool"));
assert (!strcmp (yo_typename (yo_uint (200), name), "invalid"));
assert (yo_typeby ("i12") == yo_sint (12) && !yo_typeby ("int"));
```
