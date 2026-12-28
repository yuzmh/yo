# Types and conversions

An array and a value of a kernel have the type of their elements. It is one of these:

| Kind                    | Types                                                   |
| ----------------------- | ------------------------------------------------------- |
| Booleans                | `yo.u1`                                                 |
| integers without a sign | `yo.u2`, `yo.u4`, `yo.u8`, `yo.u16`, `yo.u32`, `yo.u64` |
| integers with a sign    | `yo.i2`, `yo.i4`, `yo.i8`, `yo.i16`, `yo.i32`, `yo.i64` |
| floats                  | `yo.f16`, `yo.bf16`, `yo.f32`, `yo.f64`                 |
| positions               | `yo.index`, which axes have                             |

```python
import yothon as yo

dev = yo.device("cpu")
x = dev.array([1, 2, 3], "u4")
assert x.dtype is yo.u4 and x.dtype == "u4"
assert yo.f32.bits == 32 and yo.f32.is_float and yo.i8.is_signed
```

Where a type is expected, its name works too, as do the types of NumPy, and `bool`, `int` and
`float` for `u1`, `i32` and `f32`. `yo.dtype` finds the type that such an object stands for.

`yo.dtype(name)` also knows types without a name in the module:

- integers of any width up to 128 bits, such as `"u3"` or `"i128"`;
- the large floats `"f80"` and `"f128"`;
- small floats: `"f8e5m2"`, `"f8e4m3"`, `"f8e3m4"`, `"f8e4m3fn"`, `"f8e5m2fnuz"`, `"f8e4m3fnuz"`,
  `"f8e4m3b11fnuz"`, `"f8e8m0fnu"`, `"f6e3m2fn"`, `"f6e2m3fn"` and `"f4e2m1fn"`.

Arrays can have all of them. Whether a device computes with one is another question; see
[Devices](devices.md#what-a-device-can-do).

## Size in memory

Elements of 1, 2 and 4 bits are packed, the first one in the lowest bits of a byte. Others take the
next power of two: `u3` takes 4 bits, and `f80` 16 bytes. Rows follow each other without a gap, and
only the end of an array is filled up to a whole byte:

```python
assert x.nbytes == 2
assert dev.ones((3, 5), "u1").nbytes == 2
```

## Types of results

| Operands                                | Result                                                             |
| --------------------------------------- | ------------------------------------------------------------------ |
| two integers                            | the smallest type that has all numbers of both: `u8 + i8` is `i16` |
| two floats                              | the wider one. `f16 + bf16` is `f32`                               |
| an integer and a float                  | the float, whatever the widths: `i32 + f16` is `f16`               |
| an array and an integer of Python       | the type of the array: `u8 + 1` is `u8`                            |
| a float array and any number of Python  | the type of the array                                              |
| an integer array and a float of Python  | `f32`                                                              |
| `/`, `**`, and functions such as `sqrt` | a float, which is `f32` for integers. `x**2` keeps an integer.     |
| comparisons                             | `u1`                                                               |

```python
assert (dev.ones(2, "u8") + dev.ones(2, "i8")).dtype == "i16"
assert (dev.ones(2, "f16") + 1.5).dtype == "f16"
assert (dev.arange(4) / 2).dtype == "f32"
```

Three cases are errors:

- `u64` with an integer that has a sign raises `TypeError`, since no type has all numbers of both.
  Convert one of them.
- A number of Python that does not fit into the type raises `OverflowError`, as in
  `dev.ones(2, "u8") + 300`.
- An operation on bits with floats raises `TypeError`.

Without a type, `dev.array` makes `f32` of floats, and `i32` of integers, or `i64` or `u64` if they
need it.

## Overflow

Integers wrap around: `dev.array([255], "u8") + 1` is 0. Sums and products of `yo.sum`, `yo.prod`
and the scans have at least 32 bits, but wrap around too.

Booleans count as 0 and 1. `+`, `-`, `//`, `%` and the shifts turn them into `i32`, so `a + b` of
two masks counts. `*` of two Booleans is a Boolean, and `&`, `|`, `^` and `~` are the logical
operations:

```python
mask = dev.array([True, True, False])
assert (mask + mask).tolist() == [2, 2, 0]
assert (~mask).tolist() == [False, False, True]
```

## Conversions

A type is also a function that converts. `astype` does the same:

```python
x = dev.array([1.9, -1.9])
assert yo.i32(x).tolist() == [1, -1]
assert x.astype("i32").tolist() == [1, -1]
assert dev.array([300]).astype("u8").tolist() == [44]
```

| From     | To      | Result                                                                               |
| -------- | ------- | ------------------------------------------------------------------------------------ |
| float    | integer | rounded to zero. NaN and what does not fit give any number.                          |
| integer  | integer | the lower bits. Wider ones are filled with the sign, or with zeros if there is none. |
| integer  | float   | the closest one                                                                      |
| float    | float   | the closest one, and infinity if it is too large                                     |
| anything | `u1`    | the lowest bit of an integer. Compare instead, as in `x != 0`.                       |

`bitcast` keeps the bits and changes their meaning. Both types have the same width, or it raises
`TypeError`. [`x.view`](arrays.md#views) joins or splits elements.

```python
assert dev.array([1.0]).bitcast("u32").tolist() == [0x3F800000]
```

## Positions

An axis has the type `yo.index`. With an integer, the result is a position again. With a float,
convert it first to choose the type:

```python
@yo.kernel
def ramp(x):
    i = yo.axis(x)
    x[i] = yo.f32(i) * 0.5


x = dev.empty(4)
ramp(x)
assert x.tolist() == [0.0, 0.5, 1.0, 1.5]
```

Integers of other types work as positions, and are converted for you. Floats and Booleans raise
`IndexError`. No array can have the type `index`.
