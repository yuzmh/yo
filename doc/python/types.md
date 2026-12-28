# Types and conversions

An array and a value of a kernel have the type of their elements. It is one of these, or its name as
a string:

| Kind                    | Types                                                   |
| ----------------------- | ------------------------------------------------------- |
| Booleans                | `yo.u1`                                                 |
| integers without a sign | `yo.u2`, `yo.u4`, `yo.u8`, `yo.u16`, `yo.u32`, `yo.u64` |
| integers with a sign    | `yo.i2`, `yo.i4`, `yo.i8`, `yo.i16`, `yo.i32`, `yo.i64` |
| floats                  | `yo.f16`, `yo.bf16`, `yo.f32`, `yo.f64`                 |
| positions               | `yo.index`, which axes have                             |

`yo.dtype(name)` also gives those without a name in the module: integers of any width up to 128
bits, such as `"u3"`, and `"f80"`, `"f128"`, `"f8e5m2"`, `"f8e4m3"`, `"f8e3m4"`, `"f8e4m3fn"`,
`"f8e5m2fnuz"`, `"f8e4m3fnuz"`, `"f8e4m3b11fnuz"`, `"f8e8m0fnu"`, `"f6e3m2fn"`, `"f6e2m3fn"` and
`"f4e2m1fn"`. All arrays can have them. Whether a device computes with one is another question; see
[Devices](devices.md#what-a-device-can-do).

```python
import yothon as yo

dev = yo.device("cpu")
x = dev.array([1, 2, 3], "u4")
assert x.dtype == yo.u4 and x.nbytes == 2
assert yo.f32.bits == 32 and yo.f32.is_float
```

Elements of 1, 2 and 4 bits are packed: `x` above takes two bytes. Others take the next power of
two.

## Types of results

| Operands                               | Result                                         |
| -------------------------------------- | ---------------------------------------------- |
| two integers                           | the smallest type that has all numbers of both |
| two floats                             | the same: `f16 + bf16` is `f32`                |
| an integer and a float                 | the float: `i32 + f16` is `f16`                |
| an array and a number of Python        | the type of the array: `u8 + 1` is `u8`        |
| an integer array and a float of Python | `f32`                                          |
| `/`, and functions such as `sqrt`      | a float, which is `f32` for integers           |
| comparisons                            | `u1`                                           |

```python
assert (dev.ones(2, "u8") + dev.ones(2, "i8")).dtype == yo.i16
assert (dev.arange(4) / 2).dtype == yo.f32
```

There is no type for all numbers of `u64` and `i64`, so their sum raises `TypeError`. Convert one of
them. Lists of floats become `f32`, and lists of integers `i32`.

Integers wrap around: `dev.array([255], "u8") + 1` is 0. That is true for Booleans too, whose sum is
an exclusive or. Use `|`.

## Conversions

A type is also a function that converts. `astype` does the same:

```python
x = dev.array([1.9, -1.9])
assert yo.i32(x).tolist() == [1, -1]
assert x.astype("i32").tolist() == [1, -1]
assert dev.array([300]).astype("u8").tolist() == [44]
```

- A float becomes an integer by rounding to zero. The result is not certain if it does not fit.
- An integer keeps its lower bits. For `u1`, that is the lowest one: compare with 0 instead, as in
  `x != 0`.
- An integer becomes the closest float.

`bitcast` keeps the bits and changes their meaning. Both types have the same width:

```python
assert dev.array([1.0]).bitcast("u32").tolist() == [0x3F800000]
```

## Positions

An axis has the type `yo.index`. Convert it to compute with its number:

```python
@yo.kernel
def ramp(x):
    i = yo.axis(x.shape[0])
    x[i] = yo.f32(i) * 0.5


x = dev.empty(4)
ramp(x)
assert x.tolist() == [0.0, 0.5, 1.0, 1.5]
```

Integers of other types work as positions, and are converted for you.
