# Types and conversions

Every value in a kernel has an element type. The types are objects of `yothon.lang`:

| Kind     | Types                                                  |
|----------|--------------------------------------------------------|
| boolean  | `u1`                                                   |
| unsigned | `u2`, `u4`, `u8`, `u16`, `u32`, `u64`                  |
| signed   | `i8`, `i16`, `i32`, `i64`                              |
| float    | `f16`, `bf16`, `f32`, `f64`                            |

`u2` and `u4` are narrow types: they are packed in memory, as described in
[Narrow types](narrow.md). `bf16` is the brain float, which keeps the range of `f32`
and only 8 bits of its precision.

A type has properties, which work anywhere:

```python
import yothon.lang as yl

assert yl.i8.bits == 8 and yl.i8.signed
assert yl.u4.min == 0 and yl.u4.max == 15
assert yl.i16.min == -32768 and yl.i16.max == 32767
assert yl.f32.name == "f32"
assert yl.DType("f16") == yl.f16
```

## Convert with the type

Calling a type converts a value: `yl.f32(x)` turns `x` into a 32-bit float. It works
on Python numbers, on arrays of a kernel and on values of a kernel:

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def convert(y: yl.ptr(yl.i32)):
    y[0] = yl.i32(yl.f32(7.9))   # floats lose their fraction: 7
    y[1] = yl.i32(yl.u8(200))    # 200, as the value fits in i32
    y[2] = yl.i32(yl.i8(-3))     # -3
    y[3] = yl.i32(yl.f32(-1e10)) # floats stop at the limits of the type


dev = yo.device("ref")
y = dev.zeros(4, yl.i32)
convert[1](y)
assert y.tolist() == [7, 200, -3, -2147483648]
```

The rules for conversion are these:

- An integer converts to an integer of the same or greater width, and to a float that
  holds all of its values. `i16` converts to `i32` and to `f32`.
- Converting from a float to an integer drops the fraction. The result stops at the
  limits of the integer type, and NaN becomes 0.
- As `u1`, every non-zero number is `1`.
- Converting to a narrower integer keeps the lower bits.

Converting by the type is the same as `yl.cast(x, yl.u8)`, and `x.astype(yl.u8)` is
the method form for values of a kernel.

## Binary operations need a common type

Two values combine on their own only if one type has all the values of the other.
That is why `i16 + i32` is fine, while `i32 + u32` and `i32 + f32` are not:

```python
@yl.kernel
def mix(y: yl.ptr(yl.i32)):
    y[0] = yl.i16(3) + yl.i32(4)     # i16 widens to i32
    y[1] = yl.i32(yl.u32(4)) + 1      # convert one side explicitly
```

Mixing `i32` with `u32` raises:

```text
TypeError: i32 and u32 do not mix, since neither has all values of the other: convert one, as in yl.i32(x)
```

Yo never narrows a type on its own. To combine values of two types that are not
compatible, convert one of them.

## Python numbers

A Python number takes the type that the other operand has. `yl.i32(2) + 1` is an
`i32`, and `yl.f32(x) * 0.5` is an `f32`. A number that does not fit the type is an
error at trace time:

```python
@yl.kernel
def too_big(y: yl.ptr(yl.u8)):
    y[0] = yl.u8(300)
```

```text
ValueError: kernel `too_big`, ...: 300 does not fit into u8, which has 0 to 255
```

A number on its own, with no value of a kernel, has no type to take. Python numbers
in the arguments of an array creation take the types described in
[Arrays and NumPy](arrays.md).

## Comparisons and Booleans

A comparison gives a `u1`, a Boolean. The operators `&`, `|`, `^` and `~` combine
Booleans. Python's `and`, `or` and `not` work too, but they need the control flow
rules of [Loops and conditions](flow.md) when the operands are values of a kernel.

```python
@yl.kernel
def inside(x: yl.ptr(yl.f32), y: yl.ptr(yl.u1), B: yl.const):
    i = yl.range(B)
    y[i] = (x[i] >= 0.0) & (x[i] < 1.0)
```

## Bitcast

`yl.bitcast(x, dtype)` takes the bits of a value as another type of the same width.
It does not change any number:

```python
@yl.kernel
def bits(y: yl.ptr(yl.u32)):
    y[0] = yl.bitcast(yl.f32(1.0), yl.u32)   # 0x3F800000 = 1065353216
```

## Types of arrays

An array has one element type. [Arrays and NumPy](arrays.md) shows how the type of an
array is chosen when it is created. Passing an array of the wrong type to a kernel is
a `TypeError` that names the parameter, such as ``"`b` takes f32, not i32"``.
