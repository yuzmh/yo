# Types and conversions

Every value in a kernel has an element type. The types are objects of `yothon.lang`:

| Kind     | Types                                 |
| -------- | ------------------------------------- |
| boolean  | `u1`                                  |
| unsigned | `u2`, `u4`, `u8`, `u16`, `u32`, `u64` |
| signed   | `i8`, `i16`, `i32`, `i64`             |
| float    | `f16`, `bf16`, `f32`, `f64`           |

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

In the body of a kernel, calling a type converts a value: `yl.f32(x)` turns `x` into a
32-bit float. Outside of a kernel, arrays have [`astype`](arrays.md#copying).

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

- From an integer to a narrower one, the lower bits stay: `yl.u8(yl.i32(300))` is 44.
- From a float to an integer, the fraction is dropped. The result stops at the limits of the
  integer type, and NaN becomes 0.
- From an integer to a float, or to a float of fewer digits, the number is rounded.
- As `u1`, every number but 0 is 1.
- A Python number has to fit: `yl.u8(300)` and `yl.i32(7.9)` are errors.

Converting by the type is the same as `yl.cast(x, yl.u8)`, and `x.astype(yl.u8)` is
the method form for values of a kernel.

## Binary operations need a common type

Two values combine on their own only if one type has all the values of the other.
That is why `i16 + i32` is fine, while `i32 + u32` and `i32 + f32` are not. The same holds
for a value that is written into an array:

```python
@yl.kernel
def mix(y: yl.ptr(yl.i32)):
    y[0] = yl.i16(3) + yl.i32(4)     # i16 widens to i32
    y[1] = yl.i32(yl.u32(4)) + 1      # convert one side explicitly
```

The error for a sum of an `i32` and a `u32` is:

```text
TypeError: i32 and u32 do not mix, since neither has all values of the other: convert one, as in yl.i32(x)
```

[Tensors](tensors.md#types) are less strict: there, an integer next to a float becomes a
float.

## Operators

| Operator                   | Works on                                                                              |
| -------------------------- | ------------------------------------------------------------------------------------- |
| `+`, `-`, `*`, `abs()`     | all types. Integers wrap at the limits of their type, and so does `u1`                |
| `/`                        | floats. For integers use `//`, or convert one side                                    |
| `//`, `%`                  | integers. The quotient is rounded down, and the rest has the sign of the divisor      |
| `**`                       | floats. The exponent of an integer is a constant from 0 on                            |
| `&`, `\|`, `^`, `~`        | integers and Booleans                                                                 |
| `<<`, `>>`                 | integers. The amount is less than the width, and `>>` keeps the sign of a signed type |
| `==`, `!=`, `<`, `<=`, ... | all types, and give Booleans                                                          |

`yl.quot(a, b)` and `yl.rem(a, b)` divide as C does: the quotient is rounded toward zero, and the rest
has the sign of `a`.

```python
@yl.kernel
def divide(y: yl.ptr(yl.i32)):
    a = yl.i32(-7)
    y[0], y[1] = a // 2, a % 2
    y[2], y[3] = yl.quot(a, 2), yl.rem(a, 2)


y = dev.empty(4, yl.i32)
divide[1](y)
assert y.tolist() == [-4, 1, -3, -1]
```

A division by zero, and a shift by the width or more, is an error if the number is a constant.
Otherwise it is undefined, and `ref` stops at it.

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
