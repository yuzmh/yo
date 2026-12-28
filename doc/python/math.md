# Math and bits

These functions work on each element, on arrays and in kernels alike:

```python
import yothon as yo


@yo.kernel
def gelu(x):
    return x * 0.5 * yo.erfc(-x * yo.rsqrt(yo.f32(2)))


dev = yo.device("cpu")
y = gelu(dev.array([-10.0, 0.0, 10.0])).tolist()
assert abs(y[0]) < 1e-6 and y[1] == 0 and abs(y[2] - 10) < 1e-5
```

One operand has to be an array or a value of a kernel. For two numbers, use the module `math` of
Python.

## Functions of floats

| Functions                                         | Meaning                                                       |
| ------------------------------------------------- | ------------------------------------------------------------- |
| `sqrt`, `rsqrt`, `cbrt`                           | roots, and 1 divided by the square root                       |
| `exp`, `exp2`, `expm1`                            | powers of e and 2, and `exp(x) - 1`                           |
| `log`, `log2`, `log10`, `log1p`                   | logarithms, and `log(1 + x)`                                  |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`       | angles in radians                                             |
| `atan2(y, x)`                                     | the angle of the point `(x, y)`, from -pi to pi               |
| `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | hyperbolic functions                                          |
| `erf`, `erfc`                                     | the error function, and 1 minus it                            |
| `floor`, `ceil`, `trunc`, `round`                 | whole numbers; `round` takes the even one if two are as close |
| `isnan`, `isinf`, `isfinite`                      | Booleans                                                      |
| `copysign(x, y)`                                  | the magnitude of `x` with the sign of `y`                     |
| `power(x, y)`                                     | `x` to the power of `y`, as `x**y`                            |

Integers become `f32` first, so `yo.floor(dev.array([3]))` is `3.0`. The result has the type of the
operand. Outside of the domain it is NaN, as for `sqrt(-1)`, and `log(0)` is minus infinity. No
error is raised.

`expm1` and `log1p` keep the digits of small numbers, which `exp(x) - 1` loses. The last digits can
differ between a processor and a GPU. For `f64`, a GPU only has the square roots, the whole numbers,
`copysign` and the tests for NaN. Others raise `yo.Error`.

## Functions of all numbers

| Functions                | Meaning                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------- |
| `abs(x)`                 | the magnitude. That of the least integer is itself.                                |
| `sign(x)`                | -1, 0 or 1, and NaN for NaN                                                        |
| `min(x, y)`, `max(x, y)` | the lesser and the greater. NaN if one of them is.                                 |
| `clip(x, low, high)`     | `x` between two limits. One of them can be `None`.                                 |
| `where(c, x, y)`         | `x` where `c` is true, else `y`. `c` is a comparison or another `u1`, or a `bool`. |
| `fma(a, b, c)`           | `a * b + c`                                                                        |

```python
x = dev.array([-2.0, 0.5, 7.0])
assert x.clip(0, 1).tolist() == [0.0, 0.5, 1.0]
assert yo.where(x > 0, x, -x).tolist() == [2.0, 0.5, 7.0]
```

`fma` rounds once for floats. Yo may do the same for a product and a sum that you write as
`a * b + c`, since processors have one instruction for both.

`where` computes both of its sides. It chooses numbers, and does not protect a position:
`yo.where(i > 0, x[i - 1], 0)` still reads `x[-1]`. Use [`x.at`](memory.md#next-to-an-array).

## Division

```python
a, b = dev.array([-7]), dev.array([2])
assert (a // b).item() == -4 and (a % b).item() == 1
assert yo.quot(a, b).item() == -3 and yo.rem(a, b).item() == -1
assert (a / b).item() == -3.5
```

`//` and `%` round down, as in Python, for floats too. `%` has the sign of the divisor. `yo.quot`
and `yo.rem` round to zero, which is what processors do, so they are faster for numbers with a sign.
For floats, `quot` is a plain division.

A division of integers by zero is undefined, and can stop the process. One of floats gives infinity
or NaN.

## Bits

| Functions                        | Meaning                                                                       |
| -------------------------------- | ----------------------------------------------------------------------------- |
| `x & y`, `x \| y`, `x ^ y`, `~x` | the operations on each bit                                                    |
| `x << n`, `x >> n`               | shifts. `>>` fills with the sign, or with zeros for types without one.        |
| `popcount(x)`                    | how many bits are 1                                                           |
| `clz(x)`, `ctz(x)`               | how many bits are 0 before the first 1, and after the last. For 0, the width. |
| `mulhi(x, y)`                    | the upper half of the product, which has twice the bits                       |

They are for integers, and raise `TypeError` for floats. A shift by the width or more gives any
number.

## Packed bits

An array of `yo.u1` has 8 elements in a byte. Yo computes with whole words of them where it can:

```python
@yo.kernel
def common(a, b):
    return yo.sum(a & b, -1)


a = dev.ones((4, 256), "u1")
assert common(a, a).tolist() == [256] * 4
```

The same bits are words in a [view](arrays.md#views), if you want to count them yourself:

```python
words = a.view("u64")
assert words.shape == (4, 4)
assert yo.i32(yo.popcount(words)).sum(-1).tolist() == [256] * 4
```

`popcount` has the type of its operand, so convert it before adding up many.
