# Math and bits

These functions work on each element, on arrays and in kernels alike:

```python
import yothon as yo


@yo.func
def gelu(x):
    return x * 0.5 * yo.erfc(-x * yo.rsqrt(yo.f32(2)))


dev = yo.device("cpu")
y = gelu(dev.array([-10.0, 0.0, 10.0])).tolist()
assert abs(y[0]) < 1e-6 and y[1] == 0 and abs(y[2] - 10) < 1e-5
```

| Functions                                            | Meaning                                             |
| ---------------------------------------------------- | --------------------------------------------------- |
| `sqrt`, `rsqrt`, `cbrt`                              | roots, and 1 divided by the square root             |
| `exp`, `exp2`, `expm1`                               | powers of e and 2, and `exp(x) - 1`                 |
| `log`, `log2`, `log10`, `log1p`                      | logarithms, and `log(1 + x)`                        |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2` | angles in radians                                   |
| `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`    | hyperbolic functions                                |
| `erf`, `erfc`                                        | the error function, and 1 minus it                  |
| `floor`, `ceil`, `trunc`, `round`                    | whole numbers; `round` takes the even one of two    |
| `isnan`, `isinf`, `isfinite`                         | Booleans                                            |
| `abs`, `copysign(x, y)`                              | the magnitude, and that of `x` with the sign of `y` |
| `power(x, y)`                                        | powers of floats, also `x**y`                       |
| `fma(a, b, c)`                                       | `a * b + c`, rounded once                           |

Integers become `f32` first. `min(x, y)` and `max(x, y)` give NaN if one of the numbers is NaN.

`expm1` and `log1p` keep the digits of small numbers, which `exp(x) - 1` loses.

## Integers

```python
a, b = dev.array([-7]), dev.array([2])
assert (a // b).item() == -4 and (a % b).item() == 1
assert yo.quot(a, b).item() == -3 and yo.rem(a, b).item() == -1
```

`//` and `%` round down, as in Python. `yo.quot` and `yo.rem` round to zero, which is what
processors do, and are faster for numbers with a sign.

| Functions          | Meaning                                                    |
| ------------------ | ---------------------------------------------------------- |
| `mulhi(x, y)`      | the upper half of the product, which has twice the bits    |
| `popcount(x)`      | how many bits are 1                                        |
| `clz(x)`, `ctz(x)` | how many bits are 0 before the first 1, and after the last |

`&`, `|`, `^`, `~`, `<<` and `>>` work on bits, and `>>` keeps the sign. A division by zero, and a
shift by the width or more, give any result.

## Packed bits

An array of `yo.u1` has 8 elements in a byte. Yo computes with whole words of them where it can:

```python
@yo.func
def common(a, b):
    return yo.sum(yo.i32(a & b), -1)


a = dev.ones((4, 256), "u1")
assert common(a, a).tolist() == [256] * 4
```

`x.bitcast` does not join bits to words. Reinterpret the memory for that, with `x.ptr` and
`dev.wrap`.
