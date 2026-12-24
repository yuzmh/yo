# Math and precision

Floating-point numbers in a kernel follow IEEE 754, with rounding to nearest. By
default Yo keeps that exactly: a sum is computed in the order that the code says, and
each operation rounds once. This is the setting `math="strict"`, which is the default.

## Functions

The usual functions exist on every float type: `sqrt`, `exp`, `exp2`, `log`, `log2`,
`sin`, `cos`, `tan`, `tanh`, `pow`, `floor`, `ceil`, `round`, `trunc`, `fma`, `copysign`
and the inverse and hyperbolic functions. Some are built from others, such as `erf`,
`sigmoid`, `softplus` and `gelu`, which are functions of floats made of operations.

| Function                     | Meaning                                                          |
|------------------------------|------------------------------------------------------------------|
| `fma(a, b, c)`               | `a * b + c`, rounded once                                        |
| `sqrt(x)`                    | the square root                                                  |
| `rsqrt(x)`                   | `1 / sqrt(x)`                                                    |
| `pow(a, b, positive=False)`  | `a ** b`; `positive=True` states that `a > 0`, which is faster   |
| `round(x)`                   | to the nearest integer, and to the even one of two               |
| `hypot(x, y)`                | `sqrt(x * x + y * y)`, without overflow in between               |
| `expm1(x)`, `log1p(x)`       | `exp(x) - 1` and `log(1 + x)`, without loss of digits for small `x` |
| `sinpi(x)`, `cospi(x)`       | `sin(pi * x)` and `cos(pi * x)`, exact for angles of any size    |
| `erf(x)`                     | the error function                                               |
| `sigmoid(x)`                 | `1 / (1 + exp(-x))`                                              |

The tests of Yo compare these functions with NumPy. The relative tolerance is 3e-3 for
`f16`, 1e-6 for `f32` and 1e-14 for `f64`, for `exp`, `exp2`, `sin`, `cos`, `tanh`,
`log` and `log2`.

The sine is accurate to about two units in the last place up to 2^20. Beyond it, the
result loses digits, and from about 2^24 on it means nothing. Use `sinpi` when the
angle is a multiple of pi, since it is exact for angles of any size.

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def roots(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = yl.sqrt(x[i]) + yl.round(yl.exp2(x[i]))


dev = yo.device("ref")
x = dev.array([0.0, 4.0, 9.0])
y = dev.empty(3)
roots[1](x, y, B=3)
assert y.tolist() == [1.0, 18.0, 515.0]
```

## Math settings

`@yl.kernel(math="fast")` allows the compiler to change how floats are computed. The
setting is the set of permissions below, and each one can change a result a little:

| Permission  | What the compiler may do                                                |
|-------------|-------------------------------------------------------------------------|
| reassoc     | regroup sums and products, which changes the rounding                    |
| contract    | round a product and a sum that follow it once, as `fma`                  |
| arcp        | divide by a reciprocal, multiplied in place of a division                |
| nsz         | ignore the sign of zero                                                  |
| afn         | approximate functions, other than powers                                 |

NaN and infinity keep their meaning in both settings. `fast` is a choice of speed for
accuracy: it is not a choice of a different answer. The result of a sum depends on the
order in which it is computed, which can differ between devices.

```python
@yl.kernel(math="fast")
def total(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32)):
    i = yl.range(64)
    y[yl.group_id()] = (x[i] * x[i] + 1.0).sum() ** 0.5
```

The compiled code of this kernel shows the permissions in its text, as `contract.reassoc.afn`
in the Yolang of `total.compile(dev).yl`. A power is never approximated with `afn`.

Use `math="fast"` only after you have measured that it is faster, and checked that the
results are close enough for your use.

## Precision of types

| Type  | Digits                        | Range                                    |
|-------|-------------------------------|------------------------------------------|
| `f16` | about 3 decimal digits        | up to 65504                              |
| `bf16`| about 2 decimal digits        | as `f32`                                 |
| `f32` | about 7 decimal digits        | up to about 3.4e38                       |
| `f64` | about 15 decimal digits       | up to about 1.8e308                      |

Floats convert to integers by dropping the fraction, and the result stops at the limits
of the integer type. NaN becomes 0. See [Types and conversions](types.md).

## Comparisons with NaN

Comparisons with NaN are false, except `!=`. `yl.minimum` and `yl.maximum` ignore a NaN
when the other operand is a number: `yl.minimum(nan, 1.0)` is `1.0`.
