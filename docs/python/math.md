# Math and precision

Floating-point numbers in a kernel follow IEEE 754, with rounding to nearest. By
default, `math="strict"`, operators are computed in the order that the code says, and each
one rounds once. Only the order within a [reduction](reductions.md#order) is open.

## Functions

These functions exist on every float type:

| Function                          | Meaning                                                              |
| --------------------------------- | -------------------------------------------------------------------- |
| `sqrt(x)`, `cbrt(x)`, `rsqrt(x)`  | the square root, the cube root, and `1 / sqrt(x)`                    |
| `exp(x)`, `exp2(x)`               | `e**x` and `2**x`                                                    |
| `log(x)`, `log2(x)`               | the natural and the binary logarithm                                 |
| `expm1(x)`, `log1p(x)`            | `exp(x) - 1` and `log(1 + x)`, without loss of digits for small `x`  |
| `pow(a, b, positive=False)`       | `a ** b`. `positive=True` states that `a > 0`, which takes less work |
| `sin(x)`, `cos(x)`, `tan(x)`      | the trigonometric functions                                          |
| `sinpi(x)`, `cospi(x)`            | `sin(pi * x)` and `cos(pi * x)`, exact for angles of any size        |
| `asin(x)`, `acos(x)`, `atan(x)`   | the inverse functions                                                |
| `atan2(y, x)`                     | the angle of the point `x, y`, from -pi to pi                        |
| `sinh(x)`, `cosh(x)`, `tanh(x)`   | the hyperbolic functions                                             |
| `hypot(x, y)`                     | `sqrt(x * x + y * y)`, without overflow in between                   |
| `floor(x)`, `ceil(x)`, `trunc(x)` | rounded down, up, and toward zero                                    |
| `round(x)`                        | the nearest integer, and the even one of two                         |
| `fma(a, b, c)`                    | `a * b + c`, rounded once                                            |
| `copysign(a, b)`                  | the magnitude of `a` with the sign of `b`                            |
| `erf(x)`                          | the error function                                                   |
| `sigmoid(x)`, `softplus(x)`       | `1 / (1 + exp(-x))` and `log(1 + exp(x))`                            |
| `gelu(x)`                         | `x * (1 + erf(x / sqrt(2))) / 2`                                     |

`abs`, `min` and `max` are for numbers of every type.

## Accuracy

For `f32` and `f64`, `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tanh` and `pow` are
accurate to two units in the last place, for angles of any size too. Those above 2^18 for `f32`
and above 2^40 for `f64` need more work. The other functions are accurate to three units, but
`gelu` to eight, and below zero only its absolute error is small.

Where functions may be [approximated](#math-settings), sine and cosine keep these digits
up to 2^20 for `f32` and 2^40 for `f64`. Beyond, the result loses digits, and from about
2^24 and 2^51 on it means nothing. GPUs then use functions of their own for `f16` and
`f32`, which have fewer digits. Use `sinpi` when the angle is a multiple of pi, since it is
exact for angles of any size.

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

| Permission | What the compiler may do                                  |
| ---------- | --------------------------------------------------------- |
| reassoc    | regroup sums and products, which changes the rounding     |
| contract   | round a product and a sum that follow it once, as `fma`   |
| arcp       | divide by a reciprocal, multiplied in place of a division |
| nsz        | ignore the sign of zero                                   |
| afn        | approximate functions, other than powers                  |

NaN and infinity keep their meaning in both settings. `fast` is a choice of speed for
accuracy, and the last digits can differ between devices.

```python
@yl.kernel(math="fast")
def total(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32)):
    i = yl.range(64)
    y[yl.group_id()] = (x[i] * x[i] + 1.0).sum() ** 0.5
```

The Yolang of the kernel, `total.compile(dev).yl`, shows the permissions of each operation, as
in `fmul.nsz.arcp.contract.reassoc.afn`.

Use `math="fast"` only after you have measured that it is faster, and checked that the
results are close enough for your use.

## Precision of types

| Type   | Digits                  | Range               |
| ------ | ----------------------- | ------------------- |
| `f16`  | about 3 decimal digits  | up to 65504         |
| `bf16` | about 2 decimal digits  | as `f32`            |
| `f32`  | about 7 decimal digits  | up to about 3.4e38  |
| `f64`  | about 15 decimal digits | up to about 1.8e308 |

## Comparisons with NaN

Comparisons with NaN are false, except `!=`. `yl.min` and `yl.max` ignore a NaN
when the other operand is a number: `yl.min(nan, 1.0)` is `1.0`.
