# Type parameters

A type parameter leaves the type of a kernel open. Each call gives it, and there is one compiled
form for each type:

```python
import yothon as yo


@yo.kernel
def mix[T: yo.Float](a: yo.Array[T, "n"], b: yo.Array[T, "n"], t: T):
    return a + (b - a) * t


dev = yo.device("cpu")
for dtype in (yo.f16, yo.f32, yo.f64):
    out = mix(dev.zeros(3, dtype), dev.ones(3, dtype), 0.25)
    assert out.dtype == dtype and out.tolist() == [0.25] * 3
```

`yo.Array[T, "n"]` is an array of `T` with a dynamic length. The parameter `T` is the same type
everywhere, so arrays of two types raise `TypeError`. An annotated number such as `t: T` is
converted to it. Each call finds its form by the type, so changing between types does not compile
again.

Numbers alone can decide as well: without an array of `T`, `t: T` is `i32` for an integer, and `f32`
for a float. An argument for `T` that is another type than the one before raises `TypeError` with
both of them.

## Bounds

A bound says which types are permitted, and others raise `TypeError`. These are tuples of types, and
any other tuple works as well, or one type alone:

| Bound      | Types                            |
| ---------- | -------------------------------- |
| `yo.Float` | `f16`, `bf16`, `f32`, `f64`      |
| `yo.Int`   | `u1` to `u64`, and `i2` to `i64` |
| `yo.UInt`  | those without a sign             |
| `yo.SInt`  | those with a sign                |
| `yo.Num`   | all of them                      |

```python
try:
    mix(dev.zeros(3, "i32"), dev.ones(3, "i32"), 0)
except TypeError as error:
    assert str(error) == "T cannot be i32"
```

## In the body

In the body, the parameter is the type itself. `T(0)` is a number of it, and `T.bits` its width:

```python
@yo.kernel
def mean[T: yo.Num](x: yo.Array[T, ...]):
    wide = yo.f64 if T.bits > 32 else yo.f32
    return yo.sum(wide(x)) / x.size


assert mean(dev.array([1, 2, 6], "u8")).item() == 3.0
```

`...` stands for any shape. This `if` is a Python one: the type is known when the kernel is
compiled.

## Lengths

A parameter can also stand for a known length, which the body uses like a number of Python:

```python
@yo.kernel
def polynomial[T: yo.Float, N](x: yo.Array[T, "n"], c: yo.Array[T, N]):
    out = T(0)
    for i in range(N):
        out = out * x + c[i]
    return out


y = polynomial(dev.arange(3, dtype="f32"), dev.array([1.0, 2.0, 3.0]))
assert y.tolist() == [3.0, 6.0, 11.0]
```

`N` is a constant, so the loop is written out, and each `N` is another form. `"n"` is dynamic, and
has no value in Python. A bound is not checked for a length.

## `TypeVar`

`typing.TypeVar` does the same as the brackets. The types that it may stand for follow its name:

```python
from typing import TypeVar

U = TypeVar("U", *yo.Int)


@yo.kernel
def odd(x: yo.Array[U, ...]):
    return x & 1


assert odd(dev.array([3, 4, 5])).tolist() == [1, 0, 1]
```
