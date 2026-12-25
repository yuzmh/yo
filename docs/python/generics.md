# Type parameters

A kernel can leave its types open. `T` in `def axpy[T](...)` is a type parameter: each
launch gives it a type, and Yo compiles the kernel for that type.

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def axpy[T: (yl.f32, yl.f64)](x: yl.ptr(T), y: yl.ptr(T), a: T, B: yl.const):
    i = yl.range(B)
    y[i] = x[i] * a + T(1)


dev = yo.device("cpu")

for dtype in (yl.f32, yl.f64):
    x, y = dev.ones(8, dtype), dev.empty(8, dtype)
    axpy[2](x, y, 0.5, B=4)
    assert y.tolist() == [1.5] * 8

assert [v.types["T"] for v in axpy.variants] in ([yl.f32, yl.f64], [yl.f64, yl.f32])
```

`yl.ptr(T)` is an array of the type, and `a: T` a number of it. All parameters with the
same `T` have the same type. This is the difference from `yl.ptr(yl.f32, yl.f64)`, where
each array may have another one.

## Which types are allowed

- `T` takes every type.
- `T: (yl.f32, yl.f64)` takes the types in the list. The list may also have a name, as in
  `T: REAL` with `REAL = (yl.f32, yl.f64)`.
- `T = yl.f32` is the type if a launch does not tell another. Defaults need Python 3.13.

Launches check the types:

```python
try:
    axpy[1](dev.ones(4), dev.ones(4, yl.f64), 1.0, B=4)
except TypeError as error:
    print(error)
    assert "`y` has f64, but `T` is f32" in str(error)
```

## Give the type by name

The arrays of a launch tell the type. If no array has it, the launch gives it by keyword.
Python numbers do not tell a type.

```python
@yl.kernel
def mean[T](x: yl.ptr(yl.u8), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[0] = yl.f32(T(x[i]).sum() / B)


x, y = dev.full(256, 200, yl.u8), dev.empty(1)
mean[1](x, y, T=yl.f64, B=256)
assert y.tolist() == [200.0]
```

`compile` and `yo.tune` take types in the same way: `axpy.compile(dev, T=yl.f32, B=4)`
compiles before the first launch, and `yo.tune(..., T=[yl.f32, yl.f64])` measures both.

## The type in the body

In the body, `T` is the type itself, such as `yl.f32`. It converts values, has the
properties of a type, and can be compared. Python decides on it while the kernel is
compiled, so an `if` on a type costs nothing in the kernel:

```python
@yl.kernel
def total[T](x: yl.ptr(T), y: yl.ptr(yl.f64), B: yl.const):
    v = x[yl.range(B)]
    if T.bits < 32:
        v = yl.f32(v)
    y[0] = yl.f64(v.sum())


out = dev.empty(1, yl.f64)
total[1](dev.full(100, 200, yl.u8), out, B=100)
assert out.tolist() == [20000.0]
```

A kernel that is called from the body of another one takes its types from the values that
it gets. Other functions that the body calls do not see `T`. They can ask a value for its
`dtype`, or get the type as an argument.

## Python 3.11

The brackets are new in Python 3.12. `typing.TypeVar` does the same in every version:

```python
from typing import TypeVar

T = TypeVar("T", yl.f32, yl.f64)


@yl.kernel
def negate(x: yl.ptr(T), y: yl.ptr(T)):
    i = yl.range(4)
    y[i] = x[i] * T(-1)


x, y = dev.ones(4, yl.f64), dev.empty(4, yl.f64)
negate[1](x, y)
assert y.tolist() == [-1.0] * 4
```
