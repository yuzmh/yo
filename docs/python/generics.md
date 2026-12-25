# Type parameters

A kernel can leave its types open. `T` in `def axpy[T](...)` is a type parameter: each
launch gives it a type, and Yo compiles the kernel for that type.

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def axpy[T: yl.Float](x: yl.ptr(T), y: yl.ptr(T), a: T, B: yl.const):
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

`T` alone takes every type, and `T: yl.Float` those of a group:

| Group       | Types                                     |
| ----------- | ----------------------------------------- |
| `yl.UInt`   | `u2`, `u4`, `u8`, `u16`, `u32`, `u64`     |
| `yl.SInt`   | `i8`, `i16`, `i32`, `i64`                 |
| `yl.Int`    | `yl.UInt` and `yl.SInt`                   |
| `yl.Float`  | `f16`, `bf16`, `f32`, `f64`               |
| `yl.Number` | `yl.Int` and `yl.Float`, all but the `u1` |

Groups are tuples of types. So `T: (yl.f32, yl.f64)` is a group of its own,
`T: (yl.UInt, yl.f32)` joins some, and `T in yl.Int` works in the body. `yl.ptr(yl.Float)`
takes them without a type parameter.

`T = yl.f32` is the type if a launch does not tell another. Defaults need Python 3.13.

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

## Vectors

`yl.Vec(T, N)` is a vector of `N` lanes. An array of vectors has the lanes in its last
axis, so points with three coordinates are an array of shape `(count, 3)`. One index leads
to all lanes. The number of lanes can be a type parameter as well, with the bound `int`:

```python
@yl.kernel
def move[T: yl.Float, N: int](p: yl.ptr(yl.Vec(T, N)), by: yl.Vec(T, N)):
    i = yl.group_id()
    p[i] = p[i] + by


points = dev.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
move[2](points, (10, 20, 30))
assert points.tolist() == [[10, 20, 30], [11, 22, 33]]
assert move.variants[0].types == {"T": yl.f32, "N": 3}
```

- A scalar index gives a vector. A tile of indices gives a tile with one more axis for the
  lanes, so `p[yl.range(B)]` has the shape `(B, N)`, and `.sum(axis=1)` combines the lanes.
- `yl.load` and `yl.store` check `boundary=True` for whole vectors. `where` has one
  Boolean for each vector, or one for each lane.
- `p.size` is the number of vectors, and `p.lanes` that of their lanes.
- A number `by: yl.Vec(T, N)` takes a list or tuple with a number for each lane.
- In the body, `yl.Vec(yl.f32, 4)(x)` has `x` in every lane, and
  `yl.Vec(yl.f32, 4)(a, b, c, d)` one value in each. `yl.shared` and `yl.private` take
  vectors too.

Vectors have 2 to 64 lanes. A processor computes them best if the lanes are a power of two.

A type parameter with the bound `int` is not only for lanes. `N: int` is a constant that a
launch gives by name, as in `N=8`, and `N: (4, 8)` permits only these numbers.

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

## Functions with type parameters

A function with `@yl.func` can have type parameters of its own. They follow the arguments
of each call, and `T=yl.f32` gives one by name:

```python
@yl.func
def clamp[T: yl.Number](x: T, low, high):
    return yl.maximum(yl.minimum(x, T(high)), T(low))


@yl.kernel
def limit[T](x: yl.ptr(T)):
    i = yl.range(4)
    x[i] = clamp(x[i], 2, 3)


for dtype in (yl.u8, yl.f32):
    x = dev.array([1, 2, 3, 4], dtype)
    limit[1](x)
    assert x.tolist() == [2, 2, 3, 3]
```

Kernels that the body of another kernel calls work in the same way. A function without the
decorator has no type parameters, but it can ask a value for its `dtype`.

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
