# Parameters

The arguments of a kernel are arrays, numbers that change, and constants. Annotations are optional:
they check an argument, or say that something may change without compiling again.

```python
import yothon as yo


@yo.kernel
def blend(x: yo.f32["n", 3], y: yo.f32["n", 3], t: yo.f32, power=2):
    y[...] = x**power * t


dev = yo.device("cpu")
for n in (1, 2, 5):
    x, y = dev.full((n, 3), 2.0), dev.empty((n, 3))
    blend(x, y, n / 4)
    assert y[0].tolist() == [n, n, n]
```

All three calls use one compiled kernel. The lengths and `t` change, and `power` stays the same.

| Annotation                 | The argument is                                          |
| -------------------------- | -------------------------------------------------------- |
| none                       | an array of any type and shape, or a constant            |
| `x: yo.f32["n", 3]`        | an array of `f32`, with a dynamic length and a known one |
| `x: yo.f32[()]`            | an array of `f32` without axes                           |
| `x: yo.Array[yo.f32, ...]` | an array of `f32` with any shape                         |
| `x: yo.Array[T, "n"]`      | an array with a [type parameter](generics.md)            |
| `t: yo.f32`                | a number that may change                                 |

An array with another type raises `TypeError`, and one with another length `ValueError`. Nothing is
converted for you.

## Numbers that change

`t: yo.f32` is a number. Each call sends its value to the compiled kernel. An array without axes is
not a number: annotate it as `yo.f32[()]`.

```python
@yo.kernel
def add(x, n: yo.i32):
    x[...] = x + n


x = dev.zeros(4, "i32")
for n in range(10):
    add(x, n)
assert x.tolist() == [45] * 4
```

## Constants

Any other argument that is no array is a constant: a number, a string, a function or a tuple. Its
value is a part of the compiled form, so that the compiler can use it, and the body can use it in
Python:

```python
@yo.kernel
def apply(x, y, f, times):
    v = x
    for _ in range(times):
        v = f(v)
    y[...] = v


x, y = dev.array([1.0, 16.0]), dev.empty(2)
apply(x, y, yo.sqrt, 2)
assert y.tolist() == [1.0, 2.0]
```

Each new value compiles again. Use a constant for what decides the shape of the code, and an
annotated number for what changes often.

## Dynamic lengths

A name in quotes is a length that may change. The same name is the same length everywhere:

```python
@yo.func
def dot(x: yo.f32["n"], y: yo.f32["n"]):
    return yo.sum(x * y)


for n in (10, 1000):
    assert dot(dev.ones(n), dev.ones(n)).item() == n

try:
    dot(dev.ones(3), dev.ones(4))
except yo.Error as error:
    print(error)
```

In the body, `x.shape[0]` is this length. It works wherever a length does, also as `n + 1` or
`n - 1`, and as a number to compute with:

```python
@yo.kernel
def ramp(x: yo.f32["n"]):
    n = x.shape[0]
    i = yo.axis(n)
    x[i] = yo.f32(i) / yo.f32(n - 1)


x = dev.empty(5)
ramp(x)
assert x.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
```

Known lengths make faster code, and dynamic ones fewer compiled kernels. Only leave those open that
change: `"n"` rows of 64 known columns are better than `"n"` rows of `"m"` columns.

## Any number of arrays

`*args` takes several arrays, and every number of them is another form:

```python
@yo.kernel
def total(out, *parts):
    out[...] = sum(parts)


out = dev.empty(3)
total(out, dev.ones(3), dev.ones(3), dev.ones(3))
assert out.tolist() == [3.0] * 3
```

Arguments can also be given by name, and have defaults, as in any function.
