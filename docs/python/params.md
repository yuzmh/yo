# Parameters

Every parameter of a kernel has an annotation. The annotation says what kind of
argument the launch gives, and the kernel is compiled for it. There are three kinds:

| Annotation                    | Argument of a launch              | In the body                      |
| ----------------------------- | --------------------------------- | -------------------------------- |
| `yl.ptr(...)`                 | an array of the device            | indexed like a `Pointer`         |
| a type, such as `yl.i32`      | a number                          | a `Value`, a scalar of this type |
| `yl.scalar(yl.i32, min, max)` | a number, checked against a range | a `Value`, as above              |
| `yl.const`                    | a constant, given by keyword      | a Python object                  |

A type can also be left open, as in `def add[T](x: yl.ptr(T), a: T)`: see
[Type parameters](generics.md).

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def axpy(
    x: yl.ptr(yl.f32, yl.f64),
    y: yl.ptr(yl.f32, yl.f64, noalias=True, align=16),
    n: yl.scalar(yl.i32, min=0, max=8),
    a: yl.f32 = 2.0,
    K: yl.const = 3,
):
    i = yl.range(8)
    yl.store(y, i, x[i] * a + K, where=i < n)


dev = yo.device("ref")
x = dev.ones(8)
y = dev.zeros(8)
axpy[1](x, y, 5)
assert y.tolist() == [5.0] * 5 + [0.0] * 3
```

A parameter with a default value, such as `a: yl.f32 = 2.0` and `K: yl.const = 3`,
can be left out of a launch. Positional and keyword arguments both work, and a
keyword may not be given twice.

## Arrays: `yl.ptr`

`yl.ptr(*dtypes, noalias=False, align=1)` is an array. Its arguments are:

- The element types it accepts. `yl.ptr(yl.f32, yl.f64)` takes both. With no types,
  `yl.ptr()` takes an array of any type, and the kernel is compiled for each one.
- `noalias=True` states that the kernel writes no element that another array
  argument shares. Yo checks this at each launch. Without it, a launch whose
  arrays share memory gets a variant of its own, which is correct but may be slower.
- `align=n` states that the first element is aligned to `n` bytes. `n` must be a power of
  two, and at most 64. A launch with a misaligned array is an error.

Launches check the arguments. The errors are `TypeError` for a wrong type and
`ValueError` for a wrong value, and they say which parameter is wrong:

```python
@yl.kernel
def scale(x: yl.ptr(yl.f32, yl.f64, noalias=True, align=16), y: yl.ptr(noalias=True),
          n: yl.scalar(yl.i32, min=0, max=8)):
    i = yl.range(8)
    yl.store(y, i, x[i] * 2, where=i < n)


dev = yo.device("ref")
x, y = dev.ones(16), dev.ones(16)

try:
    scale[1](x, y, 9)
except ValueError as error:
    print(error)
    assert "`n`: 9 is not from 0 to 8" in str(error)

try:
    scale[1](dev.ones(8, yl.i32), y, 8)
except TypeError as error:
    print(error)
    assert "`x` takes f32 or f64, not i32" in str(error)
```

A launch that passes the same memory as `x` and `y` in the example above is an
error with `yo.Error`, since they overlap and `y` is `noalias`. A slice of an array
shares its memory with it, so `x[1:]` overlaps `x`.

## Numbers: a type or `yl.scalar`

A parameter annotated with a type takes a Python number or a NumPy number. It is
converted to the type, and it is an error if the number does not fit: an integer
argument of 16 for `yl.u4` gives `OverflowError`, and a fraction for an integer type
gives `TypeError`.

`yl.scalar(dtype, min=None, max=None)` is the same, and it also checks the range at
each launch. The compiler relies on these bounds. Only integer types can have them. The
type may be a [type parameter](generics.md), as in `yl.scalar(T, min=0)`, and
`yl.Vec(yl.f32, 3)` takes a tuple with three numbers.

## Constants: `yl.const`

A constant is a value that the kernel is specialized for. It is passed by keyword,
and every different value makes a variant:

```python
@yl.kernel
def ramp(y: yl.ptr(yl.i32), B: yl.const):
    y[yl.range(B)] = yl.iota(B)


dev = yo.device("ref")
y = dev.empty(8, yl.i32)
ramp[1](y, B=8)
assert y.tolist() == list(range(8))
```

The value must be hashable, so that Yo can find the variant. Numbers, booleans and
tuples work. A list does not, and it raises `TypeError` with "unhashable". A constant can be any object in the body of the
kernel, including a Python function, which is how a kernel takes an operation as an
argument:

```python
@yl.kernel
def apply(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), f: yl.const, B: yl.const):
    i = yl.range(B)
    y[i] = f(x[i])


dev = yo.device("ref")
x = dev.array([1.0, 4.0, 9.0, 16.0])
y = dev.empty(4)
apply[1](x, y, yl.sqrt, B=4)
assert y.tolist() == [1.0, 2.0, 3.0, 4.0]
```

## Ranges for numbers

`yl.scalar` with `min` and `max` lets the compiler assume the range. Use it for
loop counts and sizes that are known to be small:

```python
@yl.kernel
def count(x: yl.ptr(yl.i32), n: yl.scalar(yl.i32, min=0, max=64)):
    total = yl.i32(0)
    for k in yl.loop(n):
        total = total + x[k]
    x[0] = total


dev = yo.device("ref")
x = dev.array(list(range(64)), yl.i32)
count[1](x, 4)
```

Launches check `min` and `max`, and a number outside of them is an error.

## Names

A kernel has the parameter names of its function. Keyword arguments at a launch use
those names: `axpy[1](x, y, 5, a=1.5)`. Each parameter is checked before anything
reaches the device, so an error never leaves a kernel half-run.
