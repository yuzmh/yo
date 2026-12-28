# Kernels and functions

A kernel is a Python function with the decorator `@yo.kernel`. It stores its results into its
arguments. Its body says what each element is, and Yo decides how to compute them.

```python
import yothon as yo


@yo.kernel
def scale(x, y, by):
    """Multiplies the elements of x by a number."""
    i = yo.axis(x.shape[0])
    y[i] = x[i] * by


dev = yo.device("cpu")
x = dev.array([1.0, 2.0, 3.0, 4.0])
y = dev.empty(4)

scale(x, y, 10.0)
assert y.tolist() == [10.0, 20.0, 30.0, 40.0]
```

## Axes

`yo.axis(n)` stands for all positions from 0 to below `n`. A value that is computed from an axis,
such as `x[i] * by`, has one number for each of its positions. A store runs for all positions of the
axes in it, in any order, on many threads and in vectors.

`yo.axes` makes several at once. Two axes of the same length are still two axes:

```python
@yo.kernel
def outer(x, y, out):
    i, j = yo.axes(*out.shape)
    out[i, j] = x[i] * y[j]


out = dev.empty((2, 3))
outer(dev.array([1.0, 2.0]), dev.array([1.0, 2.0, 3.0]), out)
assert out.tolist() == [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]
```

A position can be a formula of axes, or come from an array. See [Memory access](memory.md).

An axis on the right side that is not on the left one is an error, since it is not clear which of
its numbers to store. Use a [reduction](reductions.md):

```python
@yo.kernel
def wrong(x, y):
    i, j = yo.axes(4, 4)
    y[i] = x[i] * x[j]


try:
    wrong(x, y)
except yo.Error as error:
    print(error)
    assert "depends on an axis" in str(error)
```

## Statements

Statements take effect in their order: each one sees what those before it stored. Within one store,
all positions read the old elements first if they need them.

```python
@yo.kernel
def twice(x, y):
    y[...] = x + 1
    y[...] = y * y


twice(x, y)
assert y.tolist() == [4.0, 9.0, 16.0, 25.0]
```

`y[...]` is all of an array. Operators on whole arrays work as [tensors](tensors.md) do outside of
kernels. Yo joins such statements where it can, so splitting a formula into steps costs nothing.

## Functions that return

`@yo.func` returns new arrays instead of storing. A tuple returns several:

```python
@yo.func
def minmax(x):
    return x.min(), x.max()


low, high = minmax(x)
assert (low.item(), high.item()) == (1.0, 4.0)
```

A kernel that returns a value raises `TypeError`.

## Kernels in kernels

A call from the body of another kernel puts the body of the called one into the one that is
compiled. This works for `@yo.kernel`, `@yo.func` and plain Python functions:

```python
def square(v):
    return v * v


@yo.func
def length(x):
    return yo.sqrt(square(x).sum(-1))


@yo.kernel
def lengths(points, out):
    out[...] = length(points)


out = dev.empty(2)
lengths(dev.array([[3.0, 4.0], [6.0, 8.0]]), out)
assert out.tolist() == [5.0, 10.0]
```

## Arrays from outside

A body may use arrays that are no arguments. They become hidden arguments of the compiled kernel,
and are not copied into it. Python objects like numbers and lists become constants:

```python
table = dev.array([10.0, 20.0, 30.0])


@yo.func
def lookup(places):
    return table[places]


assert lookup(dev.array([2, 0])).tolist() == [30.0, 10.0]
```

Later calls use the same array, even if the name `table` stands for another one then.

## Compiled forms

Python runs the body once for each _form_. A form is fixed by:

- the types and the known lengths of the arrays;
- the values of the constants, which are arguments that are neither arrays nor annotated numbers;
- the types and lengths of the [type parameters](generics.md);
- the device.

The compiled code is kept, so a later call with the same form does not compile again.
`scale.clear()` forgets all forms, which is needed after a change of something that the body used
from outside.

## Compiling ahead

`compile` takes the arguments of a call, and compiles for them without running:

```python
ready = scale.compile(x, y, 10.0)
assert ready.args == [(yo.f32, (4,), False), (yo.f32, (4,), True)]

ready(x, y)
assert y.tolist() == [10.0, 20.0, 30.0, 40.0]
```

The result is a `Compiled` object. `args` has the type and the shape of each array, and whether the
kernel writes to it. `steps`, `temp_bytes` and `text` tell how it works; see [Debugging](debug.md).

## Saving

`save` returns the compiled kernel as bytes, and `dev.load` reads them:

```python
data = ready.save()
again = dev.load(data)
again(x, y)
```

They work with the same version of Yo and the same kind of device, and contain machine code: only
load what you trust. You rarely need this, as Yo keeps compiled kernels on disk by itself.

## Names and documentation

A kernel keeps the name and the docstring of its function. `scale.__name__` is `"scale"`, which is
also in error messages, and `scale.__wrapped__` is the original function.
