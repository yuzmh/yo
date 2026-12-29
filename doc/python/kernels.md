# Kernels

A kernel is a Python function with the decorator `@yo.kernel`. It stores into its arguments, or
[returns](#kernels-that-return) new arrays. Its body says what each element is, and Yo decides how
to compute them.

```python
import yothon as yo


@yo.kernel
def scale(x, y, by):
    """Multiplies the elements of x by a number."""
    i = yo.axis(x)
    y[i] = x[i] * by


dev = yo.device("cpu")
x = dev.array([1.0, 2.0, 3.0, 4.0])
y = dev.empty(4)

scale(x, y, 10.0)
assert y.tolist() == [10.0, 20.0, 30.0, 40.0]
```

A kernel is launched by a call. The arrays are on one device, and that is where it runs.

## Axes

An _axis_ stands for all positions from 0 to below a length. A value that is computed from an axis,
such as `x[i] * by`, has one number for each of its positions. A store runs for all positions of the
axes in it, in any order, on many threads and in vectors.

| Call            | Result                                                             |
| --------------- | ------------------------------------------------------------------ |
| `yo.axis(n)`    | an axis of the length `n`                                          |
| `yo.axis(x)`    | the same for the length of `x`, which has one axis                 |
| `yo.axes(n, m)` | a tuple with one axis for each length                              |
| `yo.axes(x)`    | one for each axis of `x`                                           |
| `yo.axes(x, 3)` | those of `x`, and one of the length 3. Arrays and lengths can mix. |

Two axes of the same length are still two axes:

```python
@yo.kernel
def outer(x, y, out):
    i, j = yo.axes(out)
    out[i, j] = x[i] * y[j]


out = dev.empty((2, 3))
outer(dev.array([1.0, 2.0]), dev.array([1.0, 2.0, 3.0]), out)
assert out.tolist() == [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]
```

A position can be a formula of axes, or come from an array. See [Memory access](memory.md).

An axis on the right side that is not on the left one is an error, since it is not clear which of
its numbers to store. Use a [reduction](reductions.md) or an [update](memory.md#updates):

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
everything on the right side is read before anything is written. So this reverses an array in place:

```python
@yo.kernel
def flip(x):
    i = yo.axis(x)
    x[i] = x[x.shape[0] - 1 - i]


z = dev.array([1.0, 2.0, 3.0])
flip(z)
assert z.tolist() == [3.0, 2.0, 1.0]
```

`y[...]` is all of an array. Operators on whole arrays work as [tensors](tensors.md) do outside of
kernels. Yo joins such statements where it can, so splitting a formula into steps costs nothing:

```python
@yo.kernel
def twice(x, y):
    y[...] = x + 1
    y[...] = y * y


twice(x, y)
assert y.tolist() == [4.0, 9.0, 16.0, 25.0]
```

A name for an argument stands for its memory, and sees later stores. An element or an operation is a
value, which keeps what it was. `x[...]` is the value of all elements now:

```python
@yo.kernel
def swap(x, y):
    old = x[...]
    x[...] = y
    y[...] = old


a, b = dev.ones(2), dev.zeros(2)
swap(a, b)
assert a.tolist() == [0.0, 0.0] and b.tolist() == [1.0, 1.0]
```

With `old = x`, the last line would store the new elements of `x`.

## Kernels that return

A kernel can return new arrays instead of storing. A tuple returns several, and `None` in it is left
out:

```python
@yo.kernel
def minmax(x):
    return x.min(), x.max()


low, high = minmax(x)
assert (low.item(), high.item()) == (1.0, 4.0)
```

A result may still depend on axes. It becomes an array with these axes, in the order in which
`yo.axes` made them:

```python
@yo.kernel
def matmul(a, b):
    i, j, k = yo.axes(a.shape[0], b.shape[1], b.shape[0])
    return yo.sum(a[i, k] * b[k, j], k)


assert matmul(dev.ones((2, 5)), dev.ones((5, 3))).shape == (2, 3)
```

`yo.bind(value, j, i)` makes the same tensor with an order that you choose, and is needed if you
want to go on with the tensor in the body.

A kernel can store and return as well.

## Calls that wait

If a kernel only returns one array, and stores into none of its arguments, a call does not have to
run at once. It is an operation like `+`, and [waits](tensors.md#lazy-expressions) until somebody
needs the elements. Then it becomes one kernel together with all that waits before it:

```python
@yo.kernel
def times(x, by):
    return x * by


@yo.kernel
def plus(x, by):
    return x + by


x = dev.array([1.0, 2.0, 3.0, 4.0])
y = plus(times(x, 2.0), 1.0) / 2  # nothing has run yet
assert y.tolist() == [1.5, 2.5, 3.5, 4.5]  # one kernel, which reads x once
```

| The kernel                                                           | A call                                          |
| -------------------------------------------------------------------- | ----------------------------------------------- |
| returns one array, whose elements come from the same positions       | waits, and joins what needs its result          |
| returns one array, with a sum, a loop, a variable or other positions | runs now, and joins what its arguments wait for |
| stores into an argument, or returns a tuple                          | runs now, after its arguments                   |
| has a [dynamic length](params.md#dynamic-lengths)                    | runs now, after its arguments                   |

The second line keeps loops such as `x = step(x)` short: a kernel that reads its neighbors, or that
adds up rows, would do more and more work again if it joined the next one.

- `y.eval()` runs what waits. Do this for a result that several others need. Without it, the first
  of them computes `y` as a part of itself, and `y` gets memory when the second one runs.
- A call has the elements that its arguments had at that time. A later store does not change it.
- Mistakes in types, shapes and annotations are raised by the call. One that only the compiler
  finds, such as a type that the device does not have, is raised when the result is needed.

## Memory for results

A result gets new memory. `out=` in a call gives it an array instead, which has the type and the
shape of the result. The call then runs at once, and returns this array:

```python
y = dev.empty(4)
for by in (2.0, 3.0):
    times(x, by, out=y)
assert y.tolist() == [3.0, 6.0, 9.0, 12.0]
```

For a kernel that returns a tuple, it is a tuple of arrays. An array may be an argument and `out=`
of the same call. If something still needs its old elements, it gets new memory.

A kernel with a parameter of the name `out` gets `out=` as this argument.

## Kernels in kernels

A call from the body of another kernel puts the body of the called one into the one that is
compiled. Plain Python functions work as well, and need no decorator:

```python
def square(v):
    return v * v


@yo.kernel
def length(x):
    return yo.sqrt(square(x).sum(-1))


@yo.kernel
def lengths(points, out):
    out[...] = length(points)


out = dev.empty(2)
lengths(dev.array([[3.0, 4.0], [6.0, 8.0]]), out)
assert out.tolist() == [5.0, 10.0]
```

Annotations of the inner kernel are checked, and there is no launch for it. `yo.in_kernel()` tells
whether a body runs now, for functions that do something else outside.

A result is the same in both cases: axes that the inner kernel made become those of the array that
it returns.

## Arrays from outside

A body may use arrays that are no arguments. They become hidden arguments of the compiled kernel,
and are not copied into it. Lists, numbers and arrays of NumPy become constants:

```python
table = dev.array([10.0, 20.0, 30.0])


@yo.kernel
def lookup(places):
    return table[places] + [0.0, 0.5]


assert lookup(dev.array([2, 0])).tolist() == [30.0, 10.5]
```

Later calls use the same array, even if the name `table` stands for another one then. Large tables
belong into an array: a constant is a part of the compiled code.

## Compiled forms

Python runs the body once for each _form_. A form is fixed by:

- the types and the known lengths of the arrays;
- the values of the constants, which are arguments that are neither arrays nor [annotated
  numbers](params.md#numbers-that-change);
- the types and lengths of the [type parameters](generics.md);
- the device.

The compiled code is kept, so a later call with the same form does not compile again. All else that
the body does in Python happens only then: `print` prints once, and a changed global variable has no
effect. `scale.clear()` forgets all forms, so that the next call runs the body again.

## Compiling ahead

`compile` takes the arguments of a call, and compiles for them without running:

```python
ready = scale.compile(x, y, 10.0)
assert ready.args == [(yo.f32, (4,), False), (yo.f32, (4,), True)]

ready(x, y)
assert y.tolist() == [10.0, 20.0, 30.0, 40.0]
```

The result is a `Compiled` object:

| Name           | Meaning                                                                           |
| -------------- | --------------------------------------------------------------------------------- |
| `c(*args)`     | runs it for the arrays, and the annotated numbers. Constants are not given again. |
| `c.args`       | for each array its type, its shape, and whether the kernel writes to it           |
| `c.steps`      | how many parts run one after another                                              |
| `c.temp_bytes` | the memory for results in between                                                 |
| `c.text`       | the kernel as MLIR                                                                |
| `c.asm`        | the machine code of all steps as assembly                                         |
| `c.save()`     | the compiled code as bytes                                                        |

It only takes arrays of exactly these types and shapes, and raises `yo.Error` for others. The
arguments of `compile` are only looked at: nothing is written to `y`.

## Saving

`save` returns the compiled kernel as bytes, and `dev.load` reads them:

```python
data = ready.save()
again = dev.load(data)
again(x, y)
```

They work with the same version of Yo and the same kind of device, and `dev.load` refuses others.
They contain machine code, so only load what you trust. You rarely need this, as Yo keeps compiled
kernels [on disk](../how/pipeline.md#caches) by itself.

## Names and documentation

A kernel keeps the name and the docstring of its function. `scale.__name__` is `"scale"`, which is
also in error messages, and `scale.__wrapped__` is the original function. A lambda works as well, as
in `yo.kernel(lambda x: x + 1)`.
