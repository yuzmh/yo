# Memory access

An element of an array is read with `x[i]` and written with `x[i] = v`. A position is an axis, a number, or a formula of both. It counts elements, not bytes.

```python
import yothon as yo


@yo.kernel
def pairs(x, y):
    i = yo.axis(y)
    y[i] = x[2 * i] + x[2 * i + 1]


dev = yo.device("cpu")
x = dev.array([3.0, 0.0, 3.0, 6.0])
y = dev.empty(2)
pairs(x, y)
assert y.tolist() == [3.0, 9.0]
```

## Out of bounds

Yo knows the least and the greatest value of a formula with `+`, `-` and `*`, and checks them when it compiles, or at the launch for a [dynamic length](params.md#dynamic-lengths). So `x[i + 1]` for all elements is an error:

```python
@yo.kernel
def shift(x, y):
    i = yo.axis(x)
    y[i] = x[i + 1]


try:
    shift(x, x.copy())
except yo.Error as error:
    print(error)
    assert "reaches position 4" in str(error)
```

| Position                                                 | Checked                                        |
| -------------------------------------------------------- | ---------------------------------------------- |
| a number, as `x[5]`                                      | yes, `IndexError`. `x[-1]` is the last element. |
| `+`, `-`, `*` of axes and numbers                        | yes, `yo.Error`. Negative ones do not count from the end. |
| others, as `i // 2`, `i % n`, `yo.min(i, 3)`             | no                                             |
| elements of an array, as `x[places[i]]`                  | no                                             |

A position that is not checked and wrong reads or writes other memory, and can stop the process.

## Next to an array

`x.at(...)` reads an element that may be out of bounds. `edge` says what is there:

```python
@yo.func
def blur(x, edge):
    i = yo.axis(x)
    return (x.at(i - 1, edge=edge) + x[i] + x.at(i + 1, edge=edge)) / 3


x = dev.array([3.0, 0.0, 3.0, 6.0])
assert blur(x, "clamp").tolist() == [2.0, 2.0, 3.0, 5.0]
assert blur(x, "wrap").tolist() == [3.0, 2.0, 3.0, 4.0]
assert blur(x, 0).tolist() == [1.0, 2.0, 3.0, 3.0]
```

| `edge`      | `x.at(-1)` reads            | For                                             |
| ----------- | --------------------------- | ----------------------------------------------- |
| `"clamp"`   | `x[0]`, the closest element | images. This is the default.                    |
| `"wrap"`    | `x[n - 1]`                  | grids whose sides are joined. Any distance.     |
| `"reflect"` | `x[1]`, as in a mirror      | signals. Up to `n - 1` positions outside.       |
| a number    | the number itself           | zeros around a matrix                           |

There may be fewer positions than axes, and the others follow whole. It works outside of kernels too, with an array of positions. There is nothing like it for stores: use a condition.

## Gather

A position can be read from an array of integers:

```python
@yo.kernel
def take(x, places, y):
    i = yo.axis(places)
    y[i] = x[places[i]]


y = dev.empty(3)
take(x, dev.array([3, 3, 0]), y)
assert y.tolist() == [6.0, 6.0, 3.0]
```

## Stores with a condition

`yo.store` writes only where a condition is true, and leaves the other elements as they are:

```python
@yo.kernel
def limit(x):
    i = yo.axis(x)
    yo.store(x[i], 4.0, where=x[i] > 4)


y = x.copy()
limit(y)
assert y.tolist() == [3.0, 0.0, 3.0, 4.0]
```

For whole arrays, `x[x > 4] = 4.0` does the same. `yo.where(condition, a, b)` chooses between two values, and computes both.

A stored value is converted to the type of the memory: any integer to any other, by its lower bits, and integers to floats. A float for an integer raises `TypeError`, so that nothing is rounded by accident; use `astype`.

## Updates

`+=` adds to an element. Many positions may lead to the same one, which then gets all of them. Nothing gets lost between threads:

```python
@yo.kernel
def count(x, bins):
    i = yo.axis(x)
    bins[x[i]] += 1


bins = dev.zeros(4, "i32")
count(dev.array([0, 1, 1, 3, 1, 0]), bins)
assert bins.tolist() == [2, 3, 0, 1]
```

`+=`, `-=`, `*=`, `&=`, `|=` and `^=` are updates. `/=`, `//=`, `%=` and `**=` read the element, compute and store, which is only right if each position occurs once.

`yo.update` has the other operations: `"add"`, `"mul"`, `"min"`, `"max"`, `"and"`, `"or"` and `"xor"`. It takes a condition too:

```python
@yo.kernel
def highest(x, group, best):
    i = yo.axis(x)
    yo.update("max", best[group[i]], x[i], where=x[i] > 0)


best = dev.zeros(2)
highest(dev.array([1.0, 5.0, 2.0, -1.0]), dev.array([0, 1, 0, 1]), best)
assert best.tolist() == [2.0, 5.0]
```

The value of an update may depend on axes that the place does not have: all of them are combined. So `y[i, j] += a[i, k] * b[k, j]` adds a product of matrices to `y`. The order is not certain, so the last digits of a sum of floats can differ.

A plain store to the same element from several positions leaves one of the values. Which one is not certain.

## Whole arrays and parts

`y[...] = v` stores a tensor that extends to the shape, or one number everywhere. Slices select a part:

```python
@yo.kernel
def border(x):
    x[0] = 0
    x[-1] = 0
    x[1:-1, 1:-1] = 2


x = dev.ones((4, 4))
border(x)
assert x.tolist() == [[0.0] * 4, [1.0, 2.0, 2.0, 1.0], [1.0, 2.0, 2.0, 1.0], [0.0] * 4]
```

The right side is read before the left side is written, so `x[1:] = x[:-1]` moves all elements by one. The bounds of a slice are numbers that Python knows. All keys are listed in [Tensors](tensors.md#elements-and-parts).

An array without axes has one element. It can be used like a number, and `x[...] = v` writes it.

## Variables

`yo.var` is memory for one call:

| Call                      | Memory                                                                    |
| ------------------------- | ------------------------------------------------------------------------- |
| `yo.var(shape)`           | elements of `f32`, which can be anything at first                         |
| `yo.var(shape, "i32")`    | the same with a type                                                      |
| `yo.var(x)`               | the type, the shape and the elements that the value `x` has now           |
| `yo.var(yo.i32(0))`       | one number, which begins with 0                                           |

```python
@yo.kernel
def smooth(x, passes):
    old = yo.var(x)
    i = yo.axis(x.shape[0] - 2)
    for _ in yo.loop(passes):
        x[i + 1] = (old[i] + old[i + 2]) / 2
        old[...] = x


x = dev.array([0.0, 8.0, 0.0, 8.0, 0.0])
smooth(x, 2)
assert x.tolist() == [0.0, 4.0, 0.0, 4.0, 0.0]
```

Variables come before the loops that use them, or this raises `yo.Error`. Results in between do not need one: use a Python variable, and Yo decides whether they need memory.
