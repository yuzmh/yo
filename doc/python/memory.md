# Memory access

An element of an array is read with `x[i]` and written with `x[i] = v`. A position is an axis, a
number, or a formula of both. It counts elements, not bytes.

```python
import yothon as yo


@yo.kernel
def blur(x, y):
    n = x.shape[0]
    i = yo.axis(n)
    left, right = yo.max(i - 1, 0), yo.min(i + 1, n - 1)
    y[i] = (x[left] + x[i] + x[right]) / 3


dev = yo.device("cpu")
x = dev.array([3.0, 0.0, 3.0, 6.0])
y = dev.empty(4)
blur(x, y)
assert y.tolist() == [2.0, 2.0, 3.0, 5.0]
```

## Out of bounds

Yo knows the least and the greatest value of a formula, and checks them when it compiles. So
`x[i + 1]` for all elements is an error, and `yo.min(i + 1, n - 1)` is not:

```python
@yo.kernel
def shift(x, y):
    i = yo.axis(x.shape[0])
    y[i] = x[i + 1]


try:
    shift(x, y)
except yo.Error as error:
    print(error)
    assert "reaches position 4" in str(error)
```

A known number counts from the end if it is negative, as in Python: `x[-1]` is the last element. A
formula does not: `x[i - 1]` for `i` 0 is out of bounds.

Positions that come from the elements of an array are **not checked**, as that would cost time in
every access. They have to stay inside.

## Gather

A position can be read from an array of integers:

```python
@yo.kernel
def take(x, places, y):
    i = yo.axis(places.shape[0])
    y[i] = x[places[i]]


y = dev.empty(3)
take(x, dev.array([3, 3, 0]), y)
assert y.tolist() == [6.0, 6.0, 3.0]
```

## Stores with a condition

`yo.store` writes only where a condition is true, and leaves the other elements as they are:

```python
@yo.kernel
def clip(x, y):
    i = yo.axis(x.shape[0])
    yo.store(y[i], 4.0, where=x[i] > 4)


y = x.copy()
clip(x, y)
assert y.tolist() == [3.0, 0.0, 3.0, 4.0]
```

`yo.where(condition, a, b)` chooses between two values, and computes both.

## Updates

`+=` adds to an element. Many positions may lead to the same one, which then gets all of them.
Nothing gets lost between threads:

```python
@yo.kernel
def count(x, bins):
    i = yo.axis(x.shape[0])
    bins[x[i]] += 1


bins = dev.zeros(4, "i32")
count(dev.array([0, 1, 1, 3, 1, 0]), bins)
assert bins.tolist() == [2, 3, 0, 1]
```

`yo.update` has the other operations: `"add"`, `"mul"`, `"min"`, `"max"`, `"and"`, `"or"` and
`"xor"`. It takes a condition too:

```python
@yo.kernel
def highest(x, group, best):
    i = yo.axis(x.shape[0])
    yo.update("max", best[group[i]], x[i], where=x[i] > 0)


best = dev.zeros(2)
highest(dev.array([1.0, 5.0, 2.0, -1.0]), dev.array([0, 1, 0, 1]), best)
assert best.tolist() == [2.0, 5.0]
```

A plain store to the same element from several positions leaves one of the values. Which one is not
certain.

## Whole arrays and parts

`y[...] = v` stores a tensor of the same shape, or one number everywhere. Slices with known bounds
select a part:

```python
@yo.kernel
def border(x):
    x[0, :] = 0
    x[-1, :] = 0
    x[1:-1, 1:-1] = 2


x = dev.ones((4, 4))
border(x)
assert x.tolist() == [[0.0] * 4, [1.0, 2.0, 2.0, 1.0], [1.0, 2.0, 2.0, 1.0], [0.0] * 4]
```

The right side is read before the left side is written, so `x[1:] = x[:-1]` moves all elements by
one.

An array without axes has one element: `x[()]` reads it, and `x[...] = v` writes it.

## Variables

`yo.var(shape, dtype)` is memory for one call. Its elements can be anything at first. Variables come
before the loops that use them:

```python
@yo.kernel
def smooth(x, passes):
    old = yo.var(x.shape)
    i = yo.axis(x.shape[0] - 2)
    for _ in yo.loop(passes):
        old[...] = x
        x[i + 1] = (old[i] + old[i + 2]) / 2


x = dev.array([0.0, 8.0, 0.0, 8.0, 0.0])
smooth(x, 2)
assert x.tolist() == [0.0, 4.0, 0.0, 4.0, 0.0]
```

Results in between do not need one: use a Python variable, and Yo decides whether they need memory.
