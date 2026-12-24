# Arrays and NumPy

An `Array` holds elements on a device, with a shape and a type. Make arrays with the
device:

| Method                              | Result                                                    |
|-------------------------------------|-----------------------------------------------------------|
| `dev.array(data, dtype=None)`       | a copy of `data`: NumPy arrays, buffers, or nested lists  |
| `dev.empty(shape, dtype)`           | an array with undefined contents                          |
| `dev.zeros(shape, dtype)`           | an array of zeros                                         |
| `dev.ones(shape, dtype)`            | an array of ones                                          |
| `dev.full(shape, value, dtype)`     | an array with `value` everywhere                          |

`dtype` defaults to `f32` for `zeros`, `ones` and `empty`. `full` takes the type of its
value, so `full(3, 1)` is `i32`. `dev.array` takes the type of the data. Lists have `f32` for floats, `i32` for integers and `u1` for
Booleans. A number that the type cannot hold is an error, and floats are rounded to
the type.

```python
import numpy as np
import yothon as yo
import yothon.lang as yl

dev = yo.device("ref")
assert dev.array([1, 2, 3]).dtype == yl.i32
assert dev.array([1.5, 2.0]).dtype == yl.f32
assert dev.array([True, False]).dtype == yl.u1
assert dev.array(np.arange(3, dtype=np.float64)).dtype == yl.f64
assert dev.array([1, 2], dtype=yl.u8).dtype == yl.u8
```

The `shape` argument is a number or a sequence of numbers: `dev.zeros(4)` and
`dev.zeros((2, 3))` are both valid.

## Shape, type and size

```python
x = dev.zeros((2, 3, 4), yl.i16)
assert x.shape == (2, 3, 4)
assert x.ndim == 3
assert x.size == 24
assert x.nbytes == 48
assert x.dtype == yl.i16
```

`nbytes` is the size in bytes. Elements of less than a byte are packed, as described in
[Narrow types](narrow.md).

`reshape(...)` gives the same elements in another shape, sharing memory. One extent
may be `-1`. `flatten()` gives a one-dimensional array, and `expand_dims` and `squeeze`
add and remove axes of length 1.

```python
x = dev.arange(6)
assert x.reshape(2, -1).shape == (2, 3)
assert x.reshape(2, 3).flatten().shape == (6,)
```

## Views share memory

Slices and other views of an array share its memory. A write through one of them shows
in all of them:

```python
x = dev.array([1.0, 2.0, 3.0, 4.0])
x[1:3] = 0.0
assert x.tolist() == [1.0, 0.0, 0.0, 4.0]

first_two = x[:2]
first_two.fill(9.0)
assert x.tolist() == [9.0, 9.0, 0.0, 4.0]
```

Memory lives as long as an array or a view of it is used. `free()` gives the memory
back at once, and nothing may use the array after that.

## Copying

`copy()` gives an array of its own. `astype(dtype)` converts the elements to another
type, which is a new array. `to(device)` copies to another device.

## NumPy

`numpy()` copies the elements to a NumPy array, after all work that the device has
started. `np.asarray(x)` and `numpy(copy=False)` give a NumPy array that shares the
memory of a CPU array. Use the shared form only on a CPU device, and wait for the work
on the array to finish before you read it.

```python
x = yo.device("ref").array([[1.0, 2.0], [3.0, 4.0]])
np.testing.assert_array_equal(x.numpy(), np.array([[1.0, 2.0], [3.0, 4.0]]))
```

Some types have no NumPy equivalent. They become the nearest one:

| Yo type     | NumPy type |
|-------------|------------|
| `u1`        | `bool`     |
| `u2`, `u4`  | `uint8`    |
| `bf16`      | `float32`  |

`tolist()` gives nested Python lists, and `item()` gives the one element of an array of
one element.

## Files

`save(path)` writes an array in the `.npy` format of NumPy, and `dev.load(path)` reads one.
Types that NumPy lacks are stored wider: `u2` and `u4` as `u8`, and `bf16` as `f32`.

```python
import pathlib
import tempfile

with tempfile.TemporaryDirectory() as folder:
    path = pathlib.Path(folder) / "x.npy"
    dev.arange(4).save(path)
    assert np.load(path).tolist() == [0, 1, 2, 3]
    assert dev.load(path).tolist() == [0, 1, 2, 3]
```

## Printing

`repr` shows the first and last elements of each axis, with the type and the device.
Large arrays are abbreviated with `...`.

## Example: k-means without a kernel

This example finds three clusters with arrays alone. Each step computes the distance
from every point to every guess, picks the nearest one, and moves each guess to the
mean of its points. Yo fuses each step into kernels, and no kernel is written by hand.

```python
import yothon as yo
import yothon.lang as yl

dev = yo.device("cpu")

# Three clouds of points.
centers = dev.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
kind = dev.integers(3000, 0, 3, seed=1)
points = centers[kind] + dev.normal((3000, 2), seed=2)

guess = dev.array([[1.0, 1.0], [5.0, 1.0], [1.0, 5.0]])

for _ in range(10):
    # Each row is a point, and each column a cluster.
    distance = ((points[:, None] - guess) ** 2).sum(axis=2)
    nearest = distance.argmin(axis=1)

    member = (nearest[:, None] == dev.arange(3)).astype(yl.f32)
    guess = (member.T @ points) / member.sum(axis=0)[:, None].maximum(1)

print(sorted(tuple(round(v) for v in row) for row in guess.tolist()))
```

The output is the three centers, close to `(0, 0)`, `(0, 8)` and `(8, 0)`, in some order.
