# Arrays and NumPy

An `Array` holds elements on a device, with a shape and a type. Make arrays with the
device:

| Method                          | Result                                                   |
| ------------------------------- | -------------------------------------------------------- |
| `dev.array(data, dtype=None)`   | a copy of `data`: NumPy arrays, buffers, or nested lists |
| `dev.empty(shape, dtype)`       | an array with undefined contents                         |
| `dev.zeros(shape, dtype)`       | an array of zeros                                        |
| `dev.ones(shape, dtype)`        | an array of ones                                         |
| `dev.full(shape, value, dtype)` | an array with `value` everywhere                         |

`dtype` defaults to `f32` for `zeros`, `ones` and `empty`. `full` takes the type of its
value, so `full(3, 1)` is `i32`, and `dev.array` that of the data. Python numbers give `f32`
for floats, `i32` for integers and `u1` for Booleans. A number that the type cannot hold is
an error, and floats are rounded to the type.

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
may be `-1`. The elements of a transposed array or a slice with gaps are copied for it.
`flatten()` gives a one-dimensional array, and `expand_dims(axis)` and `squeeze(axis)`
add and remove axes of length 1. `transpose(*axes)` gives the axes in another order, or without
arguments in the opposite one, as `x.T` does. `broadcast_to(*shape)` repeats axes of length 1.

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

`x.fill(value)` gives every element the same number, and `x.write(data)` replaces them by a NumPy
array or nested lists of the same shape. [Tensors](tensors.md#selecting-elements) has all kinds of
indices.

Memory lives as long as an array or a view of it is used. `x.free()` gives up `x` before that: using
it afterwards raises `ValueError`, while its views and running kernels keep the memory.

## Copying

`copy()` gives an array of its own. `astype(dtype)` converts the elements to another type, and
also gives an array of its own if the array has that type already. `to(device)` copies to
another device.

## NumPy

`numpy()` copies the elements to a NumPy array, after all work that the device has started.
On `cpu`, two ways give a NumPy array that shares the memory:

- `numpy(copy=False)` gives one that can be written. It raises `BufferError` if the memory cannot be
  shared, as on other devices.
- `np.asarray(x)` gives one that can only be read, unless `numpy(copy=False)` has shared the memory
  before. Where the memory cannot be shared, it is a copy.

Call `dev.sync()` before you read such an array after another launch.

```python
x = yo.device("ref").array([[1.0, 2.0], [3.0, 4.0]])
np.testing.assert_array_equal(x.numpy(), np.array([[1.0, 2.0], [3.0, 4.0]]))
```

Some types have no NumPy equivalent. They become the nearest one, which is always a copy:

| Yo type    | NumPy type |
| ---------- | ---------- |
| `u1`       | `bool`     |
| `u2`, `u4` | `uint8`    |
| `bf16`     | `float32`  |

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
