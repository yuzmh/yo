# Arrays and NumPy

An `Array` is memory of a device, with a shape and a type. The methods of a device make them:

```python
import numpy as np

import yothon as yo

dev = yo.device("cpu")
a = dev.array([[1.0, 2.0], [3.0, 4.0]])
b = dev.zeros((2, 2))
c = dev.arange(4, dtype="f32")

assert a.shape == (2, 2) and a.dtype == yo.f32 and a.size == 4
```

| Method                                     | The array has                                         |
| ------------------------------------------ | ----------------------------------------------------- |
| `dev.array(data, dtype=None)`              | the numbers of a list, a number, or an array of NumPy |
| `dev.empty(shape, dtype="f32")`            | any contents, which is right if a kernel fills it     |
| `dev.zeros(shape, dtype)`, `dev.ones(...)` | zeros or ones                                         |
| `dev.full(shape, value, dtype=None)`       | one number everywhere                                 |
| `dev.arange(start, stop, step, dtype)`     | numbers with equal distances, as `range` has them     |

A shape is a number or a tuple. `()` is an array without axes, which has one element.

## NumPy

`dev.array` copies an array of NumPy, in any layout, and keeps its type. So `float64` stays `f64`:

```python
x = dev.array(np.arange(6.0).reshape(2, 3))
assert x.dtype == yo.f64

y = x.numpy()
assert isinstance(y, np.ndarray) and y.shape == (2, 3)
```

`x.numpy()` is a copy. `np.asarray(x)` shows an array of the processor without one. Any other object
with a buffer works like an array of NumPy, and NumPy itself is optional.

## Reading elements

`x.tolist()` gives nested lists, and `x.item()` the number of an array with one element. `float(x)`,
`int(x)` and `bool(x)` do the same. All of these wait for the device.

## Another device

`x.to(device)` is a copy on another device. A kernel takes arrays of one device only.

## Without a copy

`dev.wrap` uses memory that something else owns: an array of NumPy that begins at a multiple of 64
bytes, or an address with a shape and a type.

```python
def aligned(count):
    whole = np.empty(count + 16, "f4")
    start = -whole.ctypes.data // 4 % 16
    return whole[start : start + count]


@yo.kernel
def double(x):
    x[...] = x * 2


dev = yo.device("cpu")
memory = aligned(4)
memory[:] = 1
double(dev.wrap(memory))
assert memory.tolist() == [2.0] * 4
```

For a GPU, the address is one of its own memory. It has to stay valid as long as the array.

`x.slice(first, count)` is some rows of an array, which share its memory. They begin at a multiple
of 64 bytes too:

```python
x = dev.zeros((64, 16))
double(x.slice(16, 8))
```

## Bytes

These copy bytes, and start no kernel:

```python
row = np.ones(16, "f4")
x.write(row, offset=64)
x.read(row, offset=0)
assert row.tolist() == [0.0] * 16

x.fill(0)
assert x.nbytes == 64 * 16 * 4
```

| Method                                             | Meaning                                    |
| -------------------------------------------------- | ------------------------------------------ |
| `x.write(source, offset=0)`                        | copy a buffer to the array, from a byte on |
| `x.read(target, offset=0)`                         | copy from the array to a buffer            |
| `x.copy_from(source, source_offset, offset, size)` | copy from another array of the device      |
| `x.fill(byte)`                                     | set all bytes                              |
| `x.ptr`, `x.nbytes`                                | the address on the device, and the size    |

`x.ptr` is right until the next write to `x`: if another array still needs the old elements, a write
goes to new memory.
