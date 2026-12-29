# Arrays and NumPy

An `Array` is memory of a device, with a shape and a type. The methods of a device make them:

```python
import numpy as np

import yothon as yo

dev = yo.device("cpu")
a = dev.array([[1.0, 2.0], [3.0, 4.0]])
b = dev.zeros((2, 2))
c = dev.arange(4, dtype="f32")

assert a.shape == (2, 2) and a.dtype == yo.f32
assert a.ndim == 2 and a.size == 4 and a.nbytes == 16 and len(a) == 2
```

| Method                                     | The array has                                                      |
| ------------------------------------------ | ------------------------------------------------------------------ |
| `dev.array(data, dtype=None)`              | the numbers of a list, a number, another array or a buffer         |
| `dev.empty(shape, dtype="f32")`            | any contents, which is right if a kernel fills it                  |
| `dev.zeros(shape, dtype)`, `dev.ones(...)` | zeros or ones                                                      |
| `dev.full(shape, value, dtype=None)`       | one number everywhere. It gives the type if there is none.         |
| `dev.eye(n, dtype="f32")`                  | a matrix with ones on its diagonal                                 |
| `dev.arange(start, stop, step, dtype)`     | numbers with equal distances, as `range` has them, also for floats |
| `dev.linspace(start, stop, count, dtype)`  | `count` numbers, with `start` and `stop` as the first and the last |

A shape is a number, a tuple or a list. `()` is an array without axes, which has one element. An
array has at most 8 axes, and each length is at least 1: arrays without elements are an error.

An array instead of a shape gives its shape and its type:

```python
d = dev.zeros(a)
e = dev.empty(a, "i8")
assert d.dtype == "f32" and e.shape == (2, 2) and e.dtype == "i8"
```

Rows follow each other in memory, and the last axis is contiguous.

## NumPy

`dev.array` copies an array of NumPy, in any layout, and keeps its type. So `float64` stays `f64`,
which is slower than `f32`, and on a GPU much slower. Give a type to change that:

```python
x = dev.array(np.arange(6.0).reshape(2, 3))
assert x.dtype == "f64"
assert dev.array(np.arange(6.0), "f32").dtype == "f32"

y = x.numpy()
assert isinstance(y, np.ndarray) and y.shape == (2, 3)
```

`x.numpy()` is a copy. Types that NumPy does not have become the next one that it has: `bf16`
becomes `float32`, and `u4` `uint8`. `np.asarray(x)` shows an array of the processor without a copy,
and cannot be written.

Any other object with a buffer works like an array of NumPy, such as `array.array` or a
`memoryview`. NumPy itself is optional: only `numpy()` needs it. Complex numbers, strings and
numbers with swapped bytes raise `TypeError`.

An operator with an array of NumPy on either side gives an array of Yo.

## Reading elements

| Expression                      | Result                                                            |
| ------------------------------- | ----------------------------------------------------------------- |
| `x.tolist()`                    | nested lists, or a number if there are no axes                    |
| `x.item()`                      | the number of an array with one element. More raise `ValueError`. |
| `float(x)`, `int(x)`, `bool(x)` | the same, converted                                               |
| `for row in x`                  | the elements of the first axis                                    |
| `print(x)`                      | the elements, or the type and shape if there are more than 1000   |

All of these compute the array if it is [lazy](tensors.md#lazy-expressions), and wait for the
device. Each `item()` on a GPU is a transfer, so read a whole array at once instead of its elements
in a loop.

`x == y` compares elements. So `x in [y]` and `if x == y` are only right for one element; use
`(x == y).all()`.

## Views

`x.view` is the same memory as another type or shape. Nothing is copied:

```python
x = dev.array([1.0, 2.0])
assert x.view("u32").tolist() == [0x3F800000, 0x40000000]
assert x.view("u8").shape == (8,)

bits = dev.ones((4, 128), "u1")
assert bits.view("u64").shape == (4, 2)
```

- `x.view(dtype)` changes the length of the last axis, so that the bits stay the same. It raises
  `ValueError` if they do not divide.
- `x.view(dtype, shape, offset)` has a shape of its own, from a byte on. This byte is a multiple of
  64, and the view must not reach out of the memory.
- A part such as `x[first : first + count]` has no such limits, but is computed.

`x[None]`, `x[:]`, `reshape`, `squeeze` and a `transpose` that only moves axes of length 1 are views
too if `x` is computed, as all elements keep their order.

Views save a copy for _reading_. They are values like all other arrays, so a write to a view does
not change `x`, and a write to `x` does not change a view. The one that is written gets new memory
then:

```python
x = dev.zeros((64, 16))
part = x.view(shape=(8, 16), offset=16 * 64)  # 8 rows, after 16 of 64 bytes each
part[...] = 1
assert part.sum().item() == 128 and x.sum().item() == 0
```

To change a part of `x`, write `x[16:24] = 1`, or give `x` to a kernel.

## Memory of others

`dev.wrap` uses memory that something else owns: an array of NumPy that begins at a multiple of 64
bytes, or an address with a shape and a type.

```python
def aligned(count):
    whole = np.empty(count + 16, "f4")
    start = -whole.ctypes.data // 4 % 16
    return whole[start : start + count]


@yo.jit
def double(x):
    x[...] = x * 2


dev = yo.device("cpu")
memory = aligned(4)
memory[:] = 1
double(dev.wrap(memory))
assert memory.tolist() == [2.0] * 4
```

- Memory with another alignment, or with gaps between its elements, is an error.
- For a GPU, the address is one of its own memory: `dev.wrap(address, shape, dtype)`.
- A buffer is kept alive by the array. Memory behind an address has to stay valid as long as the
  array.
- A write goes to this memory only if no other array still needs the old elements. After
  `y = w + 1`, call `y.eval()` before you write to `w`.

## Copies

`x.copy()` is a copy on the same device, and `x.to(device)` one on another device. If the device is
the same, `to` returns `x`. Arrays of two devices never meet in an operation or a kernel, and
nothing is copied behind your back. This raises `ValueError`, which names both devices:

```python
other = yo.device("cpu", threads=1)
try:
    dev.ones(4) + other.ones(4)
except ValueError as error:
    print(error)

assert (dev.ones(4) + other.ones(4).to(dev)).tolist() == [2.0] * 4
```

These copy bytes between memory and a buffer of Python:

```python
x = dev.zeros((64, 16))
row = np.ones(16, "f4")
x.write(row, offset=64)
x.read(row, offset=0)
assert row.tolist() == [0.0] * 16 and x[1].sum().item() == 16

x.fill(0)
assert x.nbytes == 64 * 16 * 4
```

| Method                                             | Meaning                                    |
| -------------------------------------------------- | ------------------------------------------ |
| `x.write(source, offset=0)`                        | copy a buffer to the array, from a byte on |
| `x.read(target, offset=0)`                         | copy from the array until a buffer is full |
| `x.copy_from(source, source_offset, offset, size)` | copy from another array of the device      |
| `x.fill(byte)`                                     | set all bytes to a number from 0 to 255    |
| `x.ptr`, `x.nbytes`                                | the address on the device, and the size    |

Bytes that reach out of the array raise `yo.Error`. The copies are done in order with all kernels,
and `read` waits for them.

`x.ptr` is right until the next write to `x`, since that may go to new memory.
