# yothon

The package `yothon` has devices, arrays and tuning. The language of kernels is in
[`yothon.lang`](lang.md).

```python
import yothon as yo
import yothon.lang as yl
```

## Opening a device

| Name     | Signature                                 | Meaning                                                                                                                                                                                                                                                                  |
| -------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `device` | `device(name="ref", *, level="balanced")` | Opens a device. `name` is `"ref"`, `"cpu"` or `"rocm"`, and `"rocm:1"` is the second GPU. `level` is `"none"`, `"balanced"` or `"max"`; see [Devices and levels](../../python/devices.md). The same name and level give the same device. An unknown name raises `Error`. |
| `Device` | class                                     | A device. It holds arrays and runs kernels. It stays open while it, one of its arrays or a kernel for it exists.                                                                                                                                                         |
| `Error`  | `class Error(RuntimeError)`               | The error of a device and of a launch, for example an out-of-bounds access on `ref`, or an error of a kernel.                                                                                                                                                            |

```python
dev = yo.device("cpu", level="max")
```

## Device

Properties:

| Property      | Type               | Meaning                                                                   |
| ------------- | ------------------ | ------------------------------------------------------------------------- |
| `name`        | `str`              | The name that opened the device                                           |
| `description` | `str`              | What the device is, such as its processor                                 |
| `kind`        | `"cpu"` or `"gpu"` | The kind of the device. `"gpu"` is for devices whose groups have threads. |
| `max_threads` | `int`              | The most threads that a group of a kernel may have                        |

Methods that make new arrays. Each one returns an `Array` on the device. `shape` is a number
or a sequence of numbers.

| Method     | Signature                                                    | Meaning                                                                                                                                                     |
| ---------- | ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `array`    | `array(data, dtype=None)`                                    | A copy of `data`: a NumPy array, a buffer, or nested lists of numbers. Without `dtype` it takes the type of the data; lists give `f32`, `i32` or `u1`.      |
| `empty`    | `empty(shape, dtype=f32)`                                    | An array with undefined contents.                                                                                                                           |
| `zeros`    | `zeros(shape, dtype=f32)`                                    | An array of zeros.                                                                                                                                          |
| `ones`     | `ones(shape, dtype=f32)`                                     | An array of ones.                                                                                                                                           |
| `full`     | `full(shape, value, dtype=None)`                             | An array with `value` everywhere. Without `dtype` it takes the type of the value: `full(3, 1)` is `i32`.                                                    |
| `arange`   | `arange(start, stop=None, step=None, dtype=None)`            | Numbers from `start` up to `stop`, exclusive. With one argument they go from 0 to `start`. Integers give `i32`, or `i64` if they need it, and floats `f32`. |
| `linspace` | `linspace(start, stop, count=50, dtype=f32)`                 | `count` numbers from `start` to `stop`, both included.                                                                                                      |
| `eye`      | `eye(rows, columns=None, k=0, dtype=f32)`                    | Ones on the `k`-th diagonal, zeros elsewhere.                                                                                                               |
| `uniform`  | `uniform(shape, low=0.0, high=1.0, *, seed=None, dtype=f32)` | Random numbers from `low` up to `high`, exclusive.                                                                                                          |
| `normal`   | `normal(shape, mean=0.0, std=1.0, *, seed=None, dtype=f32)`  | Random numbers with the given mean and standard deviation.                                                                                                  |
| `ints`     | `ints(shape, low, high, *, seed=None, dtype=...)`            | Random integers from `low` up to `high`, exclusive. Default `i32`.                                                                                          |
| `load`     | `load(path)`                                                 | Reads a `.npy` file, as written by `Array.save`.                                                                                                            |

Other methods:

| Method | Signature | Meaning                                                       |
| ------ | --------- | ------------------------------------------------------------- |
| `sync` | `sync()`  | Waits until all the work that the device has started is done. |

```python
dev = yo.device("ref")
assert dev.zeros((2, 3)).shape == (2, 3)
assert dev.full(3, 1.5).tolist() == [1.5, 1.5, 1.5]
```

## Array

An `Array` is memory on a device, with a shape and a type. Its operators and methods
work as in NumPy, lazily: see [Tensors](../../python/tensors.md). The other operand, on either side, is
an array, a number, a NumPy array or a list.

Properties:

| Property | Type              | Meaning                                                    |
| -------- | ----------------- | ---------------------------------------------------------- |
| `shape`  | `tuple[int, ...]` | The extents                                                |
| `ndim`   | `int`             | The number of axes                                         |
| `dtype`  | `DType`           | The type of the elements                                   |
| `device` | `Device`          | The device that holds the array                            |
| `size`   | `int`             | The number of elements                                     |
| `nbytes` | `int`             | The size in bytes; elements of less than a byte are packed |
| `T`      | `Array`           | The transpose, with the axes in the opposite order         |

Reading the elements:

| Method                             | Signature             | Meaning                                                                                                                                           |
| ---------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `numpy`                            | `numpy(*, copy=True)` | The elements as a NumPy array, after all work so far. With `copy=False` it shares the memory of an array on `cpu`, and else raises `BufferError`. |
| `tolist`                           | `tolist()`            | The elements as nested lists.                                                                                                                     |
| `item`                             | `item()`              | The one element of an array of one element, as a Python number.                                                                                   |
| `eval`                             | `eval()`              | Computes a lazy array, and returns it. See [Tensors](../../python/tensors.md).                                                                    |
| `__array__`                        |                       | NumPy reads the array with `np.asarray`, without a copy if it can. See [Arrays and NumPy](../../python/arrays.md#numpy).                          |
| `__bool__`, `__int__`, `__float__` |                       | An array of one element converts to a Boolean, an integer or a float.                                                                             |

Writing and copying:

| Method        | Signature        | Meaning                                                                                                                       |
| ------------- | ---------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `fill`        | `fill(value)`    | Gives every element the same number.                                                                                          |
| `write`       | `write(data)`    | Replaces the contents by data of the same shape: an array, NumPy array or nested lists.                                       |
| `__setitem__` | `a[key] = value` | Writes into the elements that `key` selects, in place. `key` may be an array of Booleans too, but not one of positions.       |
| `copy`        | `copy()`         | A new array with the same elements.                                                                                           |
| `astype`      | `astype(dtype)`  | A new array with the elements converted to `dtype`, even if the array has this type.                                          |
| `to`          | `to(device)`     | A copy on another device.                                                                                                     |
| `free`        | `free()`         | Gives up the array. Using it raises `ValueError` after that. The memory goes back once no view and no running kernel uses it. |
| `save`        | `save(path)`     | Writes the array as a `.npy` file.                                                                                            |

Shapes and views (views share the memory):

| Method         | Signature               | Meaning                                                                                                                         |
| -------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `__getitem__`  | `a[key]`                | The elements that `key` selects: a view for integers, slices, `None` and `...`, and a copy for an array of positions.           |
| `reshape`      | `reshape(*shape)`       | The same elements in another shape. One extent may be `-1`. It copies the elements of an array with gaps.                       |
| `flatten`      | `flatten()`             | The elements in one axis, in row-major order.                                                                                   |
| `transpose`    | `transpose(*axes)`      | The axes in the given order, or in the opposite one without arguments.                                                          |
| `broadcast_to` | `broadcast_to(*shape)`  | A view that repeats axes of length 1 to the shape.                                                                              |
| `expand_dims`  | `expand_dims(axis)`     | Adds an axis of length 1.                                                                                                       |
| `squeeze`      | `squeeze(axis=None)`    | Removes an axis of length 1, or all of them.                                                                                    |
| `take`         | `take(indices, axis=0)` | The elements at the given positions along an axis. Negative ones count from the end, and those outside of the array read zeros. |
| `__iter__`     |                         | Iterates over the first axis, as views.                                                                                         |
| `__len__`      |                         | The length of the first axis.                                                                                                   |

Element functions, as methods. Each one gives a new array of the same shape:

| Method                                                     | Signature            | Meaning                                                        |
| ---------------------------------------------------------- | -------------------- | -------------------------------------------------------------- |
| `sqrt`, `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tanh` | `f()`                | The functions of [Math](../../python/math.md), per element.    |
| `floor`, `ceil`, `round`, `trunc`                          | `f()`                | Rounding per element.                                          |
| `__abs__`, `__neg__`, `__invert__`                         | `abs(a)`, `-a`, `~a` | Magnitude, negation and bitwise not.                           |
| `where`                                                    | `where(a, b)`        | Elements of `a` where this Boolean array is true, else of `b`. |

Operators: `+`, `-`, `*`, `/` (true division, which gives floats), `//`, `%`, `**`, `&`,
`|`, `^`, `<<`, `>>`, `@` (matrix product), `==`, `!=`, `<`, `<=`, `>`, `>=`, each in both
orders. All but `**`, `@` and the comparisons also work in place, as `+=`. Comparisons give Boolean arrays. `a @ b` takes two
arrays whose inner axes match.

Reductions. `axis` is one axis, a tuple of several, or `None` for all. `argmin`, `argmax`, `cumsum` and
`cumprod` take one or `None`, which means all elements in row-major order:

| Method              | Signature                                | Meaning                                                                                       |
| ------------------- | ---------------------------------------- | --------------------------------------------------------------------------------------------- |
| `sum`, `prod`       | `sum(axis=None, keepdims=False)`         | The sum and the product.                                                                      |
| `min`, `max`        | `min(axis=None, keepdims=False)`         | The least and the greatest, without NaN if there is a number. Over no elements, `ValueError`. |
| `any`, `all`        | `any(axis=None, keepdims=False)`         | Whether any, or all, elements are true.                                                       |
| `mean`              | `mean(axis=None, keepdims=False)`        | The mean.                                                                                     |
| `var`, `std`        | `var(axis=None, keepdims=False, ddof=0)` | The variance and the standard deviation.                                                      |
| `argmin`, `argmax`  | `argmin(axis=None, keepdims=False)`      | The positions of the least and the greatest.                                                  |
| `cumsum`, `cumprod` | `cumsum(axis=None)`                      | The partial sums and products.                                                                |

## Functions of arrays

| Name          | Signature                     | Meaning                                                                                                                                |
| ------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `where`       | `where(condition, a, b)`      | Elements of `a` where `condition` is true, else of `b`.                                                                                |
| `min`, `max`  | `min(x, y)`, `max(x, y)`      | The lesser and the greater of the elements of two arrays, or of an array and a number.                                                 |
| `concatenate` | `concatenate(arrays, axis=0)` | The arrays one after another along an axis.                                                                                            |
| `stack`       | `stack(arrays, axis=0)`       | The arrays of one shape, along a new axis.                                                                                             |
| `split`       | `split(array, parts, axis=0)` | Cuts an array into equal parts, if `parts` is a number, or before the given positions if it is a sequence. The parts share the memory. |

## Tuning

| Name    | Signature                                                                                    | Meaning                                                                                                              |
| ------- | -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `tune`  | `tune(kernel, grid, args, *, repeat=5, seconds=10.0, only=None, remember=True, **constants)` | Launches a kernel with each combination of constants, and returns the fastest. See [Tuning](../../python/tuning.md). |
| `Tuned` | class                                                                                        | The result of `tune`: `constants`, `seconds`, `trials`, `failed` and `remembered`.                                   |

```python
@yl.kernel
def add(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = a[i] + b[i]


dev = yo.device("cpu")
n = 1024
a, b, y = dev.ones(n), dev.ones(n), dev.empty(n)

best = yo.tune(add, lambda B: n // B, (a, b, y), B=[64, 256], repeat=2)
add[n // best.constants["B"]](a, b, y, **best.constants)
assert y.tolist() == [2.0] * n
```

## Names of the module

`lang` is the module `yothon.lang`. `__version__` is the version of the package.
