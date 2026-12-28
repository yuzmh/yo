# Python reference

Every name of the module `yothon`. The examples and guides import it as `yo`:

```python
import yothon as yo
```

## Opening a device

| Name           | Signature                                      | Meaning                                                                                                                                                                              |
| -------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `device`       | `device(name="cpu", threads=None, cache=True)` | Opens `"cpu"`, `"rocm"` or `"rocm:1"`. `threads` is the most threads of a processor, and `cache` whether compiled kernels are kept on disk. The same arguments give the same device. |
| `device_count` | `device_count(kind)`                           | The number of devices of a kind, `"cpu"` or `"rocm"`.                                                                                                                                |
| `Error`        | `class Error(RuntimeError)`                    | A mistake that Yo found, or something that a device cannot do.                                                                                                                       |

## Device

Properties:

| Name      | Meaning                                                                                   |
| --------- | ----------------------------------------------------------------------------------------- |
| `name`    | The name that it was opened with.                                                         |
| `is_gpu`  | Whether it is a GPU.                                                                      |
| `is_idle` | Whether all work is done. This does not wait.                                             |
| `queue`   | The address of the `hipStream_t` of a GPU, or 0.                                          |
| `memused` | The bytes that arrays, kernels and the memory kept for later take.                        |
| `info`    | A dictionary with the name, the chip, cores, vector bits, and bytes of caches and memory. |

Methods. `dtype` is a type or its name, and a shape a number or a tuple:

| Method          | Signature                                      | Meaning                                                                                                 |
| --------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `array`         | `array(data, dtype=None)`                      | A copy of a number, a list, an array, or a buffer such as an array of NumPy.                            |
| `empty`         | `empty(shape, dtype="f32")`                    | An array with any contents.                                                                             |
| `zeros`, `ones` | `zeros(shape, dtype="f32")`                    | An array of zeros or ones.                                                                              |
| `full`          | `full(shape, value, dtype=None)`               | An array with one number everywhere.                                                                    |
| `arange`        | `arange(start, stop=None, step=1, dtype=None)` | Numbers with equal distances, as `range`.                                                               |
| `wrap`          | `wrap(data, shape=None, dtype=None)`           | Uses memory without a copy: a buffer, or an address with a shape and a type. It is aligned to 64 bytes. |
| `load`          | `load(data)`                                   | The kernel that `Compiled.save` wrote.                                                                  |
| `supports`      | `supports(dtype)`                              | Whether kernels can compute with a type.                                                                |
| `sync`          | `sync()`                                       | Waits until all work is done.                                                                           |
| `trim`          | `trim()`                                       | Gives unused memory back, and forgets the kernels of lazy expressions.                                  |

See [Devices](devices.md) and [Arrays and NumPy](arrays.md).

## Kernels

| Name        | Signature                              | Meaning                                                                                                 |
| ----------- | -------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `kernel`    | `@kernel`                              | Turns a function that stores into its arguments into a kernel.                                          |
| `func`      | `@func`                                | Turns a function that returns values into one that returns new arrays.                                  |
| `axis`      | `axis(length)`                         | All positions from 0 to below a length.                                                                 |
| `axes`      | `axes(*lengths)`                       | A tuple with an axis for each length.                                                                   |
| `bind`      | `bind(x, *axes)`                       | The tensor with the element `x` for each position of the axes.                                          |
| `var`       | `var(shape, dtype="f32")`              | Memory for one call, with any contents.                                                                 |
| `constant`  | `constant(data)`                       | Numbers, lists or a buffer as a value of the kernel.                                                    |
| `store`     | `store(place, value, where=None)`      | Stores to a place such as `y[i]`, only where a condition is true.                                       |
| `update`    | `update(op, place, value, where=None)` | Combines elements of memory with values, also if positions repeat.                                      |
| `loop`      | `for t in loop(count=None, when=None)` | Repeats the body in the kernel, as often as a constant or a length says, and while a condition is true. |
| `when`      | `with when(condition)`                 | Runs a block only if a condition is true.                                                               |
| `other`     | `with other()`                         | Runs a block if the condition before it is false.                                                       |
| `in_kernel` | `in_kernel()`                          | Whether Python is running the body of a kernel now.                                                     |

Names from `axis` to `other` raise `RuntimeError` outside of a kernel.

`op` is `"add"`, `"mul"`, `"min"`, `"max"`, `"and"`, `"or"` or `"xor"`.

| Class      | Name                      | Meaning                                                                                         |
| ---------- | ------------------------- | ----------------------------------------------------------------------------------------------- |
| `Function` | `f(*args)`                | Runs a kernel, and compiles it before if this form is new.                                      |
|            | `f.compile(*args)`        | Compiles for some arguments, and returns the `Compiled` form.                                   |
|            | `f.clear()`               | Forgets all compiled forms.                                                                     |
| `Compiled` | `c(*args)`                | Runs it. Numbers and constants are given as in the call that made it.                           |
|            | `c.args`                  | The type, the shape, and whether the kernel writes, for each array. A dynamic length is `None`. |
|            | `c.text`                  | The kernel as MLIR.                                                                             |
|            | `c.steps`, `c.temp_bytes` | How many parts run one after another, and the memory for results in between.                    |
|            | `c.save()`                | Bytes for `Device.load`.                                                                        |

See [Kernels and functions](kernels.md), [Memory access](memory.md) and [Loops and
conditions](flow.md).

## Types

| Name                                        | Meaning                                                       |
| ------------------------------------------- | ------------------------------------------------------------- |
| `u1`, `u2`, `u4`, `u8`, `u16`, `u32`, `u64` | Integers without a sign. `u1` is the type of Booleans.        |
| `i2`, `i4`, `i8`, `i16`, `i32`, `i64`       | Integers with a sign.                                         |
| `f16`, `bf16`, `f32`, `f64`                 | Floats.                                                       |
| `index`                                     | The type of axes and lengths.                                 |
| `dtype(name)`                               | The type with a name, as `"f32"`, `"i7"` or `"f8e4m3"`.       |
| `UInt`, `SInt`, `Int`, `Float`, `Num`       | Tuples of types, as bounds of [type parameters](generics.md). |

A `DType` has `name`, `bits`, `is_float` and `is_signed`. `f32(x)` converts, and `f32["n", 8]` is
the annotation of an array.

## Array

An array, or a value in a kernel. Properties:

| Name                    | Meaning                                                      |
| ----------------------- | ------------------------------------------------------------ |
| `shape`, `ndim`, `size` | The lengths of the axes, their number, and that of elements. |
| `dtype`, `device`       | The type of the elements, and where they are.                |
| `T`                     | The array with all axes in the opposite order.               |
| `ptr`, `nbytes`         | The address on the device, and the size.                     |

Elements and memory:

| Method           | Signature                                                 | Meaning                                                     |
| ---------------- | --------------------------------------------------------- | ----------------------------------------------------------- |
| `__getitem__`    | `x[key]`                                                  | The elements that `key` selects, as a value.                |
| `__setitem__`    | `x[key] = value`                                          | Writes to them. In a kernel, for each position of the axes. |
| `eval`           | `eval()`                                                  | Computes the elements now, and returns the array.           |
| `tolist`, `item` | `tolist()`                                                | Nested lists, or the number of an array with one element.   |
| `numpy`          | `numpy()`                                                 | A copy as an array of NumPy.                                |
| `copy`, `to`     | `copy()`, `to(device)`                                    | A copy on this device or another one.                       |
| `slice`          | `slice(first, count)`                                     | Some elements of the first axis, in the same memory.        |
| `read`, `write`  | `read(target, offset=0)`, `write(source, offset=0)`       | Copy bytes to and from a buffer.                            |
| `copy_from`      | `copy_from(source, source_offset=0, offset=0, size=None)` | Copies bytes of another array of the device.                |
| `fill`           | `fill(byte)`                                              | Sets all bytes.                                             |

Types and shapes:

| Method                 | Signature             | Meaning                                                   |
| ---------------------- | --------------------- | --------------------------------------------------------- |
| `astype`               | `astype(dtype)`       | The elements converted to a type.                         |
| `bitcast`              | `bitcast(dtype)`      | The same bits as another type of the same width.          |
| `reshape`              | `reshape(*shape)`     | The same elements in another shape. One length may be -1. |
| `permute`, `transpose` | `permute(*axes)`      | The axes in another order.                                |
| `broadcast_to`         | `broadcast_to(shape)` | Repeats axes of the length 1.                             |

`sum`, `prod`, `min`, `max`, `any`, `all`, `mean`, `reduce`, `cumsum`, `sort` and `argsort` are
methods too, with the arguments of the functions below.

Operators: `+`, `-`, `*`, `/`, `//`, `%`, `**`, `&`, `|`, `^`, `<<`, `>>`, `@`, `==`, `!=`, `<`,
`<=`, `>`, `>=`, `-x`, `~x` and `abs(x)`. See [Tensors](tensors.md).

## Functions of elements

| Name                                                    | Signature                | Meaning                                                                 |
| ------------------------------------------------------- | ------------------------ | ----------------------------------------------------------------------- |
| `where`                                                 | `where(condition, x, y)` | `x` where the condition is true, else `y`.                              |
| `min`, `max`                                            | `min(x, y)`              | The lesser and the greater of two values.                               |
| `abs`, `copysign`                                       | `copysign(x, y)`         | The magnitude, and that of `x` with the sign of `y`.                    |
| `fma`                                                   | `fma(a, b, c)`           | `a * b + c`, rounded once.                                              |
| `sqrt`, `rsqrt`, `cbrt`                                 | `sqrt(x)`                | Roots, and 1 divided by the square root.                                |
| `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p` | `exp(x)`                 | Powers and logarithms.                                                  |
| `power`                                                 | `power(x, y)`            | `x` to the power of `y`, for floats.                                    |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`             | `sin(x)`                 | Trigonometric functions.                                                |
| `atan2`                                                 | `atan2(y, x)`            | The angle of a point.                                                   |
| `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`       | `tanh(x)`                | Hyperbolic functions.                                                   |
| `erf`, `erfc`                                           | `erf(x)`                 | The error function, and 1 minus it.                                     |
| `floor`, `ceil`, `trunc`, `round`                       | `floor(x)`               | Whole numbers.                                                          |
| `isnan`, `isinf`, `isfinite`                            | `isnan(x)`               | Booleans.                                                               |
| `quot`, `rem`                                           | `quot(x, y)`             | Division and remainder of integers, rounded to zero.                    |
| `mulhi`                                                 | `mulhi(x, y)`            | The upper half of a product of integers.                                |
| `popcount`, `clz`, `ctz`                                | `popcount(x)`            | Bits that are 1, and zeros before the first and after the last of them. |

See [Math and bits](math.md).

## Reductions, scans and sorting

`axes` are axes of the kernel, or numbers of dimensions. Without them, it is all of them.

| Name                                | Signature                                         | Meaning                                             |
| ----------------------------------- | ------------------------------------------------- | --------------------------------------------------- |
| `sum`, `prod`, `any`, `all`, `mean` | `sum(x, *axes, axis=None, keepdims=False)`        | The usual reductions.                               |
| `reduce`                            | `reduce(op, x, *axes, axis=None, keepdims=False)` | The one with an operation.                          |
| `cumsum`                            | `cumsum(x, axis=None)`                            | The sums of all elements up to each one.            |
| `scan`                              | `scan(op, x, axis=None)`                          | The same for `"add"`, `"mul"`, `"min"` and `"max"`. |
| `sort`, `argsort`                   | `sort(x, axis=-1, descending=False)`              | The elements in order, and their positions.         |

See [Reductions, scans and sorting](reductions.md).

`__version__` is the version of the module.
