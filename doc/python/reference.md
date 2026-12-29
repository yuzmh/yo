# Python reference

Every name of the module `yothon`. The guides import it as `yo`, and this page does too:

```python
import yothon as yo
```

In the signatures, a `dtype` is a [type](types.md), its name, or a type of NumPy. A shape is a
number, a tuple or a list, and an array in its place gives its shape and its type. A `*` before a
name takes any number of arguments.

## Devices

| Name                                           | Meaning                                                                                                                                                                                                          |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `device(name="cpu", threads=None, cache=True)` | Opens `"cpu"`, `"rocm"`, `"cuda"`, or `"cuda:1"` for the second GPU. `threads` is the most threads of a processor, and `cache` whether compiled kernels are kept on disk. The same arguments give the same device. `Error` if it is not there. |
| `device_count(kind)`                           | The number of devices of a kind: `"cpu"`, `"rocm"` or `"cuda"`. 0 for others.                                                                                                                                              |
| `Error`                                        | A `RuntimeError`: a mistake that Yo found, or something that a device cannot do.                                                                                                                                 |
| `__version__`                                  | The version, as a string.                                                                                                                                                                                        |

### `Device`

| Name                                             | Meaning                                                                                                                                                        |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `d.name`                                         | The name with its number, such as `"rocm:0"`.                                                                                                                  |
| `d.is_gpu`                                       | Whether it is a GPU.                                                                                                                                           |
| `d.info`                                         | A dictionary with `name`, `chip`, `is_gpu`, `cores`, `vector_bits`, `l1_bytes`, `l2_bytes`, `l3_bytes` and `memory_bytes`. What is not known is 0.             |
| `d.supports(dtype)`                              | Whether kernels can compute with a type.                                                                                                                       |
| `d.array(data, dtype=None)`                      | A copy of a number, a list, an array, or a buffer such as an array of NumPy. Floats become `f32`, and integers `i32`, `i64` or `u64`. A buffer keeps its type. |
| `d.empty(shape, dtype="f32")`                    | An array with any contents.                                                                                                                                    |
| `d.zeros(shape, dtype="f32")`, `d.ones(...)`     | An array of zeros or ones.                                                                                                                                     |
| `d.full(shape, value, dtype=None)`               | An array with one number everywhere.                                                                                                                           |
| `d.eye(n, dtype="f32")`                          | A matrix with ones on its diagonal.                                                                                                                            |
| `d.arange(start, stop=None, step=1, dtype=None)` | Numbers with equal distances, without `stop`. With one argument, they begin at 0. `ValueError` if there are none.                                              |
| `d.linspace(start, stop, count, dtype="f32")`    | `count` numbers with equal distances, with `stop`.                                                                                                             |
| `d.random(shape, seed=0)`                        | Random `f32` from 0 to below 1. The same seed gives the same ones.                                                                                             |
| `d.wrap(data, shape=None, dtype=None)`           | Uses memory without a copy: a buffer, or an address with a shape and a type. It begins at a multiple of 64 bytes.                                              |
| `d.load(data)`                                   | The `Compiled` kernel whose bytes `save` returned. Only for bytes that you trust.                                                                              |
| `d.sync()`                                       | Waits until all work is done.                                                                                                                                  |
| `d.is_idle`                                      | Whether all work is done, without waiting.                                                                                                                     |
| `d.memused`                                      | The bytes that arrays, kernels and the memory kept for later take.                                                                                             |
| `d.trim()`                                       | Gives unused memory back, and forgets the kernels of lazy expressions.                                                                                         |
| `d.queue`                                        | The address of the `hipStream_t` or `CUstream` of a GPU, or 0.                                                                                                  |

More in [Devices](devices.md) and [Arrays and NumPy](arrays.md).

## Kernels

| Name          | Meaning                                                                                                                                  |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `@kernel`     | Turns a function into a kernel, which stores into its arguments, returns new arrays, or both. Values that depend on axes get these axes. |
| `in_kernel()` | Whether Python runs the body of a kernel now.                                                                                            |

The decorator returns a `Function`:

| Name                         | Meaning                                                                                                                         |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `f(*args, **kwargs)`         | Runs it, or [waits](kernels.md#calls-that-wait) if it only returns one array. In another kernel, it becomes a part of this one. |
| `f(..., out=y)`              | Computes the result to the array `y`, or to a tuple of them for several, and returns it.                                        |
| `f.compile(*args, **kwargs)` | Compiles for some arguments without running, and returns the `Compiled` form.                                                   |
| `f.clear()`                  | Forgets all compiled forms, so that the next call runs the body again.                                                          |
| `f.__wrapped__`              | The function of Python.                                                                                                         |

### `Compiled`

| Name           | Meaning                                                                                                              |
| -------------- | -------------------------------------------------------------------------------------------------------------------- |
| `c(*args)`     | Runs it for the arrays and the annotated numbers, without constants. The arrays have the types and shapes of `args`. |
| `c.args`       | A tuple for each array: its type, its shape, and whether the kernel writes to it. A dynamic length is `None`.        |
| `c.steps`      | How many parts run one after another.                                                                                |
| `c.temp_bytes` | The memory for results in between.                                                                                   |
| `c.text`       | The kernel as MLIR.                                                                                                  |
| `c.asm`        | The machine code of all steps as assembly. This compiles the kernel again. A loaded one has none.                    |
| `c.save()`     | Bytes for `Device.load`.                                                                                             |

More in [Kernels](kernels.md) and [Parameters](params.md).

## In a kernel

These raise `RuntimeError` outside of a kernel.

| Name                                   | Meaning                                                                                                                                       |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `axis(length)`                         | All positions from 0 to below a length, or below that of an array with one axis.                                                              |
| `axes(*lengths)`                       | A tuple with an axis for each length, and for each axis of an array.                                                                          |
| `bind(x, *axes)`                       | The tensor with the element `x` for each position of the axes. Without axes, those that `x` depends on, in the order in which they were made. |
| `var(shape, dtype="f32")`              | Memory for one call, with any contents.                                                                                                       |
| `var(x, dtype=None)`                   | The same with the type, the shape and the elements of a value.                                                                                |
| `constant(data)`                       | Numbers, lists or a buffer as a value, which becomes a part of the code.                                                                      |
| `store(place, value, where=None)`      | Stores to a place such as `y[i]`, only where a condition is true.                                                                             |
| `update(op, place, value, where=None)` | Combines elements of memory with values, also if positions repeat. `op` as in `reduce`.                                                       |
| `for t in loop(count=None, when=None)` | Repeats the body as often as a number, a length or an integer value says, and while a condition is true. One of them is needed.               |
| `until(condition)`                     | Ends the innermost loop after this iteration if a condition is true.                                                                          |
| `with when(condition)`                 | Runs a block only if a condition is true. It is a single Boolean.                                                                             |
| `with other()`                         | Runs a block if the condition of the `when` right before it is false.                                                                         |

More in [Memory access](memory.md) and [Loops and conditions](flow.md).

## Types

| Name                                        | Meaning                                                                                                                     |
| ------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `u1`, `u2`, `u4`, `u8`, `u16`, `u32`, `u64` | Integers without a sign. `u1` is the type of Booleans.                                                                      |
| `i2`, `i4`, `i8`, `i16`, `i32`, `i64`       | Integers with a sign.                                                                                                       |
| `f16`, `bf16`, `f32`, `f64`                 | Floats.                                                                                                                     |
| `index`                                     | The type of axes and lengths.                                                                                               |
| `dtype(name)`                               | The type with a name, as `"f32"`, `"i7"` or `"f8e4m3"`, or that of a type of NumPy or Python. `TypeError` if there is none. |
| `UInt`, `SInt`, `Int`, `Float`, `Num`       | Tuples of the types above, as bounds of [type parameters](generics.md).                                                     |
| `Array[T, "n", 3]`                          | The annotation of an array with a type, a dynamic length and a known one. `...` stands for any shape.                       |

### `DType`

| Name                        | Meaning                                                                |
| --------------------------- | ---------------------------------------------------------------------- |
| `t.name`                    | Its name.                                                              |
| `t.bits`                    | The width of a number. In memory, it can take more.                    |
| `t.is_float`, `t.is_signed` | Whether it is a float, and an integer with a sign.                     |
| `t(x)`                      | `x` converted to the type. In a kernel, `x` can be a number of Python. |
| `t["n", 3]`                 | The same as `Array[t, "n", 3]`.                                        |
| `t == "f32"`                | Compares with a type or a name.                                        |

More in [Types and conversions](types.md).

## Array

An array, or a value in a kernel.

| Name                          | Meaning                                                      |
| ----------------------------- | ------------------------------------------------------------ |
| `x.shape`, `x.ndim`, `x.size` | The lengths of the axes, their number, and that of elements. |
| `x.dtype`, `x.device`         | The type of the elements, and where they are.                |
| `x.nbytes`                    | The bytes of all elements.                                   |
| `x.ptr`                       | The address on the device, until the next write.             |
| `len(x)`                      | The length of the first axis. `TypeError` without axes.      |

### Elements

| Name                          | Meaning                                                                                                    |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `x[key]`                      | The elements that [`key`](tensors.md#elements-and-parts) selects, as a value.                              |
| `x[key] = value`              | Writes to them. In a kernel, for each position of the axes.                                                |
| `x[key] += value`             | In a kernel, an update, as are `-=`, `*=`, `&=`, `\|=` and `^=`.                                           |
| `x.at(*places, edge="clamp")` | The element at some positions, also out of bounds. `edge` is `"clamp"`, `"wrap"`, `"reflect"` or a number. |
| `x.eval()`                    | Computes the elements now, and returns the array.                                                          |
| `x.tolist()`                  | Nested lists.                                                                                              |
| `x.item()`                    | The number of an array with one element, or `ValueError`.                                                  |
| `x.numpy()`                   | A copy as an array of NumPy.                                                                               |

All but the first four need an array, and raise `RuntimeError` for a value of a kernel.

### Memory

| Name                                                        | Meaning                                                                                               |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `x.copy()`, `x.to(device)`                                  | A copy on this device or another one. `to` returns `x` if it is there.                                |
| `x.view(dtype=None, shape=None, offset=0)`                  | The bytes as another type or shape without a copy. Without a shape, the last axis changes its length. |
| `x.read(target, offset=0)`                                  | Copies bytes from the array until a buffer is full.                                                   |
| `x.write(source, offset=0)`                                 | Copies a buffer to the array, from a byte on.                                                         |
| `x.copy_from(source, source_offset=0, offset=0, size=None)` | Copies bytes of another array of the device.                                                          |
| `x.fill(byte)`                                              | Sets all bytes to a number from 0 to 255.                                                             |

### Types and shapes

| Name                        | Meaning                                                   |
| --------------------------- | --------------------------------------------------------- |
| `x.astype(dtype)`           | The elements converted to a type.                         |
| `x.bitcast(dtype)`          | The same bits as another type of the same width.          |
| `x.reshape(*shape)`         | The same elements in another shape. One length may be -1. |
| `x.T`, `x.transpose(*axes)` | The axes in the opposite order, or in the one given.      |
| `x.squeeze(*axes)`          | Without axes of length 1: all, or some.                   |
| `x.broadcast_to(shape)`     | Axes of length 1 repeated.                                |

`clip`, `sum`, `prod`, `min`, `max`, `any`, `all`, `mean`, `std`, `argmin`, `argmax`, `reduce`,
`cumsum`, `cumprod`, `sort` and `argsort` are methods too, with the arguments of the functions
below. `x.reduce(op, axis=None, keepdims=False)` takes its axes only by `axis`.

Operators: `+`, `-`, `*`, `/`, `//`, `%`, `**`, `&`, `|`, `^`, `<<`, `>>`, `@`, `==`, `!=`, `<`,
`<=`, `>`, `>=`, `-x`, `~x` and `abs(x)`.

More in [Tensors](tensors.md).

## Functions of elements

| Name                                                                | Meaning                                                                                              |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `where(condition, x, y)`                                            | `x` where the condition is true, else `y`. Both are computed.                                        |
| `min(x, y)`, `max(x, y)`                                            | The lesser and the greater of two values, or NaN if one is.                                          |
| `clip(x, low=None, high=None)`                                      | `x` between two limits.                                                                              |
| `abs(x)`, `sign(x)`                                                 | The magnitude, and -1, 0 or 1.                                                                       |
| `copysign(x, y)`                                                    | The magnitude of `x` with the sign of `y`.                                                           |
| `fma(a, b, c)`                                                      | `a * b + c`, rounded once.                                                                           |
| `sqrt(x)`, `rsqrt(x)`, `cbrt(x)`                                    | Roots, and 1 divided by the square root.                                                             |
| `exp(x)`, `exp2(x)`, `expm1(x)`                                     | Powers of e and 2, and `exp(x) - 1`.                                                                 |
| `log(x)`, `log2(x)`, `log10(x)`, `log1p(x)`                         | Logarithms, and `log(1 + x)`.                                                                        |
| `power(x, y)`                                                       | `x` to the power of `y`, as a float.                                                                 |
| `sin(x)`, `cos(x)`, `tan(x)`                                        | Functions of angles in radians.                                                                      |
| `asin(x)`, `acos(x)`, `atan(x)`, `atan2(y, x)`                      | Angles, and that of a point.                                                                         |
| `sinh(x)`, `cosh(x)`, `tanh(x)`, `asinh(x)`, `acosh(x)`, `atanh(x)` | Hyperbolic functions and their inverses.                                                             |
| `erf(x)`, `erfc(x)`                                                 | The error function, and 1 minus it.                                                                  |
| `floor(x)`, `ceil(x)`, `trunc(x)`, `round(x)`                       | Whole numbers as floats: below, above, to zero, and the closest.                                     |
| `isnan(x)`, `isinf(x)`, `isfinite(x)`                               | Booleans.                                                                                            |
| `quot(x, y)`, `rem(x, y)`                                           | Division and remainder, rounded to zero.                                                             |
| `mulhi(x, y)`                                                       | The upper half of a product of integers.                                                             |
| `popcount(x)`, `clz(x)`, `ctz(x)`                                   | Bits that are 1, and zeros before the first and after the last of them. For integers, in their type. |

More in [Math and bits](math.md).

## Functions of arrays

`axes` are numbers of axes, or axes of the kernel. Without them, it is all axes of the array.

| Name                                                    | Meaning                                                                                             |
| ------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `sum(x, *axes, axis=None, keepdims=False)`, `prod(...)` | The sum and the product. Integers get at least 32 bits.                                             |
| `any(x, ...)`, `all(x, ...)`                            | Whether one or each element is not 0, as `u1`.                                                      |
| `mean(x, ...)`, `std(x, ...)`                           | The mean and the standard deviation, as floats. Not for axes of a kernel.                           |
| `reduce(op, x, *axes, axis=None, keepdims=False)`       | Combines with `"add"`, `"mul"`, `"min"`, `"max"`, `"and"`, `"or"` or `"xor"`.                       |
| `argmin(x, axis=None, keepdims=False)`, `argmax(...)`   | The first position of the least and the greatest, as `i32`. Without an axis, that in `x.reshape(-1)`. |
| `cumsum(x, axis=None)`, `cumprod(x, axis=None)`         | Each element combined with all before it. Without an axis, the result has one axis.                 |
| `scan(op, x, axis=None)`                                | The same for `"add"`, `"mul"`, `"min"` and `"max"`.                                                 |
| `sort(x, axis=-1, descending=False)`                    | The elements in order. NaN is the greatest.                                                         |
| `argsort(x, axis=-1, descending=False)`                 | The positions that sort, as `i32`. Equal elements keep their order.                                 |
| `norm(x, *axes, axis=None, keepdims=False)`             | The square root of the sum of the squares.                                                          |
| `softmax(x, axis=-1)`                                   | `exp(x)` divided by its sum along an axis.                                                          |
| `bincount(places, n, weights=None)`                     | How often each number below `n` occurs, or the sum of its weights.                                  |
| `take_along_axis(x, places, axis=-1)`                   | The element at each position along an axis, such as those of `argsort`.                             |
| `einsum(formula, *xs)`                                  | The sum of products that a formula such as `"ik,kj->ij"` describes.                                 |
| `concat(arrays, axis=0)`                                | The arrays one after another. They have the same lengths in all other axes.                         |
| `stack(arrays, axis=0)`                                 | The arrays along a new axis.                                                                        |

More in [Reductions, scans and sorting](reductions.md) and [Tensors](tensors.md).
