# Python

`yothon` is Yo for Python: kernels that look like formulas, arrays, and all that the library in C
can do. It is one small module, which needs Python 3.13. NumPy is not required.

It has what is needed to write kernels, and leaves networks, gradients or random numbers to you and
to other libraries.

```python
import yothon as yo

dev = yo.device("cpu")  # or "rocm", or "rocm:1"

@yo.kernel
def matmul(a, b, y):
    i, j, k = yo.axes(*y.shape, b.shape[0])
    y[i, j] = yo.sum(a[i, k] * b[k, j], k)

a, b = dev.ones((256, 512)), dev.ones((512, 128))
y = dev.empty((256, 128))
matmul(a, b, y)
print(y[0, 0])  # array(512.0, f32)
```

## Install

The build of Yo makes the module if it finds Python and its headers. See [Install](install.md).

```sh
cmake --preset release && cmake --build build
export PYTHONPATH=$PWD/build/python
```

`cmake --install build` puts it with the other modules of Python.

## Kernels

`@yo.kernel` runs the function once, to see what it computes. Yo compiles that, and later calls with
the same types and shapes start the compiled code. The body only tells what to compute: Yo decides
about threads, vectors, tiles and the memory between.

An **axis** stands for all positions below a length. A store happens for each position of the axes
in it, and an axis that is only on the right side needs a reduction.

```python
@yo.kernel
def blur(x, y):
    i = yo.axis(x.shape[0])
    last = x.shape[0] - 1
    y[i] = (x[yo.max(i - 1, 0)] + x[i] + x[yo.min(i + 1, last)]) / 3

x, y = dev.arange(8, dtype="f32"), dev.empty(8)
blur(x, y)
```

All stores see what was stored before, one statement after another.

### Functions

`@yo.func` returns new arrays, as many as the function returns. It may call others, which then
become a part of it.

```python
@yo.func
def softmax(x):
    e = yo.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

@yo.func
def attention(q, k, v):
    return softmax(q @ k.T / q.shape[-1] ** 0.5) @ v

q = dev.ones((16, 32))
out = attention(q, q, q)
```

### Updates

`+=` on an element adds, also if a position occurs many times. Nothing gets lost between threads.

```python
@yo.kernel
def histogram(x, h):
    i = yo.axis(x.shape[0])
    h[x[i]] += 1

h = dev.zeros(10, "i32")
histogram(dev.arange(1000) % 10, h)
```

`yo.update(op, place, value, where=None)` has the other operations: `"add"`, `"mul"`, `"min"`,
`"max"`, `"and"`, `"or"` and `"xor"`. `yo.store(place, value, where=None)` replaces.

```python
@yo.kernel
def largest(x, group, out):
    i = yo.axis(x.shape[0])
    yo.update("max", out[group[i]], x[i], where=x[i] > 0)

out = dev.zeros(4)
largest(dev.arange(100, dtype="f32"), dev.arange(100) % 4, out)
```

### Loops and conditions

Python runs only once, so its `if` and `while` cannot depend on a value of the kernel. That is an
error which says so. These run in the kernel:

```python
@yo.kernel
def solve(a, b, x, error):
    i, j = yo.axes(*a.shape)
    r = yo.var(b.shape)
    for _ in yo.loop(1000, when=error[()] > 1e-6):
        r[i] = b[i] - yo.sum(a[i, j] * x[j], j)
        x[i] += r[i] * 0.2
        error[...] = yo.sqrt((r * r).sum())

    with yo.when(error[()] > 1e-6):
        x[...] = yo.constant(float("nan"))
    with yo.other():
        error[...] = 0

i = dev.arange(4)
a = yo.where(i == i[:, None], 3.25, 0.25)
x, error = dev.zeros(4), dev.ones(())
solve(a, dev.ones(4), x, error)
```

`yo.loop(n)` gives the number of the iteration. With `when`, it ends as soon as that is false.
`yo.var(shape, dtype)` is memory for one launch, and comes before the loops that use it. A normal
`for` over a `range` writes its body out several times, which is right for a few iterations.

### Types and lengths

Arguments without annotations take any array. There is one compiled form for each combination of
types and shapes. Annotations say more:

```python
@yo.kernel
def scale(x: yo.f32["n", 8], y: yo.f32["n", 8], lr: yo.f32, power):
    y[...] = x**power * lr

for n in (10, 20, 30):  # compiled once
    scale(dev.ones((n, 8)), dev.empty((n, 8)), 0.1 * n, 2)
```

| Annotation                      | Meaning                                                              |
| ------------------------------- | -------------------------------------------------------------------- |
| `x: yo.f32["n", 8]`             | F32, with a dynamic length and a known one                           |
| `x: yo.Array[T, "n"]`           | a type parameter, see below                                          |
| `x: yo.Array[yo.f32, ...]`      | any shape                                                            |
| `lr: yo.f32`                    | a number that may change without compiling again                     |
| `power`                         | a number is a constant of the compiled code                          |

A **dynamic** length has a name. The same name is the same length. One compiled form serves all of
them, and is a bit slower than one that knows its lengths.

### Generic types

Type parameters stand for a type or a length, and have their value in the body. A bound limits them:
`yo.Float`, `yo.Int`, `yo.SInt`, `yo.UInt`, `yo.Num`, or a tuple of types.

```python
@yo.func
def polynomial[T: yo.Float, N](x: yo.Array[T, "n"], c: yo.Array[T, N]):
    out = T(0)
    for i in range(N):
        out = out * x + c[i]
    return out

polynomial(dev.arange(9) / 8, dev.array([1.0, 2.0, 3.0]))
```

`typing.TypeVar` works in the same way.

### Compiled kernels

```python
c = matmul.compile(a, b := dev.ones((4, 4)), dev.empty((4, 4)))
c.steps, c.temp_bytes, c.text  # how it is cut, its own memory, and its MLIR
c.args[2]                      # (f32, (4, 4), True): a buffer that it writes to
data = c.save()
dev.load(data)(a, b, dev.empty((4, 4)))
```

The saved bytes have machine code: only load what you trust. They are for the same version of Yo and
the same kind of device. You rarely need them, as Yo keeps compiled code on disk.

## Arrays

```python
x = dev.array([[1.0, 2.0], [3.0, 4.0]])  # also from NumPy, or any buffer
z = (x - x.mean(0)) / x.max(0)           # nothing runs yet
z[0].tolist()                            # now all of it does, as one kernel
```

Operators, `@`, indexing and methods are those of NumPy, with these differences:

- **Results are lazy.** A formula becomes one kernel when somebody reads it, so there is no memory
  for what is in between. `x.eval()` runs it now.
- **Parts are values.** `x[2:5]` and `x.T` do not share memory with `x`. `x[2:5] = v` writes to `x`.
- **Types stay small.** An integer with a float gives the type of the float, division of integers
  gives `f32`, and a number takes the type of the array. Lists of floats become `f32`.
- **No axis has the length 0.**

`numpy.asarray(x)` reads an array of the processor without a copy, and `x.numpy()` is a copy.
`x.to(other_device)` moves one.

|            |                                                                                          |
| ---------- | ---------------------------------------------------------------------------------------- |
| New        | `array empty full zeros ones arange wrap`, all of a device                               |
| Elements   | `where fma min max mulhi quot rem power atan2 copysign`, `abs sqrt exp log sin tanh erf …` |
| Bits       | `popcount clz ctz`, `x.bitcast(dtype)`                                                   |
| Types      | `x.astype(dtype)`, or `yo.f32(x)`                                                        |
| Reductions | `sum prod min max any all mean`, `reduce(op, x)`                                         |
| Products   | `@`                                                                                      |
| Order      | `sort argsort cumsum`, and `scan(op, x)` with `"mul"`, `"min"` and `"max"` too           |
| Shape      | `reshape permute broadcast_to`, `x.T`, `x[None]`                                         |

`yo.min(x, y)` and `yo.max(x, y)` compare two values, and `x.min()` is the reduction. All of these
also work in a kernel.

## Memory

These work with the bytes of arrays, and with other libraries. None of them starts a kernel.

```python
import numpy as np

x = dev.zeros((64, 16))
x.write(np.ones(16, "f4"), offset=64)   # the second row
row = np.empty(16, "f4")
x.read(row, offset=64)
y = x.slice(16, 8)                      # the rows 16 to 23, without a copy
x.copy_from(y, offset=0)                # between arrays of a device
x.fill(0)                               # all bytes
```

| Name                           | Meaning                                                               |
| ------------------------------ | --------------------------------------------------------------------- |
| `dev.wrap(data)`               | use the memory of an array of NumPy, or another buffer, without a copy |
| `dev.wrap(ptr, shape, dtype)`  | the same for an address, which is one of the GPU for a GPU            |
| `x.ptr`, `x.nbytes`            | the address on the device, and the size                               |
| `dev.queue`                    | the `hipStream_t` that all work of a GPU goes through                 |
| `dev.sync()`, `dev.is_idle`    | wait for all work, or only ask                                        |
| `dev.trim()`                   | give memory that is not used back, and forget the kernels of formulas |
| `dev.memused`                  | the bytes that arrays, kernels and the memory kept for later take now |
| `dev.info`, `dev.supports(t)`  | cores, caches and memory, and whether it computes with a type         |
| `yo.device(name, threads, cache)` | the most threads, and whether to keep compiled code on disk        |

Wrapped memory has to be aligned to 64 bytes, and an address has to stay valid. A kernel that writes
to such an array writes to this memory. Arrays are values: if another one still needs the old elements,
as `y` above does, a write goes to a copy. `x.ptr` is right until the next write.

## Speed

- Call one `@yo.func` in place of many small operations. A launch takes about 0.2 microseconds
  on a processor, and from 3 on for a GPU.
- Annotate a number that changes, as in `lr: yo.f32`. Otherwise each value is compiled.
- A GPU works while Python goes on. `dev.sync()` waits, which is needed to measure.
- On a processor, `sort` and the scans of arrays do not use a kernel, but code of their own, which
  uses vectors and all threads. On a GPU and in kernels, `sort` merges blocks.
- The start of a slice is no part of the compiled code, so `x[i:i + n]` is fast in a loop. Other
  lengths are another kernel.

## Mistakes

`yo.Error` is what Yo reports, for instance if a device does not support a type. The others are
those of Python: `TypeError`, `ValueError` and `IndexError`. Positions that come from an array are
not checked: `x[places]` must stay inside of `x`.
