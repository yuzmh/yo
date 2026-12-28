# Python

`yothon` is Yo for Python: kernels that look like formulas, and arrays that compute like those of
NumPy. It is one small module, which needs Python 3.13. NumPy is not required.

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
def normalize(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5)

@yo.func
def attention(q, k, v):
    scores = yo.einsum("bic,bjc->bij", q, k) / q.shape[-1] ** 0.5
    return yo.softmax(scores) @ v

q = normalize(dev.normal((2, 16, 32)))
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
histogram(dev.integers(1000, 0, 10), h)
```

`yo.update(op, place, value, where=None)` has the other operations: `"add"`, `"mul"`, `"min"`,
`"max"`, `"and"`, `"or"` and `"xor"`. `yo.store(place, value, where=None)` replaces.

```python
@yo.kernel
def largest(x, group, out):
    i = yo.axis(x.shape[0])
    yo.update("max", out[group[i]], x[i], where=x[i] > 0)

out = dev.zeros(4)
largest(dev.normal(100), dev.integers(100, 0, 4), out)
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
        error[...] = yo.norm(r)

    with yo.when(error[()] > 1e-6):
        x[...] = yo.constant(float("nan"))
    with yo.other():
        error[...] = 0

a = dev.eye(4) * 3 + 0.25
x, error = dev.zeros(4), dev.ones(())
solve(a, dev.ones(4), x, error)
```

`yo.loop(n)` gives the number of the iteration. With `when`, it ends as soon as that is false.
`yo.var(shape, dtype)` is memory for one launch, and comes before the loops that use it. A normal `for` over a `range` writes its body out
several times, which is right for a few iterations.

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
    out = yo.cast(0, T)
    for i in range(N):
        out = out * x + c[i]
    return out

polynomial(dev.linspace(0, 1, 9), dev.array([1.0, 2.0, 3.0]))
```

`typing.TypeVar` works in the same way.

### Compiled kernels

```python
c = matmul.compile(a, b := dev.ones((4, 4)), dev.empty((4, 4)))
c.steps, c.temp_bytes, c.text  # how it is cut, its own memory, and its MLIR
data = c.save()
dev.load(data)(a, b, dev.empty((4, 4)))
```

The saved bytes have machine code: only load what you trust. They are for the same version of Yo and
the same kind of device. You rarely need them, as Yo keeps compiled code on disk.

## Arrays

```python
x = dev.array([[1.0, 2.0], [3.0, 4.0]])  # also from NumPy, or any buffer
z = (x - x.mean(0)) / x.std(0)           # nothing runs yet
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

|            |                                                                                              |
| ---------- | -------------------------------------------------------------------------------------------- |
| New        | `array empty full zeros ones arange linspace eye uniform normal integers`, all of a device     |
| Elements   | `where clip cast fma min max mulhi quot rem atan2 copysign`, `exp log sin …`, `relu gelu silu` |
| Bits       | `popcount clz ctz`, `x.bitcast(dtype)`                                                       |
| Reductions | `sum prod min max any all mean std argmin argmax norm logsumexp`, `x.var()`, `reduce(op, x)` |
| Products   | `@`, `dot`, `einsum`                                                                         |
| Scans      | `cumsum cumprod`, `scan(op, x)` with `"min"` and `"max"` too                                 |
| Order      | `sort argsort topk bincount`                                                                 |
| Shape      | `reshape permute broadcast_to squeeze expand_dims concatenate stack split pad flip roll`     |
| Parts      | `take diff tril triu`                                                                        |

`yo.min(x, y)` and `yo.max(x, y)` compare two values, and `x.min()` is the reduction. All of these
also work in a kernel.

## Speed

- Call one `@yo.func` in place of many small operations. A launch takes about a microsecond on a
  processor, and about 20 on a GPU.
- Annotate a number that changes, as in `lr: yo.f32`. Otherwise each value is compiled.
- A GPU works while Python goes on. `dev.sync()` waits, which is needed to measure.
- On a processor, `sort` and the scans of arrays do not use a kernel, but code of their own.

## Mistakes

`yo.Error` is what Yo reports, for instance if a device does not support a type. The others are
those of Python: `TypeError`, `ValueError` and `IndexError`. Positions that come from an array are
not checked: `x[places]` must stay inside of `x`.
