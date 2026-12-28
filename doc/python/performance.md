# Performance

Yo decides about loops, threads, vectors and memory. This page lists what is left to a program, in
the order that usually pays most.

## Measure correctly

Do not time the first call, since it compiles. Wait for the device before you stop the clock,
repeat, and take the least time:

```python
import timeit

import yothon as yo


@yo.kernel
def axpy(a: yo.f32, x, y):
    y[...] = y + a * x


dev = yo.device("cpu")
x, y = dev.ones(1 << 16), dev.zeros(1 << 16)
axpy(0.5, x, y)


def run():
    axpy(0.5, x, y)
    dev.sync()


print(f"{min(timeit.repeat(run, number=100, repeat=5)) * 1e4:.1f} us")
```

Fill all arrays first, as the system often reserves memory only when it is written.

## Put more into one kernel

This is the most important rule. Inside of one kernel, elements stay in registers from one operation
to the next. Between two kernels, all of them go through memory.

Kernels that return an array [do this alone](kernels.md#calls-that-wait) when you call one with the
result of another. Kernels that store, or that return several arrays, do not: call them from a
larger one.

```python
@yo.kernel
def model(x, w):
    h = x @ w
    h = yo.max(h, 0)
    return h / (h.sum(-1, keepdims=True) + 1)


c = model.compile(dev.ones((64, 32)), dev.ones((32, 16)))
print(c.steps, c.temp_bytes)
```

Use a value as often as you like: Yo computes it again or keeps it, whichever is cheaper. A step
more is not always slower.

## Compile less

- Annotate a number that changes, as in `a: yo.f32`. Without, each value is compiled.
- Give a length a [name](params.md#dynamic-lengths) if it changes often. Known lengths make faster
  code.
- Call [`compile`](kernels.md#compiling-ahead) at the start of a program if the first call has to be
  fast.
- The start of a slice is not a part of the compiled code, so `x[i : i + n]` is fast in a loop.
  Another length is another kernel.

## Axes for elements, loops for passes

Each iteration of `yo.loop` starts its steps again. That is right for passes over whole arrays. For
single elements, use an axis, with a reduction or an update in place of a sum that the loop carries.

A loop in the kernel is faster than a loop of Python around a call: arguments are checked once.

## Small arrays

A call has a fixed price: about 0.2 microseconds on a processor, and from 3 on for a GPU. Do many
small things in one call, by one more axis:

```python
many = dev.ones((1000, 4, 4))
assert (many @ many).shape == (1000, 4, 4)
```

## Layout

- The last axis is contiguous in memory. What is read together belongs next to each other there.
- The order of the axes in a kernel does not matter: Yo chooses that of the loops.
- An array with one axis more is better than a list of arrays: one kernel goes over all of it.
- Do not transpose a matrix for a product. `a.T @ b` costs no copy, and Yo packs parts of it if this
  pays.

## Types

- Take the smallest type that is exact enough. More elements fit into a vector, and fewer bytes come
  from memory.
- Convert small integers before a product, as in `yo.sum(yo.i32(a[i, k]) * yo.i32(b[k, j]), k)`.
  Without, the product of two `i8` is an `i8` and wraps around. Processors have instructions for
  this.
- `yo.u1` takes one bit, and a sum of logic on them counts whole words at once.

## A GPU

- `item()` and `tolist()` wait and copy. Launch all that can be launched, and read then.
- Keep data on the GPU between kernels.

## Arrays

- `sort`, `argsort` and the scans are kernels, so the first one for a shape is compiled. On a
  processor, `numpy.sort` is faster; sorting pays off on a GPU, or for data that is there already.
- Call `eval()` on a result that several expressions use, and in each iteration of a loop.
- Use arrays again instead of making new ones: kernels that store into arguments need no new memory.
