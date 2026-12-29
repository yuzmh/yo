# Quick start

This page goes through the main parts of Yo with one small example each. It needs an
[installed](install.md) module. The blocks form one program.

## A kernel

```python
import yothon as yo


@yo.jit
def scale(x, y, by):
    i = yo.axis(x)
    y[i] = x[i] * by


dev = yo.device("cpu")
x = dev.array([1.0, 2.0, 3.0, 4.0])
y = dev.empty(4)

scale(x, y, 10.0)
print(y)
assert y.tolist() == [10.0, 20.0, 30.0, 40.0]
```

- `@yo.jit` makes a kernel of the function. Nothing runs yet.
- `yo.device("cpu")` is the processor, and `yo.device("rocm")` a GPU of AMD. `"cuda"` is one of
  NVIDIA. Its methods make arrays.
- `yo.axis(x)` is an _axis_ with the length of `x`: it stands for the positions 0, 1, 2 and 3 at
  once.
- `y[i] = x[i] * by` stores an element for each position of the axis, in any order and in parallel.
- `scale(x, y, 10.0)` runs the kernel. The first call compiles it.

Python runs the body only once, to see what it computes. More in [Kernels and
functions](python/kernels.md).

## Several axes

An axis that is only on the right side has to go away again, by a _reduction_:

```python
@yo.jit
def matvec(a, x, y):
    i, j = yo.axes(a)
    y[i] = yo.sum(a[i, j] * x[j], j)


a = dev.array([[1.0, 2.0], [3.0, 4.0]])
y = dev.empty(2)
matvec(a, dev.ones(2), y)
assert y.tolist() == [3.0, 7.0]
```

More in [Reductions, scans and sorting](python/reductions.md).

## Many positions, one element

`+=` adds all values that go to the same element, and none gets lost between threads:

```python
@yo.jit
def count(x, bins):
    i = yo.axis(x)
    bins[x[i]] += 1


bins = dev.zeros(3, "i32")
count(dev.array([0, 2, 2, 2]), bins)
assert bins.tolist() == [1, 0, 3]
```

More in [Memory access](python/memory.md), also about elements next to an array.

## Kernels that return

A kernel can return new arrays instead of storing, and works on whole arrays as on elements:

```python
@yo.jit
def normalize(x):
    return x / yo.sqrt((x * x).sum(-1, keepdims=True))


assert normalize(dev.array([[3.0, 4.0], [0.0, 2.0]])).shape == (2, 2)
```

Such calls join each other into one kernel, and `out=` gives them an array for the result. More in
[Kernels](python/kernels.md#kernels-that-return).

## Numbers that change

A number without an annotation is a constant of the compiled code. If it changes from call to call,
give it a type:

```python
@yo.jit
def step(w, grad, rate: yo.f32):
    w[...] = w - rate * grad


w, grad = dev.ones(4), dev.ones(4)
for k in range(3):
    step(w, grad, 0.25)  # compiled once, for all rates
assert w.tolist() == [0.25] * 4
```

More in [Parameters](python/params.md).

## Loops and conditions

`yo.loop`, `yo.until` and `yo.when` work on values that only the running kernel knows:

```python
@yo.jit
def root(x, y):
    y[...] = x
    for _ in yo.loop(50):
        y[...] = (y + x / y) / 2
        yo.until(yo.abs(y * y - x) < 1e-4)


y = dev.empty(())
root(dev.array(9.0), y)
assert abs(y.item() - 3) < 1e-3
```

More in [Loops and conditions](python/flow.md).

## Any type and length

```python
@yo.jit
def halve[T: yo.Float](x: yo.Array[T, "n"]):
    return x * 0.5


for n in (4, 5, 6):
    assert halve(dev.ones(n, "f64")).tolist() == [0.5] * n
```

`T` is the type of each call, and `"n"` a length that may change without compiling again. More in
[Type parameters](python/generics.md).

## Arrays without a kernel

Arrays have the operators and reductions of NumPy. An expression is computed when its result is
needed, as one kernel:

```python
x = dev.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
centered = x - x.mean(1, keepdims=True)
assert centered.tolist() == [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]
```

More in [Tensors](python/tensors.md), and about NumPy in [Arrays and NumPy](python/arrays.md).

## Look inside

A compiled kernel tells how it is cut, and can be saved:

```python
ready = matvec.compile(a, dev.ones(2), dev.empty(2))
print(ready.steps, ready.temp_bytes)
print(ready.text)
```

More in [Debugging](python/debug.md) and [Performance](python/performance.md).
