# Quick start

This page goes through the main parts of Yo with one small example each. It needs an
[installed](install.md) package. The blocks form one program.

## A kernel

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def scale(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), by: yl.f32, B: yl.const):
    i = yl.range(B)
    y[i] = x[i] * by


dev = yo.device("cpu")
x = dev.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
y = dev.empty(8)

scale[2](x, y, 10.0, B=4)
print(y)
assert y.tolist() == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
```

- `@yl.kernel` makes a kernel of the function. Nothing runs yet.
- The annotations say what each parameter is: `yl.ptr(yl.f32)` an array of 32-bit floats,
  `yl.f32` a number, and `yl.const` a constant that is compiled into the kernel.
- `yo.device("cpu")` is the processor. Its methods make arrays.
- `scale[2]` launches two _groups_, which run in any order and in parallel.
- `yl.range(B)` is the indices of the `B` elements that belong to the group: 0 to 3 for the
  first one, and 4 to 7 for the second. `x[i] * by` works on all of them at once. Such an
  array of values is called a _tile_.

The first launch compiles the kernel. Later launches with the same types and constants use
the compiled code again. More in [Kernels and launches](python/kernels.md).

## Find mistakes

`cpu` does not check indices, as that would cost time in every access. The device `ref`
interprets the kernel instead, and stops at the first mistake that it finds. Here, a third
group would read behind the end of the arrays:

```python
ref = yo.device("ref")

try:
    scale[3](ref.ones(8), ref.empty(8), 10.0, B=4)
except yo.Error as error:
    print(error)
    assert "element 8 is out of bounds" in str(error)
```

Run each new kernel on `ref` first. More in [Debugging](python/debug.md).

## Loops and conditions

`if`, `while`, and `for` over `yl.loop` work on values that only the running kernel knows:

```python
@yl.kernel
def norm(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), n: yl.i32):
    total = yl.f32(0)
    for k in yl.loop(n):
        if x[k] > 0:
            total += x[k] * x[k]

    y[0] = yl.sqrt(total)


y = dev.empty(1)
norm[1](dev.array([3.0, -1.0, 4.0]), y, 3)
assert y.item() == 5.0
```

More in [Loops and conditions](python/flow.md).

## Any type

A type parameter leaves a type open. Each launch gives it, and the bound `yl.Float` permits
only floats. The brackets need Python 3.12; see [Type parameters](python/generics.md) for
Python 3.11.

```python
@yl.kernel
def halve[T: yl.Float](x: yl.ptr(T), B: yl.const):
    i = yl.range(B)
    x[i] = x[i] * 0.5


for dtype in (yl.f32, yl.f64):
    x = dev.ones(8, dtype)
    halve[2](x, B=4)
    assert x.tolist() == [0.5] * 8
```

## Arrays without a kernel

Arrays have the operators and reductions of NumPy. An expression is computed when its result
is needed, as few kernels:

```python
x = dev.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
centered = x - x.mean(axis=1, keepdims=True)
assert centered.tolist() == [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]
```

More in [Tensors](python/tensors.md), and about NumPy in [Arrays and NumPy](python/arrays.md).

## Make it fast

The size of the tile is the first thing to try. `yo.tune` measures a kernel with each of the
given constants:

```python
n = 1 << 16
x, y = dev.ones(n), dev.empty(n)

best = yo.tune(scale, lambda B: n // B, (x, y, 2.0), B=[64, 256, 1024], repeat=3)
print(best.constants, best.seconds)
```

`asm` shows the machine code of a compiled kernel:

```python
print(scale.compile(dev, **best.constants).asm)
```

More in [Tuning](python/tuning.md) and [Performance](python/performance.md).
