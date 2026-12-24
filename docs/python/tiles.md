# Tiles and broadcasting

A *tile* is an array of values that the whole group computes together. In the examples
so far, `yl.range(B)` gave a tile of `B` indices. A tile has a shape, given by
`x.shape`, and a type, given by `x.dtype`. Its operations work on every element at
once.

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def square_plus(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    v = x[i]
    assert v.shape == (B,)
    y[i] = v * v + 1.0


dev = yo.device("ref")
x = dev.array([0.0, 1.0, 2.0, 3.0])
y = dev.empty(4)
square_plus[1](x, y, B=4)
assert y.tolist() == [1.0, 2.0, 5.0, 10.0]
```

A Python `assert` on a shape runs while the kernel is traced, so it checks the shape
at compile time.

## Shapes and broadcasting

Tiles of different shapes combine the way NumPy combines arrays. The shapes are
lined up from the right, and an axis of length 1 stretches to the other length. A
number has the shape `()`, so it stretches to any tile.

To make a two-dimensional tile from a row and a column, reshape the index:

```python
@yl.kernel
def table(y: yl.ptr(yl.i32), B: yl.const):
    row = yl.range(B).reshape(B, 1)
    column = yl.range(B, axis=1)
    y[row * B + column] = row * 10 + column


dev = yo.device("ref")
y = dev.empty(9, yl.i32)
table[1](y, B=3)
assert y.tolist() == [0, 1, 2, 10, 11, 12, 20, 21, 22]
```

`yl.range(B, axis=1)` is a tile of shape `(1, B)`, so `row * B + column` has the shape
`(B, B)`. `yl.range(n, axis=k)` takes the axis `k` of the result in the same way.

Other ways to build tiles:

| Function                      | Result                                                        |
|-------------------------------|---------------------------------------------------------------|
| `yl.iota(*shape)`             | the number of each element in row-major order                 |
| `yl.broadcast_to(x, *shape)`  | `x` repeated to the shape                                     |
| `yl.splat(x, lanes)`          | a vector with `x` in every lane (see [Vectors](vectors.md))   |
| `yl.vector(*xs)`              | a vector of the given scalars                                 |

## Reshape and permute

`x.reshape(...)` gives the same elements another shape, in the same row-major order.
One extent may be `-1`, and Yo then computes it. `x.permute(...)` exchanges the
dimensions, and `x.T` reverses them.

```python
@yl.kernel
def transpose(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), B: yl.const):
    row = yl.range(B).reshape(B, 1)
    column = yl.range(B, axis=1)
    m = x[row * B + column]
    y[column * B + row] = m


dev = yo.device("ref")
x = dev.array([0, 1, 2, 3, 4, 5, 6, 7, 8], yl.i32)
y = dev.empty(9, yl.i32)
transpose[1](x, y, B=3)
assert y.tolist() == [0, 3, 6, 1, 4, 7, 2, 5, 8]
```

## Matrix products

With tiles, a product of matrices is a loop over `k` that adds one column of the first
matrix times one row of the second. The example below computes a tile of
`B` by `B` elements per group, and `yl.fma` adds the product in one step:

```python
@yl.kernel
def matmul(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), c: yl.ptr(yl.f32),
           n: yl.scalar(yl.i32, min=1), B: yl.const):
    row = yl.range(B).reshape(B, 1)
    column = yl.range(B, axis=1)

    total = yl.broadcast_to(0.0, B, B)
    for k in yl.loop(n):
        total = yl.fma(a[row * n + k], b[k * n + column], total)

    c[row * n + column] = total


dev = yo.device("ref")
n = 4
a = dev.array([[float(i == j) * 2 for j in range(n)] for i in range(n)])
b = dev.array([[float(i + j) for j in range(n)] for i in range(n)])
c = dev.empty((n, n))

matmul[n // 2, n // 2](a, b, c, n, B=2)
assert c.numpy()[0].tolist() == [0.0, 2.0, 4.0, 6.0]
```

The grid has `n // B` groups along each axis, and each group computes one tile of `c`.
`yl.loop(n)` is a loop that runs with the kernel, since `n` is a run-time value; see
[Loops and conditions](flow.md). The tile size is a constant. Use
[Tuning](tuning.md) to find the best one for a kernel.

## Tiles that do not divide evenly

A group can index past the end of an array. Use `boundary=True` on the access, which
gives `other` for elements outside of the array; see [Memory access](memory.md).
