# Reductions and scans

A _reduction_ combines the elements of a tile into fewer of them. A _scan_ combines
each element with all the elements before it along an axis. Both take an operation,
which is one of the monoids that Yo knows:

| `op`    | Combines with        |
| ------- | -------------------- |
| `"add"` | sum                  |
| `"mul"` | product              |
| `"min"` | least                |
| `"max"` | greatest             |
| `"and"` | bitwise and          |
| `"or"`  | bitwise or           |
| `"xor"` | bitwise exclusive or |

Tiles have methods for the usual ones: `x.sum()`, `x.prod()`, `x.min()`, `x.max()`,
`x.any()` and `x.all()`. The functions `yl.reduce` and `yl.scan` take `op` as an
argument. The sum of Booleans is their count, in `i32`: `(x > 0).sum()`.

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def stats(x: yl.ptr(yl.f32), total: yl.ptr(yl.f32), high: yl.ptr(yl.f32), B: yl.const):
    v = x[yl.range(B)]
    total[0] = v.sum()
    high[0] = yl.reduce(v, "max")


dev = yo.device("ref")
x = dev.array([3.0, -1.0, 4.0, 1.5])
total, high = dev.zeros(1), dev.zeros(1)
stats[1](x, total, high, B=4)
assert total.tolist() == [7.5] and high.tolist() == [4.0]
```

## Along an axis

Pass `axis` to reduce only along some dimensions. `axis=None` is all of them, which
is the default. `keepdims=True` keeps the reduced axes with length 1, so that the
result still broadcasts against the input:

```python
@yl.kernel
def row_max(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    m = yl.range(B).reshape(B, 1)
    n = yl.range(B, axis=1)
    tile = x[m * B + n]

    y[yl.range(B)] = tile.max(axis=1)


dev = yo.device("ref")
x = dev.array([1.0, 5.0, 2.0, 7.0, 0.0, 3.0, 4.0, 4.0, 9.0], yl.f32)
y = dev.empty(3)
row_max[1](x, y, B=3)
assert y.tolist() == [5.0, 7.0, 9.0]
```

Along several axes, give a tuple: `x.sum(axis=(0, 1))`. Negative axes count from the last one.

`x.any()` and `x.all()` take Booleans. The lanes of a vector are combined without `axis`.

## Scans

A scan keeps every partial result. `yl.scan(x, op, axis=-1)` works along the last axis
by default, and element `k` of the result combines elements `0` to `k`:

```python
@yl.kernel
def running(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), B: yl.const):
    i = yl.range(B)
    y[i] = yl.scan(x[i], "add")


dev = yo.device("ref")
x = dev.array([1, 2, 3, 4], yl.i32)
y = dev.empty(4, yl.i32)
running[1](x, y, B=4)
assert y.tolist() == [1, 3, 6, 10]
```

## Order

The order in which a reduction or a scan combines the elements is not specified, whatever
the [math setting](math.md#math-settings). For integers the result does not depend on it, but
the last digits of a sum of floats may.

## Across threads

A kernel with explicit threads combines values over a _subgroup_, which is a part of
the group. There `yl.sub_reduce` and `yl.sub_scan` do the job of `yl.reduce` and
`yl.scan`. See [Threads, shared memory and barriers](threads.md).
