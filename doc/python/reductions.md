# Reductions, scans and sorting

A _reduction_ combines many elements into fewer. It takes away axes of a kernel, or of a tensor:

```python
import yothon as yo


@yo.jit
def stats(x, total, high):
    i, j = yo.axes(x)
    total[i] = yo.sum(x[i, j], j)
    high[...] = x.max()


dev = yo.device("cpu")
x = dev.array([[1.0, 5.0], [2.0, 3.0]])
total, high = dev.empty(2), dev.empty(())
stats(x, total, high)
assert total.tolist() == [6.0, 5.0] and high.item() == 5.0
```

- `yo.sum(v, j)` adds `v` for all positions of the axis `j`. Several axes work too:
  `yo.sum(v, i, j)`.
- `x.max()` is over all elements of a tensor, and `x.max(1)` or `x.max(axis=1)` over one of its
  axes.

| Function             | Result                                 | Type of the result                   |
| -------------------- | -------------------------------------- | ------------------------------------ |
| `sum`, `prod`        | the sum and the product                | integers have at least 32 bits       |
| `x.min()`, `x.max()` | the least and the greatest             | that of `x`                          |
| `any`, `all`         | whether one, or each, is not 0         | `u1`                                 |
| `mean`, `std`        | the mean, and the standard deviation   | a float, which is `f32` for integers |
| `argmin`, `argmax`   | the position of the least and greatest | `i32`                                |
| `reduce(op, x)`      | what `op` says                         | as above                             |

All of them are functions of `yo` and methods of arrays, but `yo.min(a, b)` and `yo.max(a, b)`
compare two values. `op` is `"add"`, `"mul"`, `"min"`, `"max"`, `"and"`, `"or"` or `"xor"`; the last
three are for integers.

## Details

- The sum of Booleans is their count. The sum of `u8` is `u32`, and that of `i8` is `i32`. Larger
  sums wrap around, so convert to `i64` first if they can get there.
- The sum of floats keeps their type, also for `f16`. It is computed in any order, so its last
  digits can differ between devices and lengths.
- If an element is NaN, so are `min`, `max`, `sum` and `mean`. For `any` and `all`, NaN is not 0.
- `argmax` returns the first of several equal elements, and the first NaN if there is one. It takes
  one axis of a tensor, or none for the position in `x.reshape(-1)`. It takes no axes of a kernel.
- `std` divides by the count, as NumPy does.
- `mean` over an axis of the kernel is an error: divide the sum by the length.

## Shapes

`keepdims=True` keeps the axes with the length 1, so that the result fits to the input:

```python
@yo.jit
def center(x):
    return x - x.mean(1, keepdims=True)


assert center(x).tolist() == [[-2.0, 2.0], [-0.5, 0.5]]
```

Negative numbers count from the last axis, and a tuple names several.

## Common formulas

```python
x = dev.array([[3.0, 4.0], [6.0, 8.0]])
assert yo.norm(x, axis=1).tolist() == [5.0, 10.0]
assert abs(yo.softmax(x).sum().item() - 2) < 1e-6
```

- `yo.norm(x, axis)` is the square root of the sum of the squares.
- `yo.softmax(x, axis=-1)` is `exp(x)` divided by its sum. Large numbers do not overflow.
- `yo.bincount(places, n)` tells how often each number below `n` occurs. With `weights`, it adds up
  the weight of each one:

```python
places = dev.array([0, 2, 2])
assert yo.bincount(places, 4).tolist() == [1, 0, 2, 0]
assert yo.bincount(places, 4, dev.array([1.0, 2.0, 3.0])).tolist() == [1.0, 0.0, 5.0, 0.0]
```

The numbers have to be from 0 to below `n`. This is not checked.

## Products

A reduction of a product is what Yo makes fastest, in all orders of axes:

```python
@yo.jit
def products(a, b):
    n, i, j, k = yo.axes(*a.shape[:2], b.shape[2], b.shape[1])
    return yo.sum(a[n, i, k] * b[n, k, j], k)


a, b = dev.ones((8, 4, 16)), dev.ones((8, 16, 5))
assert products(a, b).shape == (8, 4, 5)
```

`a @ b` does the same for the last two axes. `yo.einsum` writes such a formula with letters, where
those that are not on the right side are summed:

```python
y = yo.einsum("nik,nkj->nij", a, b)
assert (y - a @ b).max().item() == 0

v = dev.array([1.0, 2.0, 3.0])
assert yo.einsum("i,i->", v, v).item() == 14.0
assert yo.einsum("i,j->ij", v, v).shape == (3, 3)
```

Without `->`, the result has the letters that occur once, in the order of the alphabet. A letter
that occurs twice in one operand takes the diagonal. `...` is not supported.

## Scans

A _scan_ combines each element with all before it. `yo.cumsum(x)` adds, `yo.cumprod(x)` multiplies,
and `yo.scan(op, x)` also knows `"min"` and `"max"`:

```python
x = dev.array([1, 3, 2, 4])
assert yo.cumsum(x).tolist() == [1, 4, 6, 10]
assert yo.scan("max", x).tolist() == [1, 3, 3, 4]
```

`axis` selects an axis. Without it, all elements count as one row, and the result has one axis. The
types are those of `sum`.

## Sorting

`yo.sort` returns the elements in order, and `yo.argsort` their positions as `i32`:

```python
x = dev.array([3.0, 1.0, 2.0])
assert yo.sort(x, descending=True).tolist() == [3.0, 2.0, 1.0]
places = yo.argsort(x)
assert places.tolist() == [1, 2, 0]
assert x[places].tolist() == [1.0, 2.0, 3.0]
```

`yo.take_along_axis(x, places)` does this for each row of an array with several axes:

```python
x = dev.array([[3.0, 1.0], [5.0, 9.0]])
assert yo.take_along_axis(x, yo.argsort(x)).tolist() == [[1.0, 3.0], [5.0, 9.0]]
```

Both sort along the last axis, or along `axis`. In `argsort`, equal elements keep their order, also
with `descending=True`. NaN is greater than all numbers: it comes last, and first in descending
order.

Scans and sorting work in kernels too, on whole tensors with known lengths.
