# Reductions, scans and sorting

A _reduction_ combines many elements into fewer. It takes away axes, or dimensions of a tensor:

```python
import yothon as yo


@yo.kernel
def stats(x, total, high):
    i, j = yo.axes(*x.shape)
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
- `x.max()` is over all elements of a tensor, and `x.max(1)` or `x.max(axis=1)` over one dimension.

| Function          | Combines with                 | `op`    |
| ----------------- | ----------------------------- | ------- |
| `sum`             | sum                           | `"add"` |
| `prod`            | product                       | `"mul"` |
| `x.min()`         | least                         | `"min"` |
| `x.max()`         | greatest                      | `"max"` |
| `all`             | and, for Booleans             | `"and"` |
| `any`             | or, for Booleans              | `"or"`  |
| `reduce("xor",…)` | exclusive or                  | `"xor"` |
| `mean`            | the sum, divided by the count |         |

`yo.reduce(op, x, ...)` takes the operation as an argument. All of them are functions of `yo` and
methods of arrays, but `yo.min(a, b)` and `yo.max(a, b)` compare two values. NaN is the least and
the greatest of all numbers.

The sum of floats is computed in any order, so its last digits can differ between devices.

## Shapes

`keepdims=True` keeps the dimensions with the length 1, so that the result fits to the input:

```python
@yo.func
def center(x):
    return x - x.mean(1, keepdims=True)


assert center(x).tolist() == [[-2.0, 2.0], [-0.5, 0.5]]
```

Negative numbers count from the last dimension. Sums and products of integers have at least 32 bits,
and the sum of Booleans is their count.

## Products of matrices

A reduction of a product is what Yo makes fastest, in all orders of axes:

```python
@yo.func
def products(a, b):
    n, i, j, k = yo.axes(*a.shape[:2], b.shape[2], b.shape[1])
    return yo.bind(yo.sum(a[n, i, k] * b[n, k, j], k), n, i, j)


a, b = dev.ones((8, 4, 16)), dev.ones((8, 16, 5))
assert products(a, b).shape == (8, 4, 5)
assert (products(a, b) - a @ b).max().item() == 0
```

`yo.bind(v, n, i, j)` makes a tensor of `v`, with an element for each position of the axes. `a @ b`
does the same for matrices.

## Scans

A _scan_ combines each element with all before it. `yo.cumsum(x)` adds, and `yo.scan(op, x)` also
knows `"mul"`, `"min"` and `"max"`:

```python
x = dev.array([1, 3, 2, 4])
assert yo.cumsum(x).tolist() == [1, 4, 6, 10]
assert yo.scan("max", x).tolist() == [1, 3, 3, 4]
```

`axis` selects a dimension. Without it, all elements count as one row.

## Sorting

`yo.sort` returns the elements in order, and `yo.argsort` their positions. Equal elements keep their
order in `argsort`:

```python
x = dev.array([3.0, 1.0, 2.0])
assert yo.sort(x, descending=True).tolist() == [3.0, 2.0, 1.0]
places = yo.argsort(x)
assert places.tolist() == [1, 2, 0]
assert x[places].tolist() == [1.0, 2.0, 3.0]
```

Both sort along the last dimension, or along `axis`. Scans and sorting work in kernels too, on whole
tensors.
