# Tensors: arrays that compute

Operators and methods work on arrays as they do in NumPy, so you can write a computation without a
kernel:

```python
import yothon as yo

dev = yo.device("cpu")
a = dev.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
b = dev.ones((2, 3))

c = a * b + 1
assert c.tolist() == [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]
```

The same operations work inside of `@yo.kernel` and `@yo.func`.

## Lazy expressions

An operation does not run when you write it. `a * b + 1` is an array that _knows how_ to compute its
elements. The work starts when somebody needs them:

- reading them: `numpy()`, `tolist()`, `item()`, `print` and `bool()`;
- passing the array to a kernel;
- calling `eval()`, which computes it and returns the array.

Then the whole expression becomes one kernel, so `a * b + 1` reads `a` and `b` once and writes one
result. The kernel is kept, and used again for the same expression with other arrays.

Call `eval()` on a result that several expressions use, so that it is computed only once:

```python
norm = (a * a).sum(1).eval()
x, y = norm + 1, norm * 2
```

## Results do not see later writes

An expression has the elements that its inputs had when it was written. The same is true for parts,
which are values and no views:

```python
a = dev.array([1.0, 2.0, 3.0])
lazy, part = a * 2, a[1:]
a[:] = 0.0

assert lazy.tolist() == [2.0, 4.0, 6.0]
assert part.tolist() == [2.0, 3.0]
```

Yo copies memory only if this is needed. `x.slice` shares memory; see
[Arrays](arrays.md#without-a-copy).

## Broadcasting

Shapes combine as in NumPy. They are lined up at the last axis, and an axis of length 1, or a
missing one, repeats:

```python
x = dev.array([[1.0], [2.0], [3.0]])  # shape (3, 1)
y = dev.array([10.0, 20.0])           # shape (2,)
assert (x * y).tolist() == [[10.0, 20.0], [20.0, 40.0], [30.0, 60.0]]
```

Shapes that do not fit raise `ValueError`. In a kernel, a value that depends on axes does not
combine with a whole tensor; use an element of it.

## Elements and parts

| Key                           | Result                                              |
| ----------------------------- | --------------------------------------------------- |
| `x[2]`, `x[-1]`               | without this axis                                   |
| `x[1:5]`, `x[::2]`, `x[::-1]` | some elements of an axis                            |
| `x[None]`, `x[..., 0]`        | a new axis of the length 1, and all axes in between |
| `x[places]`                   | the elements at the positions in an array           |

All of them also work on the left side:

```python
x = dev.arange(6)
x[dev.array([0, 2])] = 9
x[x > 4] = 0
assert x.tolist() == [0, 1, 0, 3, 4, 0]
```

`x[x > 4]` on the right side is an error, since its length is not known. Use
`yo.where(x > 4, x, 0)`.

## Shapes

```python
x = dev.arange(6).reshape(2, -1)
assert x.shape == (2, 3)
assert x.T.tolist() == [[0, 3], [1, 4], [2, 5]]
assert x[:, None].broadcast_to((2, 4, 3)).shape == (2, 4, 3)
```

`x.permute(2, 0, 1)` puts the axes in another order, and `x.T` turns all of them around. One length
of `reshape` can be -1. None of these copies memory: they become a part of the kernel that reads
them.

## Reductions and products

`sum`, `prod`, `min`, `max`, `any`, `all` and `mean` are methods. `@` is the product of matrices, of
a matrix and a vector, or of two vectors, and earlier axes count as many matrices:

```python
x = dev.array([[1.0, 2.0], [3.0, 4.0]])
assert x.sum(0).tolist() == [4.0, 6.0]
assert (x @ dev.ones(2)).tolist() == [3.0, 7.0]
```

More in [Reductions, scans and sorting](reductions.md).
