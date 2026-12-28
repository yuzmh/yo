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

The same operations work inside of `@yo.kernel`.

## Lazy expressions

An operation does not run when you write it. `a * b + 1` is an array that _knows how_ to compute its
elements. The work starts when somebody needs them:

- reading them: `numpy()`, `tolist()`, `item()`, `print` and `bool()`;
- passing the array to a kernel that stores, or that has to run now;
- calling `eval()`, which computes it and returns the array.

A call of a kernel that [returns an array](kernels.md#calls-that-wait) is such an operation too.

Then the whole expression becomes one kernel, so `a * b + 1` reads `a` and `b` once and writes one
result. The kernel is kept, and used again for the same expression with other arrays. The numbers of
Python in it, and the starts of slices, can change without compiling again.

Mistakes in types and shapes are raised at the operation, and not when the work starts.

An array that you keep gets memory when a second kernel needs it, unless it is larger than all that
it is made of. So it is computed twice at most. Call `eval()` on a result that several expressions
use, and it is computed only once:

```python
norm = (a * a).sum(1).eval()
x, y = norm + 1, norm * 2
```

In a loop that goes on with its own result, call `eval()` in each iteration, or the expression grows
with them.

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

Yo copies memory only if this is needed. In a kernel, a name for an argument does see later stores;
see [Statements](kernels.md#statements).

`b = a` is one array with two names, as always in Python. `x += 1` makes a new array for the name
`x`, and `x[...] += 1` changes the array.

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

| Key                           | Result                                                          |
| ----------------------------- | --------------------------------------------------------------- |
| `x[2]`, `x[-1]`               | without this axis. Outside of the array, `IndexError`.          |
| `x[1:5]`, `x[::2]`, `x[::-1]` | some elements of an axis. None at all raise `IndexError`.       |
| `x[None]`                     | a new axis of the length 1                                      |
| `x[..., 0]`                   | `...` stands for all axes that the key does not name            |
| `x[places]`                   | the elements at the positions in an array or a list of integers |
| `x[rows, columns]`            | an element for each pair of positions                           |

Missing axes at the end follow whole. Arrays of positions behave as in NumPy: several of them extend
to one shape, whose axes take the place of theirs in the result. They have to stand next to each
other, and negative positions in them are not allowed.

```python
x = dev.arange(12).reshape(3, 4)
rows, columns = dev.array([0, 2]), dev.array([1, 3])
assert x[rows, columns].tolist() == [1, 11]
assert x[rows].shape == (2, 4)
assert x[:, columns].tolist() == [[1, 3], [5, 7], [9, 11]]
```

Positions in arrays are [not checked](memory.md#out-of-bounds).

All keys also work on the left side, with a value that extends to the shape:

```python
x = dev.arange(6)
x[dev.array([0, 2])] = 9
x[x > 4] = 0
assert x.tolist() == [0, 1, 0, 3, 4, 0]
```

`x[x > 4]` on the right side raises `IndexError`, since its length is not known. Use
`yo.where(x > 4, x, 0)`.

## Shapes

```python
x = dev.arange(6).reshape(2, -1)
assert x.shape == (2, 3)
assert x.T.tolist() == [[0, 3], [1, 4], [2, 5]]
assert x[:, None].broadcast_to((2, 4, 3)).shape == (2, 4, 3)
```

| Method                        | Result                                            |
| ----------------------------- | ------------------------------------------------- |
| `x.reshape(2, -1)`            | the same elements in order. One length can be -1. |
| `x.reshape(-1)`               | one axis                                          |
| `x.transpose(2, 0, 1)`        | the axes in another order                         |
| `x.T`, `x.transpose()`        | the axes in the opposite order                    |
| `x.squeeze()`, `x.squeeze(1)` | without the axes of length 1, or without this one |
| `x[:, None]`                  | a new axis of length 1                            |
| `x.broadcast_to(shape)`       | axes of length 1 repeated                         |

None of these copies memory: they become a part of the kernel that reads them. For all, a negative
axis counts from the end.

`yo.concat` puts arrays one after another, and `yo.stack` along a new axis. Both combine types as
operators do:

```python
x, y = dev.ones((2, 3)), dev.zeros((1, 3))
assert yo.concat([x, y]).shape == (3, 3)
assert yo.stack([x, x], axis=1).shape == (2, 2, 3)
```

## Reductions and products

`sum`, `prod`, `min`, `max`, `any`, `all`, `mean`, `std`, `argmin` and `argmax` are methods. `@` is
the product of matrices, of a matrix and a vector, or of two vectors, and earlier axes count as many
matrices:

```python
x = dev.array([[1.0, 2.0], [3.0, 4.0]])
assert x.sum(0).tolist() == [4.0, 6.0]
assert (x @ dev.ones(2)).tolist() == [3.0, 7.0]
```

A product of integers below 32 bits is a sum, and so has 32 bits. More in [Reductions, scans and
sorting](reductions.md).
