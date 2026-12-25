# Tensors: arrays that compute

An `Array` does more than hold memory. Operators and methods work on arrays as they do
in NumPy, so you can write a computation without a kernel:

```python
import yothon as yo
import yothon.lang as yl

dev = yo.device("cpu")
a = dev.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
b = dev.ones((2, 3))

c = a * b + 1
assert c.tolist() == [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]
```

## Lazy expressions

An operation does not run when you write it. `a * b + 1` makes a new array that
_knows how_ to compute its elements from `a` and `b`. The work starts when somebody
needs the elements:

- reading them: `numpy()`, `tolist()`, `item()`, `bool()`, `float()` and `int()`;
- passing the array to a kernel, as an argument;
- writing it into another array with `y[...] = ...`;
- taking a view of it, such as `e[0]`, `e.T` or `e.reshape(...)`;
- calling `eval()`, which computes it and returns the array.

When the work starts, Yo turns the whole expression into one kernel, so `a * b + 1`
reads `a` and `b` once and writes one result. A reduction, such as `sum`, or a
product of matrices, gets a kernel of its own, and the expressions around it are
fused into the kernels that read its result. Each kernel is compiled once and kept,
as for any kernel (see [Kernels and launches](kernels.md)).

`eval()` makes that point explicit. Use it when the same expression is read several
times, so that it is computed once and kept in memory:

```python
dev = yo.device("ref")
a = dev.arange(4).astype(yl.f32)
b = (a * a).eval()     # computed now, and kept
assert b.tolist() == [0.0, 1.0, 4.0, 9.0]
```

Intermediate results that a variable still holds are kept when the work runs, so they are not
computed again.

## Results do not see later writes

An expression has the values that its inputs had when the expression was made. If you
change an input afterwards, the expression keeps the old values:

```python
dev = yo.device("ref")
a = dev.array([1.0, 2.0])
lazy = a * 2
a[:] = 0.0
assert lazy.tolist() == [2.0, 4.0]
assert a.tolist() == [0.0, 0.0]
```

The same holds for a view of an array, and for a kernel that writes the array later.

## Types

The type of a result follows these rules:

| Operands                                   | Result                                                                                    |
| ------------------------------------------ | ----------------------------------------------------------------------------------------- |
| two arrays of different integers           | the smallest type that holds both: `u8 + i8` is `i16`. `u64` and a signed type give `i64` |
| two arrays of different floats             | the smallest type that holds both: `f16 + bf16` is `f32`                                  |
| an integer and a float                     | the float: `i32 + f32` is `f32`                                                           |
| an array and a Python integer              | the type of the array: `i32 + 1` is `i32`                                                 |
| an integer array and a Python float        | `f32`: `i32 + 1.5` is `f32`                                                               |
| division `/`, and functions such as `sqrt` | a float, which is `f32` for integers                                                      |

A Python number that the type cannot hold is an error: `u8 + 300` gives
`ValueError: 300 does not fit into u8`. Operands that cannot be combined, such as a
string and an array, give `TypeError: unsupported operand`.

Sums and products of integers have at least 32 bits, and `mean` of integers is `f32`. Booleans
behave as `i32` in arithmetic, and `&`, `|`, `^` and `~` work on them.

Unlike in kernels, no operation on integers is undefined: a division by zero gives zero, and so does
a shift to the left by the width or more. The exponent of `**` on integers is a number from 0 on.

## Broadcasting

Shapes combine as in NumPy. They are lined up at the last axis, and an axis of
length 1, or a missing one, repeats:

```python
dev = yo.device("ref")
x = dev.array([[1.0], [2.0], [3.0]])   # shape (3, 1)
y = dev.array([10.0, 20.0])            # shape (2,)
assert (x * y).shape == (3, 2)
assert (x * y).tolist() == [[10.0, 20.0], [20.0, 40.0], [30.0, 60.0]]
```

Shapes that do not match raise `ValueError`. An array has at most 16 axes.

## Elements

Most NumPy functions exist as methods: `sqrt`, `exp`, `exp2`, `log`, `log2`, `sin`,
`cos`, `tanh`, `floor`, `ceil`, `round`, `trunc`, `abs` and negation. Each gives a new
array of the same shape.

Comparisons give a Boolean array. `yo.where(condition, a, b)` chooses between two arrays
element by element, and `yo.min` and `yo.max` pick the lesser or greater. Of a NaN and a number,
that is the number:

```python
dev = yo.device("ref")
x = dev.array([-1.0, 0.5, 2.0])
assert yo.where(x > 0, x, 0.0).tolist() == [0.0, 0.5, 2.0]
assert yo.max(x, 0.0).tolist() == [0.0, 0.5, 2.0]
```

## Reductions

`sum`, `prod`, `min`, `max`, `any`, `all`, `mean`, `var` and `std` take `axis` and `keepdims`, as
in NumPy. `axis` is a number or a tuple, and `None` reduces all axes. `var` and `std`
take `ddof`, which is 0 by default. `argmin` and `argmax` take a single axis, or `None` for the
position among all elements in row-major order. `cumsum` and `cumprod` keep the partial results along
one axis, or with `None` over all elements in that order.

```python
dev = yo.device("ref")
x = dev.array([[1.0, 5.0], [7.0, 3.0]])
assert x.sum(axis=1).tolist() == [6.0, 10.0]
assert x.argmax(axis=1).tolist() == [1, 0]
assert x.max(axis=0, keepdims=True).shape == (1, 2)
assert x.cumsum(axis=1).tolist() == [[1.0, 6.0], [7.0, 10.0]]
```

`min` and `max` leave out NaN if there is a number. Over no elements they raise `ValueError`.

## Products of matrices

`@` multiplies matrices, and `a.T` is the transpose. The last two axes are the matrix,
and the axes before them are batched. If the inner axes do not match, the call raises
`ValueError`:

```python
dev = yo.device("ref")
a = dev.array([[1.0, 2.0], [3.0, 4.0]])
assert (a @ a.T).tolist() == [[5.0, 11.0], [11.0, 25.0]]
```

## Selecting elements

These indices give a view, which shares the memory of the array:

- an integer, which drops the axis;
- a slice, such as `1:4` or `::-1`;
- `None`, which adds an axis of length 1, and `...`, which stands for the rest.

One index may be an array of positions, which picks elements along the axis where it stands.
The result is an array of its own, and `take(indices, axis)` gives the same. Negative positions count
from the end, and those outside of the array give zeros. Such an index cannot be written:
`a[positions] = 0` raises `IndexError`.

`a[a > 0]` raises `IndexError`, since the size of the result would depend on the values: use
`yo.where`. Writing with a mask works, as in `a[a > 0] = 0`.

## Writes

`a[key] = value`, `a[key] += 1` and the other in-place operators write into the memory
of the array, and into every view that shares it. The value is computed before the
write, so `b[1:] += b[:-1]` adds the old values, as NumPy does for an array that
overlaps.

`**=` and `@=` are no such operators: they give the name a new array.

In-place operators keep the type of the array. `a += 0.5` on an `i32` array raises
`ValueError: i32 cannot hold the result, which is f32`.

## Kernels with expressions

An expression can be passed to a kernel directly, and the kernel reads its result:

```python
@yl.kernel
def double(x: yl.ptr(), y: yl.ptr(), B: yl.const):
    i = yl.range(B)
    y[i] = x[i] * 2


dev = yo.device("ref")
a = dev.array([1.0, 2.0, 3.0, 4.0])
y = dev.zeros(4)
double[1](a + 1, y, B=4)
assert y.tolist() == [4.0, 6.0, 8.0, 10.0]
```

A kernel sees the elements in row-major order without gaps. An array that lies in memory in
another way, such as `a.T` or `a[:, ::2]`, is copied for the launch, and copied back if the
kernel writes it.

## Devices

`x.to(device)` copies an array to another device, and `x.device` tells where it is.
Expressions must use arrays of one device. Mixing devices raises `ValueError` that
names `to`.

## Functions of several arrays

`yo.concatenate(arrays, axis)` puts arrays one after another, and `yo.stack(arrays, axis)`
puts arrays of one shape together along a new axis. `yo.split(array, parts, axis)` cuts
an array into equal parts, or before the given positions; the parts share memory with
the array.

```python
dev = yo.device("ref")
a = dev.arange(6).reshape(2, 3)
assert yo.concatenate([a, a], axis=0).shape == (4, 3)
assert [p.shape for p in yo.split(a, [1], axis=1)] == [(2, 1), (2, 2)]
```

## New arrays and random numbers

Besides the methods in [Arrays and NumPy](arrays.md), a device has these:

| Method                                          | Result                                                    |
| ----------------------------------------------- | --------------------------------------------------------- |
| `dev.arange(stop)`, `arange(start, stop, step)` | numbers from `start` up to `stop`, exclusive              |
| `dev.linspace(start, stop, count)`              | `count` numbers from `start` to `stop`, both included     |
| `dev.eye(rows, columns, k)`                     | ones on the `k`-th diagonal, zeros elsewhere              |
| `dev.uniform(shape, low, high, seed=...)`       | numbers from `low` up to `high`, exclusive                |
| `dev.normal(shape, mean, std, seed=...)`        | normal numbers with the given mean and standard deviation |
| `dev.ints(shape, low, high, seed=...)`          | integers from `low` up to `high`, exclusive               |

A seed makes the numbers repeat: the same seed gives the same numbers on every device.
Without a seed, each call gives new numbers.

```python
dev = yo.device("ref")
assert dev.arange(3).tolist() == [0, 1, 2]
assert dev.linspace(0.0, 1.0, 3).tolist() == [0.0, 0.5, 1.0]
assert dev.eye(2).tolist() == [[1.0, 0.0], [0.0, 1.0]]
assert dev.uniform(9, seed=7).tolist() == dev.uniform(9, seed=7).tolist()
```

## Example: k-means

This example finds three clusters with arrays alone. Each step computes the distance
from every point to every guess, picks the nearest one, and moves each guess to the
mean of its points. Yo fuses each step into kernels, and no kernel is written by hand.

```python
dev = yo.device("cpu")

# Three clouds of points.
centers = dev.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
kind = dev.ints(3000, 0, 3, seed=1)
points = centers[kind] + dev.normal((3000, 2), seed=2)

guess = dev.array([[1.0, 1.0], [5.0, 1.0], [1.0, 5.0]])

for _ in range(10):
    # Each row is a point, and each column a cluster.
    distance = ((points[:, None] - guess) ** 2).sum(axis=2)
    nearest = distance.argmin(axis=1)

    member = (nearest[:, None] == dev.arange(3)).astype(yl.f32)
    guess = (member.T @ points) / yo.max(member.sum(axis=0)[:, None], 1)

print(sorted(tuple(round(v) for v in row) for row in guess.tolist()))
```

The output is the three centers, close to `(0, 0)`, `(0, 8)` and `(8, 0)`, in some order.
