# Loops and conditions

Python runs a kernel once to compile it, so it cannot see a value that only the kernel knows. Loops
and conditions therefore come in two kinds:

- **Python ones**, which run while the kernel is recorded. A `for` over `range` writes its body out
  for each value, and an `if` on a constant takes one way for good.
- **Kernel ones**, which stay in the compiled code: `yo.loop`, `yo.until`, `yo.when` and `yo.other`.

A Python `if` or `while` on a value of the kernel raises `TypeError`.

## Written out

```python
import yothon as yo


@yo.kernel
def power(x, n):
    out = 1.0
    for _ in range(n):
        out = out * x
    return out


dev = yo.device("cpu")
assert power(dev.array([2.0, 3.0]), 3).tolist() == [8.0, 27.0]
```

Use this when the count is a constant and small. The code grows with it.

## Loops of the kernel

`yo.loop(n)` runs its body `n` times. It gives the number of the iteration, from 0 on:

```python
@yo.kernel
def grow(x, n: yo.i32):
    for t in yo.loop(n):
        x[...] = x + yo.f32(t)


x = dev.zeros(3)
grow(x, 5)
assert x.tolist() == [10.0] * 3
```

The count is a constant, a length, or a value such as `n` here, which may differ in each call. With
0, the body does not run, and neither does it for a negative value. A negative constant raises
`yo.Error`.

Each iteration goes over whole arrays, and starts after the one before it. That is right for the
steps of a simulation. For single elements, use an axis: a loop over them would be slow.

## Ending early

`yo.until` ends the loop after the iteration in which its condition is true:

```python
@yo.kernel
def solve(a, b, x):
    i, j = yo.axes(a)
    for _ in yo.loop(1000):
        r = yo.bind(b[i] - yo.sum(a[i, j] * x[j], j), i)
        x[...] = x + r * 0.2
        yo.until(yo.sum(r * r) < 1e-12)


a = dev.array([[4.0, 1.0], [1.0, 3.0]])
x = dev.zeros(2)
solve(a, dev.array([1.0, 2.0]), x)
assert abs(x[0].item() - 1 / 11) < 1e-5 and abs(x[1].item() - 7 / 11) < 1e-5
```

The rest of the body still runs, wherever `yo.until` stands in it. The condition has the value that
it had there. Several calls in a body end the loop if one of them is true. `yo.until` belongs to the
innermost loop, and does not work in a block of `yo.when`.

## While a condition is true

`when` is computed before each iteration, also before the first one:

```python
@yo.kernel
def halve(x, limit: yo.f32):
    for _ in yo.loop(when=x.max() > limit):
        x[...] = x / 2


x = dev.array([3.0, 40.0])
halve(x, 6.0)
assert x.tolist() == [0.375, 5.0]
```

The condition has to read memory that the loop changes, or else it would never end.
`yo.loop(n, when=...)` has a limit too. Without one, a condition that stays true never returns.

## Conditions

`yo.when` runs a block only if one condition is true, and `yo.other` the block after it if not:

```python
@yo.kernel
def fix(x, bad):
    bad[...] = yo.any(yo.isnan(x))
    with yo.when(bad):
        x[...] = 0
    with yo.other():
        x[...] = x * 2


x, bad = dev.array([1.0, 2.0]), dev.empty((), "u1")
fix(x, bad)
assert x.tolist() == [2.0, 4.0]
```

The condition is a single Boolean, the same for all positions. For one that differs between
elements, use [`yo.where`](memory.md#stores-with-a-condition) or `yo.store(..., where=...)`.
`yo.other` stands right after the block of `yo.when`. Both can contain loops and other conditions.

## Limits

- `break`, `continue` and `return` do not work in a `yo.loop`: Python runs its body only once. Use
  `yo.until` and `yo.when`.
- [Variables](memory.md#variables) are made before the loop.
- A Python variable that is set in a loop or a block does not have a value after it, and does not
  carry one to the next iteration: `yo.Error` says that the value "is used after its end". Store it
  into an array or a `yo.var`.
- Up to 64 loops and conditions can be in each other.
