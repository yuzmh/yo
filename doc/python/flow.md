# Loops and conditions

Python runs a kernel once to compile it, so it cannot see a value that only the kernel knows. Loops
and conditions therefore come in two kinds:

- **Python ones**, which run while the kernel is recorded. A `for` over `range` writes its body out
  for each value, and an `if` on a constant takes one way for good.
- **Kernel ones**, which stay in the compiled code: `yo.loop`, `yo.when` and `yo.other`.

A Python `if` or `while` on a value of the kernel raises `TypeError`.

## Written out

```python
import yothon as yo


@yo.func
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
def grow(x, n):
    for t in yo.loop(n):
        x[...] = x + yo.f32(t)


x = dev.zeros(3)
grow(x, 5)
assert x.tolist() == [10.0] * 3
```

The count is a constant or a length, so `n` has no annotation here. For a count that changes from
call to call, use a condition, as below.

Each iteration goes over whole arrays, and starts after the one before it. That is right for the
steps of a simulation. For single elements, use an axis: a loop over them would be slow.

## Until a condition is false

With `when`, the loop ends as soon as the condition is false. It is computed again before each
iteration, so it has to read memory that the loop changes:

```python
@yo.kernel
def solve(a, b, x, error):
    i, j = yo.axes(*a.shape)
    r = yo.var(b.shape)
    error[...] = 1.0
    for _ in yo.loop(1000, when=error[()] > 1e-6):
        r[i] = b[i] - yo.sum(a[i, j] * x[j], j)
        x[i] += r[i] * 0.2
        error[...] = yo.sqrt(yo.sum(r * r))


a = dev.array([[4.0, 1.0], [1.0, 3.0]])
x, error = dev.zeros(2), dev.empty(())
solve(a, dev.array([1.0, 2.0]), x, error)
assert abs(x[0].item() - 1 / 11) < 1e-5 and abs(x[1].item() - 7 / 11) < 1e-5
```

The count is the most iterations. Without it, only the condition ends the loop. This one repeats as
often as a number says:

```python
@yo.kernel
def repeat(x, times: yo.i32):
    done = yo.var((), "i32")
    done[...] = 0
    for _ in yo.loop(when=done[()] < times):
        x[...] = x * 2
        done[...] = done + 1


x = dev.ones(2)
repeat(x, 5)
assert x.tolist() == [32.0] * 2
```

## Conditions

`yo.when` runs a block only if one condition is true, and `yo.other` the block after it if not:

```python
@yo.kernel
def fix(x, bad):
    bad[...] = yo.any(yo.isnan(x))
    with yo.when(bad[()]):
        x[...] = 0
    with yo.other():
        x[...] = x * 2


x, bad = dev.array([1.0, 2.0]), dev.empty((), "u1")
fix(x, bad)
assert x.tolist() == [2.0, 4.0]
```

The condition is a single Boolean, the same for all positions. For one that differs between
elements, use [`yo.where`](memory.md#stores-with-a-condition) or `yo.store(..., where=...)`.

## Limits

- `break`, `continue` and `return` do not work in a `yo.loop`: Python runs its body only once. Use
  `when`.
- Variables of the kernel are made before the loop, see [Memory access](memory.md#variables).
- A Python variable that is set in a `yo.loop` does not carry a value to the next iteration. Store
  it into an array or a `yo.var`.
