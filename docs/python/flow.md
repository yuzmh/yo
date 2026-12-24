# Loops and conditions

Python runs a kernel once to compile it, so it cannot see the value of a number that
only the kernel knows. Loops and conditions therefore come in two kinds:

- **Python ones**, which run while the kernel is traced. A `for` over `range(...)` with
  constants is _unrolled_: its body is copied for each value. An `if` on a constant or
  a Python value runs as Python.
- **Kernel ones**, which stay in the compiled code. `for k in yl.loop(n)` is a loop of
  the kernel, and `if` and `while` on values of a kernel are conditions of the kernel.

## Unrolled loops

A `for` over `range` runs when the kernel is traced. Each value of the loop variable
gives a copy of the body:

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def blur(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const, R: yl.const = 2):
    i = yl.range(B)
    total = 0.0
    for d in range(-R, R + 1):
        total = total + yl.load(x, i + d, boundary=True, other=0.0)
    yl.store(y, i, total / (2 * R + 1), boundary=True)


dev = yo.device("ref")
x = dev.array([float(k % 10) for k in range(100)])
y = dev.empty(100)
blur[4](x, y, B=32)
assert [round(v, 4) for v in y.tolist()[:3]] == [0.6, 1.2, 2.0]
```

Use an unrolled loop when the count is a constant and small, as the window of this
blur. The code grows with the count.

## Loops of the kernel

`for k in yl.loop(n)` counts from `0` to `n` exclusive, in the code of the kernel. The
bound may be a value of the kernel, and the step is a positive constant. The
variables that the loop changes are carried from one iteration to the next:

```python
@yl.kernel
def total(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), n: yl.scalar(yl.i32, min=0)):
    s = yl.f32(0)
    for k in yl.loop(n):
        s = s + x[k]
    y[yl.group_id()] = s


dev = yo.device("ref")
x = dev.array([1.0, 2.0, 3.0, 4.0])
y = dev.zeros(1)
total[1](x, y, 4)
assert y.tolist() == [10.0]
```

`yl.loop(start, stop, step)` takes a start too: `yl.loop(2, n, 2)` counts from 2 by 2. Pass `parallel=True` to state that no iteration needs the result of another, which
lets the compiler reorder them. Yo does not check that statement.

A variable that a loop changes must keep its type. `s = yl.f32(0)` and then
`s = s * yl.f32(0.5)` is fine, but a `s` that starts as `i32` and becomes `f32` raises
`TypeError: i32 and f32 do not mix`.

## Conditions

An `if` on a value of the kernel becomes a condition of the compiled code. Each side is
a block, of which only the one that holds runs. Variables that either side changes
come out of the `if` with the value of the side that ran:

```python
@yl.kernel
def clamp(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32)):
    v = x[yl.group_id()]
    if v < 0.0:
        v = 0.0
    y[yl.group_id()] = v


dev = yo.device("ref")
x = dev.array([-1.0, 2.0])
y = dev.empty(2)
clamp[2](x, y)
assert y.tolist() == [0.0, 2.0]
```

The condition must be one Boolean, a scalar. For a tile, use `yl.select`, which chooses
per element without a branch:

```python
@yl.kernel
def relu(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = yl.select(x[i] > 0.0, x[i], 0.0)
```

`yl.select(cond, a, b)` evaluates both `a` and `b`. Use it for tiles, and for scalars
when both results are cheap.

A variable that only one side of an `if` assigns has no value after it when the
condition is false. Using it then raises `ValueError: v has no value ... only one side`.
Give the variable a value before the `if`.

## `while`

`while` on a value of the kernel runs as long as the condition holds:

```python
@yl.kernel
def steps(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
    n = x[0]
    k = yl.i32(0)
    while n > 1:
        n = n // 2
        k = k + 1
    y[0] = k
```

## Helpers: `@yl.func`

A function that a kernel calls is traced like the kernel, so its operations join the
kernel. It is a plain Python function, and it has no loops or conditions of the kernel
unless it has the decorator `@yl.func`:

```python
@yl.func
def is_prime(n):
    """Tests the number by trial division, with a loop of the kernel."""
    prime = n > 1
    d = yl.i32(2)
    while prime and d * d <= n:
        if n % d == 0:
            prime = False
        d += 1
    return prime


@yl.kernel
def count(total: yl.ptr(yl.i32), first: yl.i32):
    n = first + yl.group_id()
    if is_prime(n):
        yl.atomic_add(total, 0, 1)


dev = yo.device("ref")
total = dev.zeros(1, yl.i32)
count[1000](total, 0)
assert total.tolist() == [168]
```

`and`, `or` and `not` work on values of the kernel. `and` computes its right side only
if it is needed, which the `while` above relies on.

## Limits

These statements cannot appear in a traced `if`, `while` or `yl.loop`. Each one gives
an error that names the statement:

| Statement                                       | Error                                                      |
| ----------------------------------------------- | ---------------------------------------------------------- |
| `return` in a condition on values of the kernel | `TypeError: ... no truth value ... \`return\``             |
| `break` in `yl.loop`                            | `TypeError: yl.loop works in a \`for\` ..., \`break\``     |
| `seen.append(...)` in a loop                    | `ValueError: ... from inside of a loop`                    |
| a condition on a tile                           | `TypeError: a condition is one Boolean ...; use yl.select` |

A `return` in a condition of the kernel cannot be expressed in the compiled code. Write
the result into a variable instead, as in `clamp` above.
