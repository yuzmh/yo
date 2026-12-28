# Debugging

Most mistakes in a kernel are found when it is called for the first time, before it runs.

## Errors

| Error        | Raised for                                                                    |
| ------------ | ----------------------------------------------------------------------------- |
| `TypeError`  | an argument of the wrong type, or a Python `if` on a value of the kernel      |
| `ValueError` | shapes that do not fit                                                        |
| `IndexError` | a known position outside of an array, or the wrong number of positions        |
| `yo.Error`   | what Yo finds in a kernel, or what a device cannot do. It is a `RuntimeError` |

`yo.Error` names the kernel first:

```python
import yothon as yo


@yo.kernel
def shift(x, y):
    i = yo.axis(x.shape[0])
    y[i] = x[i + 1]


dev = yo.device("cpu")
try:
    shift(dev.ones(4), dev.empty(4))
except yo.Error as error:
    print(error)
    assert str(error).startswith("shift: ")
```

## What is not checked

Positions that come from the elements of an array are not checked, as in `x[places]`. If a kernel
gives wrong results or stops the process, look at them first. This costs little next to the kernel,
and belongs before it:

```python
def check(places, length):
    ok = (places >= 0) & (places < length)
    assert ok.all().item(), "a position is out of bounds"


check(dev.array([0, 3, 1]), 4)
```

`dev.empty` and `yo.var` have any contents. A kernel that adds to them needs `dev.zeros`, or a store
of zeros.

## Looking at values

`print` in a kernel shows what Python knows, once, when the kernel is compiled. That is good to see
types and shapes:

```python
@yo.func
def f(x):
    y = x.sum(-1)
    print(y)
    return y


f(dev.ones((2, 3)))
```

To see numbers, return the values in between, or store them into an array of their own.

## Look at the kernel

`compile` returns the compiled form, whose `text` is the kernel as Yo understood it:

```python
c = f.compile(dev.ones((2, 3)))
print(c.text)
print(c.steps, c.temp_bytes)
```

- `steps` is the number of parts that run one after another.
- `temp_bytes` is the memory for results in between.
- `args` has the type and shape of each array, and whether the kernel writes to it.

The variable `YO_DUMP` prints later stages, down to the machine code, while a kernel is compiled:

```sh
YO_CACHE=0 YO_DUMP=step,asm python program.py
```

`YO_CACHE=0` is needed, as a kernel from the disk is not compiled again. [How it
works](../how/pipeline.md) explains the stages.
