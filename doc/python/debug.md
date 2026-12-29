# Debugging

Most mistakes in a kernel are found when it is called for the first time, before it runs.

## Errors

| Error           | Raised for                                                                    |
| --------------- | ----------------------------------------------------------------------------- |
| `TypeError`     | an argument of the wrong type, or a Python `if` on a value of the kernel      |
| `ValueError`    | shapes that do not fit                                                        |
| `IndexError`    | a known position outside of an array, or the wrong number of positions        |
| `OverflowError` | a number that does not fit into the type of an array or a parameter           |
| `RuntimeError`  | a function for kernels outside of one, or a value of a kernel after its end   |
| `yo.Error`      | what Yo finds in a kernel, or what a device cannot do. It is a `RuntimeError` |

`yo.Error` names the kernel first:

```python
import yothon as yo


@yo.jit
def shift(x, y):
    i = yo.axis(x)
    y[i] = x[i + 1]


dev = yo.device("cpu")
try:
    shift(dev.ones(4), dev.empty(4))
except yo.Error as error:
    print(error)
    assert str(error).startswith("shift: ")
```

Frequent texts, and what to do:

| The error says                                               | Change                                                                       |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------- |
| Python cannot decide with a value that only the kernel knows | `yo.where`, `yo.when` or `yo.loop(when=...)` in place of `if` and `while`    |
| depends on an axis that ... does not have                    | reduce the axis, or name it on the left side                                 |
| reaches position ..., outside                                | a shorter axis, or [`x.at`](memory.md#next-to-an-array)                      |
| stores into buffer ..., which shares memory with             | one parameter that is read and written, or another array for the result      |
| a value ... is used after its end                            | store it into a [`yo.var`](memory.md#variables) that is made before the loop |
| a loop or a condition of the kernel has no end               | `yo.until` in place of `break`                                               |
| the condition of a block needs to be a single bool           | `yo.where`, `yo.store(..., where=...)`, or `.any()`                          |
| no type has all numbers of                                   | `astype` for one of the two                                                  |
| this device has no instructions for                          | another type; see [Devices](devices.md#what-a-device-can-do)                 |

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
@yo.jit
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

`c.asm` is the machine code of all steps as assembly, for the processor or the GPU:

```python
print(c.asm)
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

## Find what is slow

`YO_TIME=1` prints how long each step takes, in every launch:

```sh
YO_TIME=1 python program.py
```

```text
yo: softmax, step 0: 0.070 ms for 65536 units
yo: softmax, step 1: 0.032 ms for 2048 units
```

The numbers of the steps are those in `c.asm`. A unit is what one thread, or one item of a GPU, does
at once. Each step waits for the one before it, so the whole kernel takes longer than without this.
