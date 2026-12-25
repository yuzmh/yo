# Debugging

Most mistakes in a kernel show up in one of three places: its arguments, its trace, and
its results. The tools for each are below.

## Run on `ref`

The device `ref` runs a kernel as the language defines it, one group at a time, and it
stops with an error at the first access out of bounds, or at an undefined operation such as a
division by zero. It does not find races between groups, or reads of memory that nothing has
written. Write the first version on `ref`, with small arrays:

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def div(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), d: yl.i32, B: yl.const):
    i = yl.range(B)
    y[i] = x[i] // d


dev = yo.device("ref")
x = dev.array([4, 9, 16, 25], yl.i32)
y = dev.empty(4, yl.i32)
try:
    div[1](x, y, 0, B=4)
except yo.Error as error:
    print(error)
```

The launch raises `yo.Error`. Its message names the kernel, where it is defined, and the
operation that failed by its number in `opt`, the [text of the kernel](#look-at-the-kernel). On
`cpu`, the same launch is undefined: it can give any result, or stop the process.

## Turn the optimizer off

`level="none"` leaves out the optimizer of Yo, and keeps the rest. If a kernel gives
different results on `none` and on `balanced`, the optimizer is the place to look, and
the bug is one that should be reported. Run the same launch on both and compare:

```python
bare = yo.device("cpu", level="none")
full = yo.device("cpu")
```

## Look at the kernel

A kernel keeps its variants, and each `Compiled` object shows the code at each stage:

| Property | What it is                                                     |
| -------- | -------------------------------------------------------------- |
| `yl`     | the kernel as Python traced it, in the text form of Yolang     |
| `opt`    | the kernel after Yo's optimizer, for the device                |
| `asm`    | the machine code as assembly text; on `ref`, the same as `opt` |
| `size`   | the size of the code in bytes                                  |

```python
@yl.kernel
def add(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = a[i] + b[i]


dev = yo.device("cpu")
add.compile(dev, B=256)
print(add.variants[0].yl)
print(add.variants[0].opt)
```

Use `compile` to build a variant without a launch, and `variants` to see those that
exist. `variants[k].constants` and `dtypes` tell what each one is for. After the variants come the
kernels for [certain sizes](kernels.md#sizes), whose `sizes` are not empty. See
[Yolang](../yolang/text.md) for how to read the text.

## Counts of the cache

`stats` tells how many launches found their variant, how many had to compile, and how long
compiling took. A kernel that misses on every launch is one whose constants or types change
at each call. Put the changing value into an argument, not a constant, to avoid that.

```python
stats = add.stats
print(stats.hits, stats.misses, stats.variants, stats.sized, stats.seconds)
```

## Errors and what they say

Yo checks the arguments of a launch before it runs anything, so a wrong argument leaves
the arrays as they were. The name in each message is the
parameter that is wrong.

| Message (part of it)                 | Cause and fix                                             |
| ------------------------------------ | --------------------------------------------------------- |
| ``the argument `y` is missing ``     | a parameter or constant has no value; pass it             |
| ``there is no parameter `C` ``       | a keyword names no parameter                              |
| `` `a` is given twice ``             | a parameter is given positionally and by keyword          |
| `takes 4 arguments, not 5`           | too many positional arguments                             |
| `` `b` takes a yothon.Array ``       | a NumPy array was given where an array of the device goes |
| `` `b` takes f32, not i32 ``         | the array has the wrong type; convert it                  |
| `` `b` is on another device ``       | the array belongs to another device                       |
| `` `b`: the array was freed ``       | the array was freed with `free()`                         |
| `say how many groups run`            | the kernel was called without a grid, outside of a kernel |
| `` `n`: 9 is not from 0 to 8 ``      | a number is outside the range of its `yl.scalar`          |
| `` `x` and `y` overlap ``            | two arrays share memory, and one parameter is `noalias`   |
| `` `x` is not aligned to 16 bytes `` | an array does not start where its `align` says            |
| `` `x` needs an annotation ``        | a parameter of a kernel has no annotation                 |
| `returns nothing`                    | a kernel returned a value; kernels write to arrays        |
| `a condition is one Boolean`         | an `if` on a tile; use `yl.select`                        |
| `` `v` has no value ``               | a variable is set on only one side of an `if`             |
