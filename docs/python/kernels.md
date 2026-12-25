# Kernels and launches

A kernel is a Python function with the decorator `@yl.kernel`. Its parameters have
annotations that say what each argument is. Its body describes the work of one
group. A _group_ is one point of the grid; the launch runs one group for each point.

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def scale(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), by: yl.f32, B: yl.const):
    """Multiplies B elements of x by a number, as the group's tile."""
    i = yl.range(B)
    y[i] = x[i] * by


dev = yo.device("cpu")
x = dev.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
y = dev.empty(8, yl.f32)

scale[2](x, y, 10.0, B=4)
assert y.tolist() == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
```

## Groups and the grid

`scale[2]` is the launch. The number in brackets is the grid, here two groups. Group
`g` computes the elements `g * 4` up to `g * 4 + 3`. `yl.range(B)` already contains
that offset, so you must not add the group number to the index again: that would
write out of bounds.

The grid has up to three axes, given as a tuple:

```python
@yl.kernel
def place(y: yl.ptr(yl.i32)):
    a, b, c = (yl.group_id(k) for k in range(3))
    n = yl.grid(0) * yl.grid(1)
    y[c * n + b * yl.grid(0) + a] = a + 10 * b + 100 * c


dev = yo.device("ref")
y = dev.empty((2, 3, 4), yl.i32)
place[4, 3, 2](y)

want = [[[a + 10 * b + 100 * c for a in range(4)] for b in range(3)] for c in range(2)]
assert y.tolist() == want
```

- `yl.group_id(axis)` is the index of this group along one axis.
- `yl.grid(axis)` is the number of groups along that axis.
- `place[0]` is allowed, and runs nothing.

A grid is a whole number, or a tuple of one to three of them. Other
values raise `ValueError`, for example `place[-1]`, `place[1.5]` or `place[1, 2, 3, 4]`. Each
number is less than 2^31, and so is its product with the size of a tile of `yl.range`.

The groups run in any order, possibly at the same time. Two groups must not write the
same element unless they use atomic operations (see [Memory access](memory.md)).

## Variants

Python runs the body of a kernel once for each _variant_. A variant is fixed by:

- the types of the arrays, and whether they overlap or are aligned;
- the types of the [type parameters](generics.md);
- the values of the constants (the parameters annotated `yl.const`);
- the device and its level.

The compiled code is kept, so a second launch with the same variant does not compile
again. The `stats` of a kernel count these events:

```python
@yl.kernel
def add(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = a[i] + b[i]


dev = yo.device("ref")
a = dev.ones(256)
y = dev.empty(256)

for _ in range(5):
    add[4](a, a, y, B=64)

stats = add.stats
assert (stats.hits, stats.misses, stats.variants) == (4, 1, 1)

add[4](a, a, y, B=32)
assert add.stats.variants == 2
```

`hits` counts launches that found their variant, `misses` those that had to compile,
and `variants` the number that exist. `stats.seconds` is the time that launches waited for the
compiler, and `sized` the number of [kernels for certain sizes](#sizes).

Use a constant for sizes that decide the shape of the code, such as the tile size `B`. Use an
argument for numbers that change between launches.

`add.clear()` forgets all variants and resets the statistics.

## Sizes

A variant works for every grid and for every length of its arrays. A few kernels are much faster
if the compiler knows these numbers. If they come back, Yo compiles another kernel for them. This
happens in the background, so no launch waits, and the results stay the same, bit for bit.

These sizes count:

- a length that an index is divided by, as in `x[(i + 1) % x.size]`;
- a length of up to 16 that a loop runs over, as that of a small filter;
- on `cpu`, a grid or length that the innermost index is multiplied by, as in
  `y[yl.group_id(0) * yl.grid(1) + yl.group_id(1)]`.

Others gain nothing, and most kernels have none that count. The numbers and vectors that a launch
gives always stay arguments. Make them constants if the compiler should know them.

A kernel for sizes comes once their launches have taken 10 ms together, or twice as long as it
takes to compile one. On `cpu` it then takes turns with the general one for 32 launches, and is
dropped if it is not faster. A variant keeps up to 8 of them, and those that are not used make
room. `compile` on a grid takes the arguments of a launch, and compiles for them at once:

```python
@yl.kernel
def ring(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = x[(i + 1) % x.size]


dev = yo.device("cpu")
x, y = dev.ones(1000), dev.empty(1024)
fast = ring[16].compile(x, y, B=64)
assert fast.sizes == {"x.size": 1000}
assert ring.stats.sized == 1

ring[16](x, y, B=64)
```

If no size counts, the result is the kernel for all sizes, and its `sizes` are empty.
`@yl.kernel(sized=False)` turns this off for a kernel, and so do the device `ref` and
`level="none"`.

## Compiling ahead

`compile` makes a variant without launching it. It takes the device, and the types or
constants that the annotations leave open:

```python
@yl.kernel
def fill(x: yl.ptr(), y: yl.ptr(yl.f32), K: yl.const = 2):
    i = yl.range(64)
    yl.store(y, i, yl.f32(x[i]) * K, boundary=True)


dev = yo.device("ref")
ready = fill.compile(dev, x=yl.i8, K=5)
assert ready.dtypes == [yl.i8, yl.f32]
assert ready.constants == {"K": 5}

fill[1](dev.ones(64, yl.i8), dev.empty(64), K=5)
assert (fill.stats.hits, fill.stats.misses) == (1, 1)
```

The variant is the one for arrays that do not overlap and that are aligned to 64 bytes, as whole
arrays are.

The result is a `Compiled` object. Its `yl`, `opt` and `asm` properties give the
kernel at each stage; see [Debugging](debug.md). Others tell about the variant: whether its
arrays `overlap` or are `aligned`, whether it has a version without bounds checks
(`versioned`), and whether it computes narrow elements in whole words (`packed`).

## Kernels in kernels

A call without a grid, from the body of another kernel, puts the body of the called
kernel into the one that is compiled:

```python
@yl.kernel
def inner(y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = yl.f32(i) * 2.0


@yl.kernel
def outer(y: yl.ptr(yl.f32)):
    inner(y, B=8)


dev = yo.device("ref")
y = dev.zeros(8)
outer[1](y)
assert y.tolist() == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
```

Helpers that are plain Python functions, without a decorator, are also traced into the
kernel. Only those with a loop or an `if` on values of the kernel need `@yl.func`; see
[Loops and conditions](flow.md).

## Kernel names and documentation

A kernel keeps the name and the docstring of its function. `add.__name__` is `"add"`.
`add.__wrapped__` is the original function.

## Math setting

`@yl.kernel(math="fast")` allows the compiler to change the rounding of floating-point
code. See [Math and precision](math.md) for what it permits.
