# Performance

A kernel is fast when its memory accesses are regular, its tiles fit the processor, and
it does not wait for the device or the host more than it must. This page lists what to
look at, in the order that usually pays most.

## Measure correctly

Time the launches, not the first one, since the first one compiles the kernel. Wait for the
device before you stop the clock with `dev.sync()`, and repeat the measurement; the least
time of several runs is the one to compare. Use the `Compiled` object or `kernel.stats`
to check that the loop launches only one variant, as a change of a constant compiles again.

The example below measures a launch without a group, which costs the Python side of a
launch and nothing else:

```python
import timeit

import yothon as yo
import yothon.lang as yl


@yl.kernel
def fill(y: yl.ptr(yl.f32)):
    yl.store(y, yl.range(256), 1.0, boundary=True)


dev = yo.device("cpu")
y = dev.empty(256)
fill[1](y)

count = 1000
best = min(timeit.repeat(lambda: fill[0](y), number=count, repeat=3)) / count
print(f"{best * 1e9:.0f} ns per empty launch")
```

## Choose the tile size

The size of the tile, given as a constant, is the first thing to tune. Use
[`yo.tune`](tuning.md) with arrays of the sizes you use, and keep the result.

## Keep accesses regular

An access whose indices follow the tile in order is the cheapest one. A gather or a scatter,
that reads elements at indices from another array, is slower, and an access with `where=` or
`boundary=True` costs a check. Yo removes the check for the groups that lie inside of the
array, so only the edge groups pay for it.

## Give arrays that do not overlap

At each launch, Yo looks whether arrays share memory and whether they are aligned, and
compiles a variant for each case. So a kernel is fast for separate arrays without any
annotation, and still correct when they overlap. `noalias=True` and `align=` turn a slow
case into an error instead of a slower variant. See [Parameters](params.md).

## Use the right level

`level="max"` lets LLVM use O3. It takes longer to compile, and the repository's benchmark
found no kernel that ran faster with it. Measure it on your kernel before you use it; see
[Devices and levels](devices.md).

## Fewer launches

Each launch has a fixed cost on the Python side. Several small kernels can often become one
kernel with a larger grid, or one kernel with a loop. An expression of arrays that is used
several times can be made once with `eval()`, see [Tensors](tensors.md).

## Math

`math="fast"` lets the compiler regroup floating-point operations. Measure before you use it,
and check the results, as described in [Math and precision](math.md).
