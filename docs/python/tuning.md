# Tuning

Some constants of a kernel, such as the tile size `B`, change its speed a great deal, and
the best value depends on the device and on the sizes of the arrays. `yo.tune` launches
a kernel with each combination of constants that you list, measures them, and returns the
fastest:

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def add(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = a[i] + b[i]


dev = yo.device("cpu")
n = 1 << 16
a, b = dev.ones(n), dev.ones(n)
y = dev.empty(n)

best = yo.tune(add, lambda B: n // B, (a, b, y), B=[64, 256, 1024], repeat=3)
print(best.constants, best.seconds)

add[n // best.constants["B"]](a, b, y, **best.constants)
```

The arguments of `yo.tune` are:

- `kernel`, the kernel to measure;
- `grid`, the grid of a launch, or a function of the constants that gives it, as larger
  groups need fewer of them;
- `args`, the arguments of each launch, which must include an array, since it tells the
  device;
- `constants`, keyword arguments with the list of values for each constant;
- `repeat`, how many times each candidate is measured; the least time counts. The default
  is 5;
- `seconds`, the time that the search may take in all; the default is 10;
- `only`, a function of the constants that says whether a combination makes sense, for
  example `only=lambda B: n % B == 0`;
- `remember`, which keeps the result on disk; see below.

The result is a `Tuned` object. Its `constants` is the fastest choice, `seconds` is the
time of one launch with it, `trials` lists all the choices that ran with their times, the
fastest first, and `failed` lists those that could not run, with the reason.

## Search

Up to 64 combinations are all tried. With more, the search tries the combinations that look
good first, and stops when nothing is better or when `seconds` are over. A slow candidate
is dropped early. Each candidate runs once before it is measured, since the first launch
includes compiling.

Measure on the arrays and the device that you will use. A result from small arrays may not
hold for large ones.

## Remembered results

With `remember=True`, the default, the best choice is stored in the cache of Yo, in
`$XDG_CACHE_HOME/yo/tune` (or `$HOME/.cache/yo/tune`). The file is keyed by the name of
the kernel, the device and its level, the choices, and the sizes of the arrays on a
logarithmic scale. A later call with the same key returns the stored result, and
`best.remembered` is true. Use `remember=False` to measure again.

Tuning changes only which constants you launch with. The kernel writes its results as
it always does, so tune with arrays whose results you can check.
