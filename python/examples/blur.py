"""Averages the neighbors of each element, with checks at the edges.

`boundary=True` compares the indices with the extent of the array. Groups that are
inside of it as a whole run a version of the kernel without the checks.
"""

import yothon as yo
import yothon.lang as yl


@yl.kernel
def blur(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const, R: yl.const = 2):
    i = yl.range(B)

    # A `range` of constants is unrolled.
    total = 0.0
    for d in range(-R, R + 1):
        total = total + yl.load(x, i + d, boundary=True, other=0.0)

    yl.store(y, i, total / (2 * R + 1), boundary=True)


if __name__ == "__main__":
    dev = yo.device("ref")
    x = dev.array([float(k % 10) for k in range(100)])
    y = dev.empty(100)

    # The last of the four groups is partly outside.
    blur[4](x, y, B=32)
    print(y.tolist()[:5])
    print(blur.variants[0].versioned, blur.stats)
