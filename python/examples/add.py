"""Adds two arrays, tile by tile."""

import yothon as yo
import yothon.lang as yl


@yl.kernel
def add(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = a[i] + b[i]


dev = yo.device("ref")
a = dev.ones(shape=1024, dtype=yl.f32)
b = dev.full(shape=1024, value=2.0)
y = dev.empty(shape=1024, dtype=yl.f32)

add[4](a, b, y, B=256)
assert y.tolist() == [3.0] * 1024

print(add.compile(dev, B=256).opt)
