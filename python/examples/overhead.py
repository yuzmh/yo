"""Measures what a launch costs apart from the kernel.

A grid without groups goes through everything but the device: binding and checking the
arguments, and finding the variant.
"""

import sys
import timeit

import yothon as yo
import yothon.lang as yl


@yl.kernel
def add(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = a[i] + b[i]


@yl.kernel
def fill(y: yl.ptr(yl.f32), value: yl.f32):
    yl.store(y, yl.range(256), value, boundary=True)


NAME = sys.argv[1] if len(sys.argv) > 1 else "ref"
dev = yo.device(NAME)
a, b, y = dev.ones(1024), dev.ones(1024), dev.empty(1024)


def measure(name, launch, count=200_000):
    launch()
    best = min(timeit.repeat(launch, number=count, repeat=7)) / count
    print(f"{name:32} {best * 1e9:6.0f} ns")


bound = add[0]
measure("add[0](a, b, y, B=256)", lambda: add[0](a, b, y, B=256))
measure("bound(a, b, y, B=256)", lambda: bound(a, b, y, B=256))
measure("fill[0](y, 1.0)", lambda: fill[0](y, 1.0))
measure("an empty function", lambda: None)
