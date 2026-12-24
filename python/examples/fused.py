"""Compares expressions of arrays with kernels written by hand."""

import sys
import timeit

import yothon as yo
import yothon.lang as yl


@yl.kernel
def axpy(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const = 1024):
    i = yl.range(B)
    y[i] = a[i] * b[i] + 1


dev = yo.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")


def measure(name, run, count):
    def launch():
        for _ in range(count):
            run()
        dev.sync()

    launch()
    best = min(timeit.repeat(launch, number=1, repeat=15)) / count
    print(f"{name:36} {best * 1e6:9.2f} us")


for n, count in [(1024, 2000), (1 << 22, 10)]:
    a, b, y = dev.uniform(n, seed=1).eval(), dev.uniform(n, seed=2).eval(), dev.empty(n)
    print(f"{n} elements")
    measure("  kernel    y = a * b + 1", lambda: axpy[n // 1024](a, b, y), count)

    def assign():
        y[:] = a * b + 1

    measure("  arrays    y[:] = a * b + 1", assign, count)
    measure("  arrays    (a * b + 1).eval()", lambda: (a * b + 1).eval(), count)
    measure("  arrays    (a * b + 1).sum().eval()", lambda: (a * b + 1).sum().eval(), count)

for n in (256, 1024):
    a = dev.uniform((n, n), seed=1).eval()
    measure(f"{n} x {n}  (a @ a).eval()", lambda: (a @ a).eval(), 5)
