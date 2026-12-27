#!/usr/bin/env python3
"""The times of NumPy for some cases of the C programs, for a comparison by eye.
SPDX-License-Identifier: MIT

Usage: OPENBLAS_NUM_THREADS=1 python3 bench/ref/np.py
The columns are the case, its size, and the microseconds of the best run.  Only
matrix products of NumPy use more than one thread.
"""

import time

import numpy as np

rng = np.random.default_rng(1)


def floats(*shape):
    return rng.uniform(-1, 1, shape).astype(np.float32)


def best(name, size, f, seconds=0.03):
    f()
    least, end = float("inf"), time.perf_counter() + seconds
    while time.perf_counter() < end:
        start = time.perf_counter()
        f()
        least = min(least, time.perf_counter() - start)
    print(f"{name:14} {size:13} {least * 1e6:11.3f}")


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


for n in (16, 32, 64, 128, 256, 512, 1024, 2048):
    a, b, c = floats(n, n), floats(n, n), floats(n, n)
    best("mat-f32", f"{n}x{n}x{n}", lambda: np.matmul(a, b, out=c))

a, b = (rng.integers(-128, 128, (256, 256), np.int32) for _ in range(2))
best("mat-i8", "256x256x256", lambda: a @ b)

for n in (2048, 1 << 18, 1 << 24):
    x, y, z = floats(n), floats(n), floats(n)
    best("dot", str(n), lambda: np.dot(x, y))
    best("sum", str(n), lambda: x.sum())
    best("triad", str(n), lambda: np.add(x, 3 * y, out=z))
    best("chain", str(n),
         lambda: np.maximum(np.abs((x + y) * x - y), np.float32(0.5)) * 2)

x, z = floats(1 << 16), floats(1 << 16)
for name in ("exp", "sin", "tanh"):
    best(name, "65536", lambda: getattr(np, name)(x, out=z))

x = floats(256, 1024)
best("softmax", "256x1024", lambda: softmax(x))

x, y = floats(4096, 4096), floats(4096, 4096)
best("turn-f32", "4096x4096", lambda: np.copyto(y, x.T))

x = rng.integers(0, 256, 1 << 22, np.uint8)
best("histogram", "4194304", lambda: np.bincount(x, minlength=256))

x = rng.integers(0, 1 << 63, 1 << 21, np.uint64)
best("popcount", "2097152", lambda: np.bitwise_count(x).sum())
