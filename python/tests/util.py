"""What the tests share: devices, data, and kernels that apply a function."""

import os
from contextlib import contextmanager

import numpy as np

import yo
import yo.lang as yl

#: Every test runs with and without the optimizer, so that it checks both.
NAME = os.environ.get("YO_DEVICE", "ref")
DEVICES = [yo.device(NAME), yo.device(NAME, optimize=False)]

#: GPUs have groups of threads, but no functions of double precision.
IS_GPU = DEVICES[0].kind == "gpu"

INTS = [yl.u8, yl.u16, yl.u32, yl.u64, yl.i8, yl.i16, yl.i32, yl.i64]
FLOATS = [yl.f16, yl.f32, yl.f64]

#: The elements of one test. The tile does not divide evenly into vectors.
N = 60
GROUPS = 4


def numpy_type(dtype):
    """Returns the type of NumPy that `Array.numpy` gives."""
    names = {
        "u1": "bool",
        "u2": "uint8",
        "u4": "uint8",
        "bf16": "float32",
        "f16": "float16",
        "f32": "float32",
        "f64": "float64",
    }
    kind = "int" if dtype.signed else "uint"

    return np.dtype(names.get(dtype.name, f"{kind}{dtype.bits}"))


def data(dtype, seed=0, n=N * GROUPS):
    """Returns numbers of a type, with its limits among them."""
    rng = np.random.default_rng(seed)

    if dtype in (yl.f16, yl.f32, yl.f64, yl.bf16):
        out = rng.normal(0, 8, n).astype(np.float32)
        out[:6] = [0.0, -0.0, 1.0, -1.0, 0.5, 2.5]
        if dtype == yl.bf16:
            # Keeps the digits that the type has.
            out = (out.view(np.uint32) & 0xFFFF0000).view(np.float32)

        return out.astype(numpy_type(dtype))

    out = rng.integers(dtype.min, dtype.max, n, numpy_type(dtype) if dtype.bits >= 8 else int, True)
    out[:4] = [0, 1, dtype.max, dtype.min]

    return out.astype(numpy_type(dtype))


@yl.kernel
def one(x: yl.ptr(), y: yl.ptr(), f: yl.const, B: yl.const = N):
    i = yl.range(B)
    y[i] = f(x[i])


@yl.kernel
def two(a: yl.ptr(), b: yl.ptr(), y: yl.ptr(), f: yl.const, B: yl.const = N):
    i = yl.range(B)
    y[i] = f(a[i], b[i])


@yl.kernel
def three(a: yl.ptr(), b: yl.ptr(), c: yl.ptr(), y: yl.ptr(), f: yl.const, B: yl.const = N):
    i = yl.range(B)
    y[i] = f(a[i], b[i], c[i])


def apply(f, *inputs, types, out):
    """Applies a function of a kernel to arrays, on each device. Yields the results."""
    kernel = {1: one, 2: two, 3: three}[len(inputs)]

    for dev in DEVICES:
        arrays = [dev.array(x, dtype=t) for x, t in zip(inputs, types)]
        y = dev.empty(N * GROUPS, out)
        kernel[GROUPS](*arrays, y, f=f)

        yield y.numpy()


def check(f, expect, *inputs, types, out, tol=0.0):
    """Compares a function of a kernel with one of NumPy."""
    with np.errstate(all="ignore"):
        want = np.asarray(expect(*inputs)).astype(numpy_type(out))

    for got in apply(f, *inputs, types=types, out=out):
        if tol:
            np.testing.assert_allclose(got, want, rtol=tol, atol=tol)
        else:
            np.testing.assert_array_equal(got, want)


@contextmanager
def raises(kind, *words):
    """Expects an error whose text has all words."""
    try:
        yield
    except kind as e:
        for word in words:
            assert str(word) in str(e), f"{word!r} is not in: {e}"
    else:
        raise AssertionError(f"no {kind.__name__}")
