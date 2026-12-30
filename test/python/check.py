"""Tests of the module yothon, which compare it with NumPy.

python test/python/check.py DEVICE [NAME...]
"""

import re
import sys
from typing import TypeVar

import numpy as np

import yothon as yo

dev = yo.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
rng = np.random.default_rng(7)
tests = {}


def test(f):
    """Add a function to the tests."""
    tests[f.__name__] = f
    return f


def same(have, want, tolerance=0.0):
    """Check that an array is equal to that of NumPy, or close to it."""
    have = np.asarray(have)
    want = np.asarray(want)
    assert have.shape == want.shape, f"{have.shape} is not {want.shape}"
    if tolerance:
        np.testing.assert_allclose(have, want, rtol=tolerance, atol=tolerance)
    else:
        np.testing.assert_array_equal(have, want)


def fails(kind, f, *args, **names):
    """Check that a call raises an error of a kind, and return its text."""
    try:
        f(*args, **names)
    except kind as error:
        return str(error)
    raise AssertionError(f"there is no {kind.__name__}")


def reals(*shape, dtype="f4"):
    """Return random numbers with a fraction."""
    return rng.standard_normal(shape).astype(dtype)


# Arrays


@test
def data():
    """Arrays from buffers, lists and numbers."""
    for kind in "?bBhHiIqQefd":
        n = rng.integers(0, 2 if kind == "?" else 100, (3, 5)).astype(kind)
        same(dev.array(n), n)
        same(dev.array(n[:, ::2]), n[:, ::2])
        same(dev.array(n.T), n.T)
        assert dev.array(n).numpy().dtype == n.dtype
    same(dev.array([[1, 2], [3, 4]]), np.array([[1, 2], [3, 4]], "i4"))
    assert dev.array([1, 2.5]).dtype is yo.f32
    assert dev.array([True]).dtype is yo.u1
    assert dev.array([1 << 40]).tolist() == [1 << 40]
    assert dev.array(3).item() == 3 and dev.array(2.5).ndim == 0
    assert dev.array([1, 2, 3], yo.u4).tolist() == [1, 2, 3]
    assert dev.array([0.5, 2], "bf16").tolist() == [0.5, 2.0]
    assert float(dev.array([2.5])) == 2.5 and int(dev.array(7)) == 7
    assert dev.array([1, 2]).tolist() == [1, 2] and len(dev.zeros((4, 2))) == 4
    assert [x.item() for x in dev.arange(3)] == [0, 1, 2]
    same(dev.arange(2, 9, 3), np.arange(2, 9, 3))
    same(dev.arange(0, 1, 0.125), np.arange(0, 1, 0.125))
    same(dev.full((2, 3), 7), np.full((2, 3), 7))
    fails(ValueError, dev.array, [[1, 2], [3]])
    fails(ValueError, dev.array, [])
    fails(TypeError, dev.array, ["a"])
    fails(TypeError, yo.dtype, "f33")
    fails(yo.Error, yo.device, "gpu")


@test
def operators():
    """Operators, with the shapes and the rounding of NumPy."""
    a, b = reals(4, 1, 5), reals(3, 5)
    x, y = dev.array(a), dev.array(b)
    for f in (
        lambda p, q: p + q, lambda p, q: p - q, lambda p, q: p * q,
        lambda p, q: p / q, lambda p, q: p // q, lambda p, q: p % q,
        lambda p, q: 2 - p, lambda p, q: 1 / q, lambda p, q: p * 0.3 + 1.7,
        lambda p, q: p**2, lambda p, q: p**-3, lambda p, q: abs(p) ** 0.5,
        lambda p, q: abs(p) ** q, lambda p, q: p**0, lambda p, q: -p,
        lambda p, q: 2.0**q,
    ):  # fmt: skip
        same(f(x, y), f(a, b), 1e-4)
    for f in (
        lambda p, q: p < q, lambda p, q: p >= q, lambda p, q: p == p,
        lambda p, q: (p != q) & ~(p > 0), lambda p, q: (p < 0) | (q < 0),
    ):  # fmt: skip
        same(f(x, y), f(a, b))
    for kind in "bhiq":
        a = rng.integers(-50, 50, (4, 6)).astype(kind)
        b = rng.integers(1, 9, (4, 6)).astype(kind) * rng.choice([-1, 1], 6).astype(kind)
        x, y = dev.array(a), dev.array(b)
        for f in (
            lambda p, q: p // q, lambda p, q: p % q, lambda p, q: p // 8,
            lambda p, q: p % 8, lambda p, q: p // 7, lambda p, q: p % 7,
            lambda p, q: p & q, lambda p, q: p ^ 5, lambda p, q: ~p | q,
            lambda p, q: p << 2, lambda p, q: p >> 1, lambda p, q: 100 // q,
        ):  # fmt: skip
            same(f(x, y), f(a, b))
        same(x / y, (a / b).astype("f4"), 1e-6)
    same(np.ones(3, "f4") + dev.ones(3), [2.0] * 3)
    same([1, 2] * dev.array([3, 4]), [3, 8])


@test
def types():
    """The types of results, and conversions."""
    i8, u8, i32, f16, f32, f64 = (
        dev.ones(2, t) for t in (yo.i8, yo.u8, yo.i32, yo.f16, yo.f32, yo.f64)
    )
    assert (i8 + u8).dtype is yo.i16 and (i8 + i32).dtype is yo.i32
    assert (i32 + f16).dtype is yo.f16 and (f32 + f64).dtype is yo.f64
    assert (i32 + 0.5).dtype is yo.f32 and (f16 * 0.5).dtype is yo.f16
    assert (dev.ones(2, yo.bf16) + f16).dtype is yo.f32
    assert (i8 + 1).dtype is yo.i8 and i8.sum().dtype is yo.i32
    fails(TypeError, lambda: dev.ones(2, yo.u64) + i32)
    assert yo.sqrt(i32).dtype is yo.f32
    assert repr(yo.f32) == "f32" and yo.dtype("f32") is yo.f32
    x = dev.array([1.5, -2.5])
    assert x.astype("i32").tolist() == [1, -2]
    assert x.bitcast("u32").tolist() == [0x3FC00000, 0xC0200000]
    fails(TypeError, x.bitcast, "u8")


@test
def functions():
    """Functions of elements."""
    a = reals(300)
    x = dev.array(a)
    for name in "exp sin cos tanh floor ceil cbrt expm1 sinh cosh arctan".split():
        mine = getattr(yo, {"arctan": "atan"}.get(name, name))
        same(mine(x), getattr(np, name)(a), 1e-5)
    same(yo.log(abs(x)), np.log(abs(a)), 1e-5)
    same(yo.where(x > 0, x, 0), np.where(a > 0, a, 0))
    same(yo.max(x, 0.1), np.maximum(a, np.float32(0.1)))
    same(yo.fma(x, x, 1), a * a + 1, 1e-6)
    same(yo.isnan(x / 0 * 0), [True] * 300)
    same(yo.popcount(dev.arange(9)), [0, 1, 1, 2, 1, 2, 2, 3, 1])


@test
def reductions():
    """Reductions over some axes."""
    a = reals(4, 5, 6)
    x = dev.array(a)
    for name in "sum prod min max mean".split():
        for axis in (None, 0, 1, -1, (0, 2), (0, 1, 2)):
            for keep in (False, True):
                want = getattr(a, name)(axis=axis, keepdims=keep)
                same(getattr(x, name)(axis=axis, keepdims=keep), want, 1e-4)
    same((x > 1).any(1), (a > 1).any(1))
    same((x > -2).all(), (a > -2).all())
    a[1, 2, 3] = np.nan
    assert np.isnan(dev.array(a).max().item())
    n = rng.integers(-128, 128, 5000).astype("i1")
    assert dev.array(n).sum().item() == n.astype("i4").sum()
    assert dev.array(n > 0).sum().item() == (n > 0).sum()


@test
def pairs():
    """Sums over all pairs of rows, and over several axes at once."""
    for m, n, count in (70, 90, 128), (33, 40, 100), (300, 200, 64):
        a, b = (rng.integers(0, 2, (rows, count), "u1") for rows in (m, n))
        x, y = dev.array(a, "u1"), dev.array(b, "u1")
        want = (a[:, None] ^ b).sum(-1, "i4")
        differ = x[:, None] ^ y
        same(differ.sum(-1), want)
        same(differ.sum(1, 2), want.sum(1))
        same(differ.sum(0, 2), want.sum(0))
        same(differ.sum(), want.sum())
        same((x.T[:, :, None] ^ y.T[:, None]).sum(0), want)

        p, q = reals(m, count), reals(n, count)
        near = abs(p[:, None] - q)
        x, y = dev.array(p), dev.array(q)
        same(yo.abs(x[:, None] - y).sum(), near.sum(), 1e-3)
        same((x[:, None] * y).max(1, 2), (p[:, None] * q).max((1, 2)), 1e-5)

    a = rng.integers(-9, 9, (24, 40, 70), "i4")
    x = dev.array(a)
    for axes in (), (0, 1), (1, 2), (0, 2), (1,):
        over = axes or None
        same(x.sum(*axes), a.sum(over))
        same(x.max(*axes), a.max(over))
        same((x > 7).any(*axes), (a > 7).any(over))
        same((x > -9).all(*axes), (a > -9).all(over))


@test
def products():
    """The matrix product for few and many axes."""
    for p, q in (
        ((4, 5), (5, 6)), ((5,), (5, 6)), ((4, 5), (5,)), ((5,), (5,)),
        ((3, 4, 5), (5, 6)), ((2, 1, 4, 5), (3, 5, 2)), ((70, 90), (90, 33)),
    ):  # fmt: skip
        a, b = reals(*p), reals(*q)
        same(dev.array(a) @ dev.array(b), a @ b, 1e-4)
    x = dev.array(reals(4, 5))
    fails(ValueError, lambda: x @ x)


@test
def indexing():
    """Reads and writes of parts."""
    a = reals(5, 6, 7)
    x = dev.array(a)
    i = np.array([3, 0, 4, 0])
    for key in (
        1, -1, (1, 2), (1, 2, 3), slice(1, 4), slice(None, None, -1),
        (slice(None), slice(1, 5, 2)), (..., 2), (None, 1), (1, ..., None),
        (slice(4, 0, -2), -2), i, (slice(None), i), (i, 1), (0, slice(2, None), i),
    ):  # fmt: skip
        k = dev.array(i) if key is i else key
        want = a[key]
        if isinstance(key, tuple):
            k = tuple(dev.array(j) if j is i else j for j in key)
            # NumPy moves this axis to the front.
            if type(key[0]) is int and key[-1] is i:
                want = a[0][2:][:, i]
        same(x[k], want)
        b = a.copy()
        y = dev.array(b)
        if key is not i:
            y[k] = 5
            b[key] = 5
            same(y, b)
    y = dev.array(a)
    y[x < 0] = 0
    same(y, np.where(a < 0, 0, a))
    y[1:3] = y[0:2]
    b = np.where(a < 0, 0, a)
    b[1:3] = b[0:2].copy()
    same(y, b)
    fails(IndexError, lambda: x[5])
    fails(IndexError, lambda: x[0, 0, 0, 0])
    fails(IndexError, lambda: x[x > 0])
    fails(ValueError, y.__setitem__, slice(0, 2), dev.zeros((3, 6, 7)))
    fails(TypeError, dev.zeros(3, "i32").__setitem__, 0, 0.5)


@test
def shapes():
    """Other shapes with the same elements."""
    a = reals(4, 6)
    x = dev.array(a)
    same(x.T, a.T)
    same((x + 1).reshape(3, -1), (a + 1).reshape(3, 8))
    same(x.sum(0).reshape(1, 6, 1), a.sum(0).reshape(1, 6, 1), 1e-6)
    same(x.reshape(2, 2, 6).transpose(2, 0, 1), a.reshape(2, 2, 6).transpose(2, 0, 1))
    same(x[None, :, None], a[None, :, None])
    same(x[0].broadcast_to((3, 6)), np.broadcast_to(a[0], (3, 6)))
    fails(ValueError, x.reshape, 5, 5)


@test
def values():
    """An array that is written does not change others that came from it."""
    x = dev.arange(6)
    y, z = x * 2, x.reshape(2, 3)
    n = np.asarray(x)
    x[0] = 100
    assert x.tolist() == [100, 1, 2, 3, 4, 5]
    assert y.tolist() == [0, 2, 4, 6, 8, 10] and z.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert n.tolist() == [0, 1, 2, 3, 4, 5]
    z[1] = 0
    assert z.tolist() == [[0, 1, 2], [0, 0, 0]] and x[5].item() == 5
    for _ in range(1000):
        x = x + 1
    assert x.tolist()[1] == 1001


@test
def memory():
    """The bytes of arrays, without a kernel."""
    a = reals(64, 16)
    x = dev.array(a)
    assert x.nbytes == a.nbytes and x.ptr
    y = x.view(shape=(8, 16), offset=16 * 64)
    same(y, a[16:24])
    x.fill(0)
    same(x, a * 0)
    same(y, a[16:24])

    out = np.zeros(16, "f4")
    y.read(out, offset=64)
    same(out, a[17])
    y.write(a[3], offset=64)
    same(y[1], a[3])
    x.copy_from(y, source_offset=64, offset=128, size=64)
    same(x[2], a[3])
    fails(yo.Error, y.read, out, y.nbytes)
    fails(yo.Error, y.write, a)
    dev.sync()
    assert dev.is_idle and bool(dev.queue) == dev.is_gpu
    before = dev.memused
    z = dev.empty(1 << 20)
    assert dev.memused >= before + z.nbytes

    if dev.is_gpu:
        z = dev.wrap(x.ptr, x.shape, x.dtype)
        same(z, x)
        fails(TypeError, dev.wrap, a)
        return
    data = np.zeros(1024 + 16, "f4")
    data = data[-data.ctypes.data % 64 // 4 :][:1024].reshape(64, 16)
    z = dev.wrap(data)
    assert z.ptr == data.ctypes.data

    @yo.jit
    def change(x):
        x += 1

    change(z)
    dev.sync()
    same(data, np.ones((64, 16), "f4"))
    same(dev.wrap(data.ctypes.data, (4, 4), "f32"), np.ones((4, 4)))
    fails(BufferError, dev.wrap, b"a" * 64)


@yo.jit
def softmax(x, axis):
    """Return positive numbers that add up to 1 along an axis."""
    e = yo.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


@test
def rows():
    """Several steps that read the same large rows, which a GPU runs as one."""
    for shape in (2048, 4096), (4099, 2100):
        a = rng.random(shape, "f4")
        x, mean = dev.array(a), a.mean(1, keepdims=True, dtype="f8")
        e = np.exp(a - a.max(1, keepdims=True), dtype="f8")
        same(softmax(x, 1), e / e.sum(1, keepdims=True), 1e-3)
        same(x.std(1), a.std(1, dtype="f8"), 1e-3)
        same(x.argmax(1), a.argmax(1))
        norm = yo.jit(lambda x: (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True))
        same(norm(x), (a - mean) / a.std(1, keepdims=True, dtype="f8"), 1e-2)


@test
def scans():
    """Sums and the like up to each element."""
    for n in (1, 7, 16, 17, 256, 1000, 5000):
        a = rng.integers(-9, 9, n).astype("i4")
        x = dev.array(a)
        same(x.cumsum(), a.cumsum())
        same(yo.scan("max", x), np.maximum.accumulate(a))
        same(yo.scan("min", x), np.minimum.accumulate(a))
    # In a kernel, a scan consists of blocks.
    a = reals(100000)
    f = yo.jit(lambda x: yo.cumsum(x))
    same(f(dev.array(a)), a.cumsum(dtype="f8"), 1e-2)
    same(dev.ones(70000, "f16").astype("i32").cumsum()[-1], 70000)
    same(yo.scan("max", dev.array(a.astype("f2"))), np.maximum.accumulate(a.astype("f2")))
    a = reals(5, 40, 3)
    for axis in (0, 1, 2):
        same(dev.array(a).cumsum(axis), a.cumsum(axis), 1e-4)
        same(yo.scan("mul", dev.array(a), axis), a.cumprod(axis), 1e-4)
    # The last block may be shorter, and columns are scanned in place.
    for shape in (3, 257), (2, 4099), (300, 7), (1000, 5, 3), (40, 512, 2):
        a = rng.integers(-9, 9, shape, "i4")
        for axis in range(len(shape)):
            same(yo.cumsum(dev.array(a), axis), a.cumsum(axis))
            same(yo.scan("max", dev.array(a), axis), np.maximum.accumulate(a, axis))


@test
def sorts():
    """Sorting of all types."""
    for kind in "bBhHiIqQefd":
        for n in (1, 2, 100, 3000):
            a = rng.integers(0, 100, n).astype(kind)
            if kind in "bhiqefd":
                a = a - np.array(50, kind)
            if kind in "efd" and n > 50:
                a = a / np.array(7, kind)
                a[3] = np.nan
                a[5] = -np.inf
            x = dev.array(a)
            same(x.sort(), np.sort(a))
            same(x.argsort(), np.argsort(a, kind="stable"))
    a = reals(20, 30)
    for axis in (0, 1):
        same(dev.array(a).sort(axis), np.sort(a, axis))
        same(dev.array(a).sort(axis, True), np.flip(np.sort(a, axis), axis))
    assert dev.array([1, 3, 1, 3]).argsort(descending=True).tolist() == [1, 3, 0, 2]
    assert dev.array([0.0, -1.0, -0.0]).argsort().tolist() == [1, 0, 2]
    wide = dev.array([3, -1, 2]).astype("i128")
    assert wide.argsort().tolist() == [1, 2, 0]
    assert (~wide).astype("i64").tolist() == [-4, 0, -3]
    assert ((~wide) >> 64).astype("i64").tolist() == [-1, 0, -1]


@test
def large():
    """Long rows, also with many equal or very different numbers."""
    n = 100000
    few = rng.integers(0, 3, n).astype("i4")
    far = reals(n)
    far[7] = 1e30
    near = rng.integers(0, 1000, n).astype("i8")
    near[[5, 50000]] = 1 << 62, -(1 << 62)
    holes = reals(n)
    holes[::3] = np.nan
    bytes_ = rng.integers(-128, 128, n).astype("i1")
    for a in (few, far, near, holes, bytes_, np.ones(n, "f4"), np.arange(n)[::-1].copy()):
        x = dev.array(a)
        same(x.sort(), np.sort(a))
        same(x.argsort(), np.argsort(a, kind="stable"))
    a = reals(2, n)
    same(dev.array(a).sort(), np.sort(a))
    same(dev.array(few).cumsum(), few.cumsum())
    same(yo.scan("max", dev.array(few.reshape(2, -1))), np.maximum.accumulate(few))
    f = yo.jit(lambda x: (x.sort(), x.argsort()))
    y, i = f(dev.array(holes[:5000]))
    same(y, np.sort(holes[:5000]))
    same(i, np.argsort(holes[:5000], kind="stable"))


# Kernels and functions


@test
def kernels():
    """Kernels that store and update."""
    @yo.jit
    def matmul(a, b, y):
        i, j, k = yo.axes(*y.shape, b.shape[0])
        y[i, j] = yo.sum(a[i, k] * b[k, j], k)

    for n in (3, 40):
        a, b = reals(n, 8), reals(8, 5)
        y = dev.empty((n, 5))
        matmul(dev.array(a), dev.array(b), y)
        same(y, a @ b, 1e-5)

    # An update adds up what a store would have to choose from.
    @yo.jit
    def add_up(a, b, y, h, c):
        i, j, k = yo.axes(*y.shape, b.shape[0])
        y[i, j] += a[i, k] * b[k, j]
        n = yo.axis(c.shape[0])
        h[c[n]] += 1
        yo.update("max", h[c[n]], n.astype("i32"), where=c[n] == 2)
        yo.store(h[n], -1, where=(n == 3))

    h = dev.zeros(4, "i32")
    add_up(dev.array(a), dev.array(b), y, h, dev.array([0, 2, 0, 1]))
    same(y, 2 * (a @ b), 1e-5)
    assert h.tolist() == [2, 1, 1, -1]

    @yo.jit
    def local(x, y):
        s = x[0]
        s += 5
        x[1] = s
        x -= 1
        y[...] = x[::-1]

    x, y = dev.array([1, 2, 3]), dev.empty(3, "i32")
    local(x, y)
    assert x.tolist() == [0, 5, 2] and y.tolist() == [2, 5, 0]

    @yo.jit
    def outer(x):
        local(x, x_copy := yo.var(3, "i32"))
        x[...] = x_copy * 2

    outer(x)
    assert x.tolist() == [2, 8, -2], x


@test
def flow():
    """Loops and conditions."""
    @yo.jit
    def run(x, c, steps):
        for t in yo.loop(steps):
            x[0] += t.astype("i32")
        for _ in yo.loop(when=c[()] < 10):
            with yo.when(c[()] < 5):
                x[1] += 1
            with yo.other():
                x[1] += 100
                with yo.when(c[()] == 7):
                    x[2] = 1
            c += 1

    x, c = dev.zeros(3, "i32"), dev.zeros((), "i32")
    run(x, c, 5)
    assert x.tolist() == [10, 505, 1] and c.item() == 10

    @yo.jit
    def wrong(x):
        if x[0] > 0:
            x[0] = 1

    assert "yo.when" in fails(TypeError, wrong, x)

    @yo.jit
    def left(x):
        for _ in yo.loop(3):
            break

    fails(yo.Error, left, x)

    @yo.jit
    def nested(x):
        out = yo.var((), "i32")
        out[...] = 0
        with yo.when(x[0] > 0):
            with yo.when(x[1] > 0):
                out += 1
            with yo.other():
                out += 2
        with yo.other():
            out += 4
        return out

    for n, want in ([1, 1], 1), ([1, -1], 2), ([-1, 1], 4):
        assert nested(dev.array(n)).item() == want
    run(x, dev.zeros((), "i32"), 5)


@test
def numbers():
    """Numbers that change, and constants."""
    seen = []

    @yo.jit
    def scale(x, by: yo.f32, plus: yo.i64, power):
        seen.append(power)
        x[...] = x**power * by + plus

    x = dev.array([1.0, 2.0])
    scale(x, 0.5, 1, power=2)
    assert x.tolist() == [1.5, 3.0]
    scale(x, 2, 3, 2)
    assert x.tolist() == [7.5, 21.0] and len(seen) == 1
    scale(x, 1, 0, 1)
    assert len(seen) == 2
    fails(TypeError, scale, x, 1, 0.5, 1)
    fails(TypeError, scale, x)
    fails(TypeError, scale, x, 1, 1, 1, 1)


@test
def halves():
    """Numbers of 64 bits that become F16 or BF16, with a single rounding."""

    @yo.jit
    def times[T: yo.Float](x: yo.Array[T, "n"], by: T):
        return x * by

    for dtype in ("f16", "bf16"):
        same(times(dev.ones(3, dtype), 0.25).astype("f32"), [0.25] * 3)

    # Processors have no instructions for BF16, and calls would be slow.
    asm = times.compile(dev.ones(3, "bf16"), 0.25).asm
    assert "bf2" not in asm

    # F32 cannot tell these from the middle of two neighbors.
    middle = 1 + np.arange(1, 512, 2) / 256
    x = np.concatenate([middle * (1 + d) for d in (-1e-12, 0, 1e-12)] + [reals(500)])
    x = np.concatenate([x, -x]).astype("f8")
    digits, power = np.frexp(x)
    want = np.ldexp(np.rint(digits * 256), power - 8)
    same(dev.array(x).astype("bf16").astype("f64"), want)

    rare = np.array([0, -0.0, np.inf, -np.inf, np.nan, 1e300, -1e300, 1e-300])
    want = [0, 0, np.inf, -np.inf, np.nan, np.inf, -np.inf, 0]
    same(dev.array(rare).astype("bf16").astype("f64"), want)


@test
def remainders():
    """The rest of a division of doubles is exact, whatever their sizes are."""
    power = rng.integers(-1074, 1023, 4000)
    x = np.concatenate([np.ldexp(rng.random(4000) - 0.5, power), reals(500), -reals(500)])
    y = rng.permutation(x)
    x[:9] = 1e308, -6.0, 5e-324, -0.0, 7.0, -7.0, np.inf, 1.0, np.nan
    y[:9] = 5e-324, 3.0, 1e308, 2.0, np.inf, 1e-310, 2.0, 0.0, 1.0
    with np.errstate(all="ignore"):
        want = np.fmod(x, y)
    got = np.asarray(yo.rem(dev.array(x), dev.array(y)))
    assert np.array_equal(got, want, equal_nan=True)
    assert np.array_equal(np.signbit(got[:6]), np.signbit(want[:6]))


@test
def lists():
    """Lists keep all digits that the wanted type has."""
    assert dev.array([0.1, 1e-300], "f64").tolist() == [0.1, 1e-300]
    assert (dev.zeros(2, "f64") + [0.1, 0.2]).tolist() == [0.1, 0.2]
    x = dev.zeros(2, "f64")
    x[:] = [0.1, 0.2]
    assert x.tolist() == [0.1, 0.2]
    assert (dev.zeros(2) + [0.1, 0.2]).dtype is yo.f32


@test
def generics():
    """Parameters of types and lengths."""
    @yo.jit
    def fill[T: yo.Float, N](x: yo.Array[T, "n", N], y: yo.Array[T, "n"], b: T):
        assert isinstance(N, int) and isinstance(T, yo.DType)
        n = x.shape[0]
        i, j = yo.axes(n, N)
        x[i, j] = T(i) * b + n
        y[...] = x.sum(1)

    for n, m, t in ((3, 2, "f32"), (5, 2, "f32"), (3, 4, "f64"), (70, 2, "f32")):
        x, y = dev.empty((n, m), t), dev.empty(n, t)
        fill(x, y, 0.5)
        want = np.arange(n)[:, None] * 0.5 + n + np.zeros((1, m))
        same(x, want)
        same(y, want.sum(1), 1e-6)
    fails(TypeError, fill, dev.zeros((3, 2), "i32"), dev.zeros(3, "i32"), 1)
    fails(TypeError, fill, dev.zeros((3, 2)), dev.zeros(3, "f64"), 1)
    fails(yo.Error, fill, dev.zeros((3, 2)), dev.zeros(4), 1)

    T = TypeVar("T")

    @yo.jit
    def halves(x: yo.Array[T, ...]):
        return x[: x.shape[0] // 2], x.astype(T)

    a, b = halves(dev.arange(6))
    assert a.tolist() == [0, 1, 2] and b.dtype is yo.i32

    @yo.jit
    def middle(x: yo.f32["n"]):
        n = x.shape[0]
        return x[1 : n - 1], x[-1], yo.mean(x)

    @yo.jit
    def inner(x: yo.f32["n"], y: yo.f32["n"]):
        return x * y + x.shape[0]

    @yo.jit
    def outer(x: yo.f32["n"], y: yo.f32["n"]):
        n = x.shape[0]
        return inner(x, y).reshape(n, 1), x[None] @ y[:, None], x * (n * 2)

    for n in (3, 9):
        a, b, c = outer(dev.arange(n, dtype="f32"), dev.ones(n))
        same(a, (np.arange(n) + n)[:, None])
        same(b, [[n * (n - 1) / 2]])
        same(c, np.arange(n) * n * 2)

    for n in (5, 9):
        a, b, c = middle(dev.arange(n, dtype="f32"))
        same(a, np.arange(1, n - 1))
        assert b.item() == n - 1 and c.item() == (n - 1) / 2


@test
def results():
    """Functions that return arrays."""
    weights = dev.array([1.0, 2.0, 3.0])

    @yo.jit
    def f(x):
        total = yo.var((), "f32")
        total[...] = 0
        for _ in yo.loop(3):
            total += (x * weights).sum()
        return total, x + weights, 7

    a, b, c = f(dev.ones(3))
    assert a.item() == 18 and b.tolist() == [2, 3, 4] and c.item() == 7
    weights[0] = 100
    assert f(dev.ones(3))[1].tolist() == [2, 3, 4]

    @yo.jit
    def twice(g, x):
        return g(g(x))

    square = yo.jit(lambda x: x * x)
    assert twice(square, dev.array([2.0])).tolist() == [16]

    @yo.jit
    def everything(x):
        y = x.cumsum(1)
        z = x.sort(1)
        return y, z, x.reshape(-1), x.reshape(3, -1)

    a = reals(6, 20)
    y, z, r, q = everything(dev.array(a))
    same(y, a.cumsum(1), 1e-4)
    same(z, np.sort(a, 1))
    same(r, a.reshape(-1))
    same(q, a.reshape(3, -1))


@test
def waiting():
    """Kernels that return one array become a part of what needs it."""
    seen = []

    @yo.jit
    def scale(x, by: yo.f32, plus: yo.i64):
        seen.append(0)
        return x * by + plus

    @yo.jit
    def total(x):
        return x.sum()

    a = reals(5, 7)
    x = dev.array(a)
    y = scale(scale(x, 2.5, 1), by=-0.3, plus=4)
    x[0] = 0
    want = (a * np.float32(2.5) + 1) * np.float32(-0.3) + 4
    same(y + 1, want + 1, 1e-6)
    same(y, want, 1e-6)
    same(total(scale(y, 3.0, 2) * 2), ((want * 3 + 2) * 2).sum(), 1e-4)
    same(scale(dev.array(2.0), 3, 1) + 1, 8)
    same(total(scale(total(x), 2, 0)), a[1:].sum() * 2, 1e-4)
    assert len(seen) == 2

    # What a second kernel needs gets memory, unless it is larger than its inputs.
    b, c = dev.array(reals(1024)), dev.array(reals(1024, 512))
    for y, grows in (c * 2 + 1, True), (b[:, None] + b, False):
        first = total(y).item()
        dev.sync()
        dev.trim()
        before = dev.memused
        assert total(y).item() == first
        dev.sync()
        dev.trim()
        assert (dev.memused - before >= y.size * 4) == grows

    # Variables, loops and other arrays also become a part of the kernel.
    weights = dev.array([1.0, 2.0, 3.0])

    @yo.jit
    def power(x, n: yo.i32):
        y = yo.var(x)
        for _ in yo.loop(n):
            y[...] = y * weights
        return y

    y = power(dev.ones(3) + 1, 3)
    weights[0] = 9
    same(y, [2, 16, 54])
    same(power(y - 1, 1) + weights, [10, 32, 162])

    # The body runs in a kernel that needs an array which waits.
    late = scale(dev.ones(3), 2, 0)
    uses = yo.jit(lambda x: x + late)
    same(uses(dev.ones(3)), [3] * 3)

    # Its axes become those of the result in a kernel too.
    @yo.jit
    def turned(x):
        j, i = yo.axes(x.shape[1], x.shape[0])
        return x[i, j]

    @yo.jit
    def rows(x):
        j, i = yo.axes(x.shape[1], x.shape[0])
        return turned(x)[j, i] * yo.f32(j)

    a = x.numpy()
    same(rows(x), a.T * np.arange(7)[:, None], 1e-6)
    same(yo.jit(lambda x: turned(x) @ x)(x), a.T @ a, 1e-5)

    # A value that a long formula reads twice is computed once.
    def waves(x):
        for _ in range(20):
            x = yo.sin(x) * 0.5 + x
        return x

    assert yo.jit(waves).compile(x).steps == 1
    same(yo.jit(waves)(x), waves(x), 1e-5)

    # Long chains and loops end.
    turn = yo.jit(lambda x: (x + x.T) * 0.5)
    
    @yo.jit
    def move(x):
        i = yo.axis(x)
        return x[(i + 1) % x.shape[0]] + x[i]

    y, z = dev.array(a[:, :5]), dev.ones(8)
    for _ in range(100):
        y, z = turn(y), move(z) * 0.5
    same(y, (a[:, :5] + a[:, :5].T) / 2, 1e-5)
    same(z, [1] * 8)

    # One in another device or without elements is an error.
    fails(TypeError, scale, x, "a", 1)
    fails(ValueError, lambda: scale(dev.ones((2, 3)), 1, 1) @ dev.ones((2, 3)))


@test
def meeting():
    """Arrays of two devices never meet, and the error is always the same."""
    far = yo.device("cpu", threads=1)
    x, y, z = dev.ones(4), far.ones(4), dev.ones(4)
    add = yo.jit(lambda x, y: x + y)
    total = yo.jit(lambda x, y: (x * y).sum())
    both = yo.jit(lambda x, y: (x + 1, y + 1))
    uses = yo.jit(lambda y: y + x)

    @yo.jit
    def copy(x, y):
        y[...] = x

    for call in (
        lambda: x + y, lambda: yo.where(x > 0, y, y), lambda: yo.concat([x, y]),
        lambda: x[far.array([0, 1])], lambda: x.__setitem__(slice(1, 3), far.ones(2)),
        lambda: x.__setitem__(far.array([0, 1]), 2), lambda: x.copy_from(y),
        lambda: add(x, y), lambda: total(x, y), lambda: both(x, y), lambda: copy(x, y),
        lambda: uses(y), lambda: add(x, x, out=far.empty(4)),
        lambda: total(x, x, out=far.empty(())), lambda: add.compile(x, x)(x, y),
        lambda: add.compile(x, x)(y, y), lambda: copy.compile(x, z)(x, y),
    ):  # fmt: skip
        assert "two devices" in fails(ValueError, call)
    fails(TypeError, add, 1.0, 2.0)
    same(add(x, y.to(dev)), [2] * 4)
    same(x, [1] * 4)
    same(y, [1] * 4)


@test
def shorts():
    """Sums over short axes, rests of all sizes, and results in another shape."""
    a = rng.random((40, 24, 96), "f4")
    x = dev.array(a)
    same(x.mean((0, 2)), a.mean((0, 2)), 1e-4)
    same(x.sum((0, 1)), a.sum((0, 1)), 1e-4)
    same(((x - x.mean(2, keepdims=True)) ** 2).sum(2), a.var(2) * 96, 1e-3)
    same(x.reshape(1, -1).cumsum(1).reshape(-1), a.reshape(-1).cumsum(), 1e-3)

    b = np.array([1e30, -1e30, 7, 5.5, 3e38, 1e-40, -0.0], "f4")
    c = np.array([3, 0.7, 1e30, -2, 1.5e-38, 3e-41, 4], "f4")
    rest = yo.jit(lambda x, y: (x % y, x - x))(dev.array(b), dev.array(c))[0]
    same(rest, np.mod(b, c))

    # The axis changes nothing, but it adds twice.
    @yo.jit
    def twice(y):
        i = yo.axis(2)
        yo.update("add", y[i // 4], 1)

    y = dev.zeros(3)
    twice(y)
    same(y, [2, 0, 0])


@test
def shortcuts():
    """Short functions, on arrays and in kernels."""
    a = rng.random((6, 50), "f4")
    x = dev.array(a)
    e = np.exp(a)
    same(softmax(x, 1), e / e.sum(1, keepdims=True), 1e-5)
    same(softmax(x, 0), e / e.sum(0), 1e-5)
    same(yo.norm(x), np.linalg.norm(a), 1e-5)
    same(yo.norm(x, axis=1), np.linalg.norm(a, axis=1), 1e-5)
    for axis in (0, 1, -1):
        places = np.argsort(a, axis).astype("i4")
        want = np.take_along_axis(a, places, axis)
        same(yo.take_along_axis(x, dev.array(places), axis), want)

    b = rng.integers(0, 10, (30, 40), "i4")
    w = rng.integers(0, 5, (30, 40)).astype("f4")
    y = dev.array(b)
    same(yo.bincount(y, 10), np.bincount(b.ravel(), minlength=10))
    want = np.bincount(b.ravel(), w.ravel(), 10)
    same(yo.bincount(y, 10, dev.array(w)), want, 1e-6)

    r = dev.random((100, 200), 3)
    c = r.numpy()
    assert r.shape == (100, 200) and c.min() >= 0 and c.max() < 1
    assert abs(c.mean() - 0.5) < 0.01 and len(np.unique(c)) > 19900
    assert abs(np.corrcoef(c.ravel()[1:], c.ravel()[:-1])[0, 1]) < 0.03
    same(dev.random([100, 200], 3), c)
    assert (dev.random((100, 200), 4).numpy() != c).any()


@test
def reshapes():
    """Sums and products of tensors whose shape a kernel changes."""
    a = rng.integers(0, 9, (6, 1, 8, 10), "i4")
    x = dev.array(a)
    for shape in (
        (-1,), (48, 10), (6, 80), (6, 2, 4, 10), (12, 40), (3, 2, 80), (5, 96), (480, 1),
        (1, 6, 1, 80),
    ):  # fmt: skip
        b = a.reshape(shape)
        for f in (
            lambda x: x + 1, lambda x: x.sum(-1), lambda x: x.sum(0), lambda x: x[::-1] * 2,
            lambda x: x.T + x.T, lambda x: x.reshape(-1).cumsum(0),
        ):  # fmt: skip
            same(yo.jit(lambda x: f(x.reshape(shape)))(x), f(b))
            g = yo.jit(lambda x: f((x * x).reshape(shape)).reshape(-1))
            same(g(x), f((a * a).reshape(shape)).reshape(-1))

    # Several axes store along one dimension, also behind its start.
    @yo.jit
    def store(x):
        y = yo.var(500, "i32")
        y[...] = 7
        i, j, k = yo.axes(6, 8, 10)
        y[i * 80 + j * 10 + k + 5] = x[i, 0, j, k]
        return y

    want = np.full(500, 7)
    want[5:485] = a.ravel()
    same(store(x), want)


@test
def given():
    """Arrays that a call gets for its results."""
    scale = yo.jit(lambda x, by: x * by)

    @yo.jit
    def both(x: yo.f32["n"]):
        return x + 1, x[x.shape[0] - 1 - yo.axis(x)]

    x, y = dev.array([1.0, 2.0, 3.0]), dev.empty(3)
    ptr = y.ptr
    assert scale(x, 2, out=y) is y and y.ptr == ptr
    same(y, [2, 4, 6])
    old = y + 0
    scale(y + 1, 2, out=y)
    same(y, [6, 10, 14])
    same(old, [2, 4, 6])
    scale(y, 0.5, out=y)
    same(y, [3, 5, 7])

    # Nothing else that has the memory sees the result.
    part = y[1:]
    other = y.view()
    scale(x, 1, out=y)
    same(y, [1, 2, 3])
    same(part, [5, 7])
    same(other, [3, 5, 7])

    both(x, out=(x, y))
    same(x, [2, 3, 4])
    same(y, [3, 2, 1])
    both(y, out=(x, y))
    same(x, [4, 3, 2])
    same(y, [1, 2, 3])

    @yo.jit
    def inside(x, y):
        scale(x, 3, out=y)

    inside(x, y)
    same(y, [12, 9, 6])

    @yo.jit
    def named(x, out):
        out[...] = x

    named(x, out=y)
    same(y, [4, 3, 2])
    fails(ValueError, scale, x, 2, out=dev.empty(4))
    fails(ValueError, scale, x, 2, out=dev.empty(3, "i32"))
    fails(TypeError, scale, x, 2, out=[1])
    fails(TypeError, both, x, out=y)
    fails(TypeError, inside, x, y, out=y)


@test
def unmoved():
    """Views that move nothing share memory, and still are values of their own."""
    a = np.arange(24, dtype="f4").reshape(2, 3, 4)
    x = dev.array(a).eval()
    views = [
        lambda x: x[None],
        lambda x: x[:, None, :, :, None],
        lambda x: x[:],
        lambda x: x[1:],
        lambda x: x[:, ::-1],
        lambda x: x[:, :2],
        lambda x: x[:1][0],
        lambda x: x.transpose(0, 1, 2),
        lambda x: x.transpose(1, 0, 2),
        lambda x: x.reshape(24, 1).transpose(1, 0),
        lambda x: x.reshape(2, 1, 12).transpose(1, 0, 2),
        lambda x: x.reshape(1, 24)[0],
    ]
    for f in views:
        same(f(x), f(a))

    y, z = x[None], x[:]
    y[0, 0, 0, 0] = 99
    same(x, a)
    x[...] = 5
    same(z, a)
    assert y[0, 0, 0, 0].item() == 99 and y[0, 0, 0, 1].item() == 1


@test
def nested():
    """Loops inside of conditions, which begin with memory from outside."""
    @yo.jit
    def f(x, n: yo.i32, flag):
        y, z = yo.var(x.shape, x.dtype), yo.var(x.shape, x.dtype)
        i = yo.axes(x)[0]
        last = x.shape[0] - 1 - i
        y[...] = x * 2
        old = yo.bind(y[i] + 0, i)
        with yo.when(flag):
            for _ in yo.loop(n):
                z[i] = y[last] + 1
                y[i] = z[last] * 3
        with yo.other():
            y[...] = y - 1
        return y, old, y + x

    a = np.arange(100, dtype="f4")
    for n in range(4):
        for flag in (False, True):
            y = a * 2
            for _ in range(n if flag else 0):
                y = (y + 1) * 3
            y = y if flag else y - 1
            for out, want in zip(f(dev.array(a), n, flag), (y, a * 2, y + a)):
                same(out, want)


@test
def near():
    """Sorts of integers that are close to each other, and of the furthest ones."""
    r = np.random.default_rng(3)
    for kind in ("i16", "i32", "i64", "u32", "u64"):
        info = np.iinfo({"i": "int", "u": "uint"}[kind[0]] + kind[1:])
        ranges = [(7, 8), (0, 200), (info.max - 300, info.max), (info.min, info.max)]
        if info.min:
            ranges.append((-5, 5))
        for low, high in ranges:
            a = r.integers(low, high, 70001, dtype=info.dtype, endpoint=True)
            x = dev.array(a)
            same(x.sort(), np.sort(a))
            same(x.argsort(), np.argsort(a, kind="stable"))


@test
def saved():
    """Compiled kernels as bytes, and what is known about them."""
    @yo.jit
    def f(x: yo.f32["n"], by: yo.f32, plus):
        return x * by + plus

    c = f.compile(dev.ones(4), 2.0, 1)
    g = dev.load(c.save())
    assert g(dev.ones(7), 3.0).tolist() == [4.0] * 7
    assert c.steps == 1 and "yo." in c.text and "step0" in c.asm
    assert c.args == [
        (yo.f32, (None,), False), (yo.i64, (1,), False), (yo.f32, (None,), True)
    ]  # fmt: skip
    fails(ValueError, dev.load, b"nothing")

    # Rounds of a sort are equal steps, which have one function.
    ready = yo.jit(lambda x: x.sort()).compile(dev.zeros(1000, "u32"))
    names = set(re.findall(r"\bstep\d+(?=[:(])", ready.asm))
    assert 0 < len(names) < ready.steps
    assert f.__name__ == "f"


@test
def rounding():
    """Division that rounds down, also for positions."""
    x = np.arange(-9, 10)
    for dtype in ("i1", "i4", "i8", "f4", "f8"):
        a = x.astype(dtype)
        for n in (-4, -3, 1, 3, 4):
            same(dev.array(a) // n, a // n)
            same(dev.array(a) % n, a % n)
            b = np.full(19, n).astype(dtype)
            same(dev.array(a) // dev.array(b), a // b)
            same(dev.array(a) % dev.array(b), a % b)

    @yo.jit
    def turn(x, k):
        i = yo.axis(x)
        return x[(i - k) % x.shape[0]] + yo.f32((i - k) // 4) * 0

    y = reals(10)
    for k in (-13, 0, 3, 25):
        same(turn(dev.array(y), k), np.roll(y, k))


@test
def edges():
    """Elements next to an array."""
    x = reals(5, 4)

    @yo.jit
    def look(x, di, dj, edge):
        i, j = yo.axes(x)
        return x.at(i + di, j + dj, edge=edge)

    modes = {"clamp": "edge", "wrap": "wrap", "reflect": "reflect", 7.0: "constant"}
    for edge, mode in modes.items():
        more = {"constant_values": 7} if mode == "constant" else {}
        wide = np.pad(x, 3, mode, **more)
        for di, dj in ((0, 0), (-3, 2), (2, -1)):
            want = wide[3 + di : 8 + di, 3 + dj : 7 + dj]
            same(look(dev.array(x), di, dj, edge), want)

    @yo.jit
    def second(x: yo.f32["n"]):
        return x.at(yo.axis(x) + 1, edge=0)

    for n in (3, 5):
        same(second(dev.ones(n)), [1.0] * (n - 1) + [0.0])
    same(dev.array(x).at(dev.array([-1, 9]), 0), x[[0, 4], 0])
    fails(ValueError, lambda: dev.array(x).at(0, 0, edge="mirror"))
    fails(IndexError, dev.array(x).at, 0, 0, 0)


@test
def shorter():
    """What is there to write less: axes of arrays, axes of results, variables."""
    a, b = reals(3, 4, 5), reals(3, 5, 6)

    @yo.jit
    def products(a, b):
        n, i, j, k = yo.axes(a.shape[0], a.shape[1], b.shape[2], b.shape[1])
        return yo.sum(a[n, i, k] * b[n, k, j], k)

    same(products(dev.array(a), dev.array(b)), a @ b, 1e-5)

    @yo.jit
    def order(x):
        j, i = yo.axes(x.shape[1], x.shape[0])
        return x[i, j], yo.bind(x[i, j], i, j), x[0, 0]

    t, x, one = order(dev.array(a[0]))
    same(t, a[0].T)
    same(x, a[0])
    same(one, a[0, 0, 0])

    @yo.jit
    def keep(x, y):
        old = yo.var(x)
        small = yo.var(x, "i8")
        x[...] = 0
        y[...] = old + small

    x, y = dev.array([1.5, -2.5]), dev.empty(2)
    keep(x, y)
    same(y, [2.5, -4.5])
    assert dev.zeros(dev.ones((2, 3), "i8")).dtype == yo.i8
    assert dev.empty(dev.ones((2, 3)), "f64").dtype == yo.f64


@test
def ends():
    """Loops whose end depends on the launch."""
    @yo.jit
    def count(x, most: yo.i32, limit: yo.f32):
        for t in yo.loop(most):
            x[...] = x + 1
            yo.until(x[0] >= limit)

    for most, limit, want in ((0, 9, 0), (3, 9, 3), (100, 5, 5), (-2, 1, 0)):
        x = dev.zeros(2)
        count(x, most, limit)
        same(x, [want] * 2)

    @yo.jit
    def both(x, t):
        for i in yo.loop(50, when=x[1] < 20):
            x[...] = x + 1
            t[...] = i.astype("i32")
            yo.until(x[0] == 7)
            yo.until(x[0] == 4)

    for start, want in (((0, 0), 4), ((5, 0), 7), ((8, 15), 13)):
        x, t = dev.array([float(n) for n in start]), dev.zeros((), "i32")
        both(x, t)
        assert x[0].item() == want
        assert t.item() == want - start[0] - 1

    @yo.jit
    def nested(x):
        for _ in yo.loop(3):
            for _ in yo.loop(10):
                x[...] = x + 1
                yo.until(x[0] % 4 == 0)

    x = dev.zeros(1)
    nested(x)
    same(x, [12])

    @yo.jit
    def outside(x):
        yo.until(x[0] > 1)

    fails(RuntimeError, outside, dev.zeros(1))


@test
def helpers():
    """Functions that are made of others."""
    a, b, c = reals(4, 5), reals(5, 6), reals(4, 6)
    x, y, z = map(dev.array, (a, b, c))
    for formula, args in {
        "ik,kj->ij": (0, 1),
        "ik,kj,ij->": (0, 1, 2),
        "ij->ji": (0,),
        "ij->i": (0,),
        "ij,ij->j": (0, 0),
        "ij,jk": (0, 1),
        "i j -> j": (0,),
    }.items():
        want = np.einsum(formula, *((a, b, c)[i] for i in args))
        same(yo.einsum(formula, *((x, y, z)[i] for i in args)), want, 2e-5)
    same(yo.einsum("ii->i", dev.array(a[:, :4])), np.diagonal(a[:, :4]))
    fails(ValueError, yo.einsum, "ij,jk->ik", x, z)
    fails(ValueError, yo.einsum, "ij", x, y)
    fails(ValueError, yo.einsum, "ij->ik", x)

    for axis in (None, 0, 1, -1):
        for keepdims in (False, True):
            want = {"axis": axis, "keepdims": keepdims}
            same(x.argmax(axis, keepdims), a.argmax(**want))
            same(yo.argmin(x, axis, keepdims), a.argmin(**want))
            same(x.std(axis=axis, keepdims=keepdims), a.std(**want), 1e-5)
    same(yo.argmax(dev.array([1.0, float("nan"), 3.0, float("nan")])), 1)
    same(yo.argmax(dev.array([2, 7, 7, 1])), 1)

    same(yo.concat([x, y[:4]], 1), np.concatenate([a, b[:4]], 1))
    same(yo.concat([y, z]), np.concatenate([b, c]))
    same(yo.concat([dev.array([1]), dev.array([0.5])]), [1, 0.5])
    for axis in (0, 1, 2, -1):
        same(yo.stack([x, x + 1], axis), np.stack([a, a + 1], axis))
    fails(ValueError, yo.concat, [x, z])

    same(yo.clip(x, -0.5, 0.5), a.clip(-0.5, 0.5))
    same(x.clip(high=0), a.clip(None, 0))
    same(yo.sign(x), np.sign(a))
    same(yo.sign(dev.array([-3, 0, 5])), [-1, 0, 1])
    same(yo.cumprod(dev.array([1, 2, 3, 4])), [1, 2, 6, 24])
    same(x[None, :, None].squeeze(), a)
    same(x[None, :, None].squeeze(2), a[None])
    fails(ValueError, x.squeeze, 0)
    same(dev.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
    same(dev.linspace(3, 4, 1), [3])
    same(dev.eye(3), np.eye(3))
    same(dev.eye(3, "i32"), np.eye(3))


@test
def views():
    """Memory with another type or shape."""
    x = dev.zeros((4, 128), "u1")
    words = x.view("u64")
    assert words.shape == (4, 2) and words.ptr == x.ptr

    # A write goes to memory of its own, as arrays are values.
    words[1, 0] = 5
    same(words[1], [5, 0])
    assert words.ptr != x.ptr and not x.any().item()
    same(words.view("u1")[1, :4], [True, False, True, False])

    y = dev.arange(32, dtype="f32")
    same(y.view(shape=(2, 4), offset=64), np.arange(16, 24).reshape(2, 4))
    same(dev.array([1.0]).view("i32"), [0x3F800000])
    fails(ValueError, dev.ones(3, "u8").view, "i32")
    fails(yo.Error, lambda: y.view(shape=(33,)))
    fails(yo.Error, lambda: y.view(shape=(1,), offset=4))


@test
def traps():
    """What often goes wrong without a word."""
    x = np.arange(24).reshape(2, 3, 4)
    y = dev.array(x)
    i, j, k = np.array([1, 0, 1]), np.array([2, 0, 1]), np.array([[3], [0]])
    di, dj, dk = map(dev.array, (i, j, k))
    same(y[di, dj], x[i, j])
    same(y[di, dj, dk], x[i, j, k])
    same(y[:, dj, dk], x[:, j, k])
    same(y[di, 2, dk], x[i, 2, k])
    same(y[:, dj], x[:, j])
    same(y[dk // 3], x[k // 3])
    fails(IndexError, lambda: y[di, :, dk])
    fails(ValueError, lambda: y[di, dev.array([0, 1])])
    fails(IndexError, lambda: y[True])
    y[di[:2], dj[:2]] = -1
    x[i[:2], j[:2]] = -1
    same(y, x)

    @yo.jit
    def pairs(x, i, j):
        return x[i, j]

    same(pairs(y, di, dj), x[i, j])

    small = dev.array([1, 2], "u8")
    for number in (300, -1, 1 << 70):
        fails(OverflowError, lambda n=number: small + n)
    fails(OverflowError, lambda: yo.i8(dev.array(1)) + 128)
    fails(OverflowError, dev.array, 1 << 64)
    same(small + 254, [255, 0])
    same(dev.array((1 << 64) - 1), np.uint64((1 << 64) - 1))
    same(dev.arange(5, 0, -2, "u8"), [5, 3, 1])
    same(dev.arange(0, 2, 0.5, "i32"), [0, 0, 1, 1])
    fails(ValueError, small.fill, 256)

    t = dev.array([True, True, False])
    same(t + t, [2, 2, 0])
    same(t - 1, [0, 0, -1])
    same(-t, [-1, -1, 0])
    same(t * t, [True, True, False])
    fails(TypeError, lambda: dev.ones(2) & 1)
    fails(TypeError, yo.popcount, dev.ones(2))
    same(yo.power(dev.array([2]), 3), [8])

    assert y.dtype == "i64" and y.dtype != "i32" and y.dtype in {"i64"}
    for name, want in (
        (np.float32, "f32"), (np.dtype("i2"), "i16"), (np.bool_, "u1"),
        (float, "f32"), (int, "i32"), (bool, "u1"), (np.uint64, "u64"),
    ):
        assert yo.dtype(name) == want
    fails(TypeError, yo.dtype, complex)
    same(yo.concat([dev.array([n]) for n in range(6)]), range(6))


@test
def rare():
    """A type that a device does not know is an error, also if it is only stored."""
    for name in ("f80", "f128", "f8e4m3", "f4e2m1fn", "i100", "u3"):
        x = dev.ones(4, name)
        for use in (lambda x: x.eval(), lambda x: x[::2].eval(), lambda x: (x + 1).eval()):
            try:
                use(x)
            except yo.Error as error:
                assert not dev.supports(name), error
    fails(ValueError, yo.concat, [])


@test
def far():
    """Large angles are as exact as small ones."""
    x = np.float32([1e10, 6.5e6, 7e6, 4194304, 1e22, -1e38, 16367173 * 2.0**72, 3.0])
    for name in ("sin", "cos", "tan"):
        y = getattr(yo, name)(dev.array(x)).numpy()
        want = getattr(np, name)(x.astype("f8"))
        assert np.all(np.abs(y - want) <= 5 * np.spacing(np.abs(want).astype("f4"))), name
    assert yo.isnan(yo.sin(dev.array([np.inf, -np.inf, np.nan]))).all().item()


@test
def counts():
    """Loops run as often as a dynamic length says, and sums may read nothing."""

    @yo.jit
    def loops(x: yo.f32["n"]):
        n = x.shape[0]
        for _ in yo.loop(n):
            x[...] = x + 1
        for _ in yo.loop(n - 1):
            x[...] = x + 100
        for _ in yo.loop(n, when=x.max() < 308):
            x[...] = x + 1

    @yo.jit
    def places(x: yo.f32["n"]):
        i = yo.axis(x)
        return yo.sum(yo.i32(i), i)

    for n, want in ((1, 2), (3, 206), (4, 308)):
        x = dev.zeros(n)
        loops(x)
        same(x, [want] * n)
    for n in (1, 10, 40000):
        same(places(dev.ones(n)), n * (n - 1) // 2)


@test
def interface():
    """The file with types has the names that the module has."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(yo.__file__).with_name("__init__.pyi").read_text())

    def names(body):
        out = {n.name for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        out |= {n.target.id for n in body if isinstance(n, ast.AnnAssign)}
        return {n for n in out if n[0] != "_"}

    inside = {"arr", "kern", "ops"}
    assert names(tree.body) == {n for n in dir(yo) if n[0] != "_"} - inside
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name not in ("Error", "DType"):
            have = {n for n in dir(getattr(yo, node.name)) if n[0] != "_"}
            assert names(node.body) == have, names(node.body) ^ have


@test
def mistakes():
    """Errors, after which all still works."""
    leaked = []

    @yo.jit
    def leak(x):
        leaked.append(x[0])
        x[0] = 1

    leak(dev.zeros(2))
    fails(RuntimeError, lambda: leaked[0] + 1)
    fails(RuntimeError, yo.axis, 3)

    @yo.jit
    def writes(x):
        y = x + 1
        y[0] = 1
        return y

    fails(TypeError, writes, dev.zeros(2))
    fails(TypeError, leak, np.zeros(2))
    fails(TypeError, leak, 3)

    @yo.jit
    def raises(x):
        raise KeyError("a")

    fails(KeyError, raises, dev.zeros(2))
    leak(dev.zeros(2))


failures = 0
for name in sys.argv[2:] or tests:
    try:
        tests[name]()
        print("ok  ", name)
    except Exception:
        import traceback

        failures += 1
        print("FAIL", name)
        traceback.print_exc()
sys.exit(failures > 0)
