"""Type parameters of kernels."""

import importlib.util
import pathlib
import sys
import tempfile
from typing import TypeVar

import numpy as np
from util import DEVICES, raises

import yothon as yo
import yothon.lang as yl

T = TypeVar("T")
N = TypeVar("N", bound=int)
R = TypeVar("R", yl.f32, yl.f64)

#: Kernels with the syntax of Python 3.12, whose annotations are strings.
MODERN = """
from __future__ import annotations
import yothon.lang as yl

REAL = (yl.f32, yl.f64)

@yl.kernel
def power[T: REAL](x: yl.ptr(T), y: yl.ptr(T), n: yl.i32, B: yl.const):
    i = yl.range(B)
    out = yl.broadcast_to(T(1), (B,))
    for k in yl.loop(n):
        out = out * x[i]
    y[i] = out

@yl.func
def clamp[T: yl.Number](x: T, low: T, high: T) -> T:
    return yl.maximum(yl.minimum(x, T(high)), T(low))

@yl.kernel
def load[T: yl.Int, N: (2, 4)](x: yl.ptr(T), y: yl.ptr(T)):
    yl.store(y, 0, clamp(yl.load(x, 0, lanes=N), 2, 3))

@yl.kernel
def convert[A, B](x: yl.ptr(A), y: yl.ptr(B)):
    i = yl.range(4)
    y[i] = B(x[i])
"""


@yl.kernel
def axpy(x: yl.ptr(R), y: yl.ptr(R), a: R = 2.0, B: yl.const = 4):
    i = yl.range(B)
    y[i] = x[i] * a + R(1) / 3


def test_arrays_tell_the_type():
    for dev in DEVICES:
        for dtype, real in ((yl.f32, np.float32), (yl.f64, np.float64)):
            x, y = dev.array([1, 2, 3, 4], dtype), dev.empty(4, dtype)
            axpy[1](x, y, 0.1)
            want = np.arange(1, 5, dtype=real) * real(0.1) + real(1) / real(3)
            np.testing.assert_allclose(y.numpy(), want, rtol=4 * np.finfo(real).eps)


def test_a_variant_for_each_type():
    dev = DEVICES[0]
    axpy.clear()

    for dtype in (yl.f32, yl.f64, yl.f32):
        x = dev.ones(4, dtype)
        axpy[1](x, dev.empty(4, dtype))

    assert (axpy.stats.hits, axpy.stats.misses) == (1, 2)
    assert {v.types["R"] for v in axpy.variants} == {yl.f32, yl.f64}


def test_wrong_types():
    dev = DEVICES[0]
    x, y = dev.ones(4), dev.ones(4, yl.f64)

    with raises(TypeError, "`y` has f64, but `R` is f32"):
        axpy[1](x, y)
    with raises(TypeError, "`x` has f32, but `R` is f64"):
        axpy[1](x, x, R=yl.f64)
    with raises(TypeError, "`R` is a type such as yl.f32, not 3"):
        axpy[1](x, x, R=3)
    with raises(TypeError, "no parameter `S`"):
        axpy[1](x, x, S=yl.f32)

    ints = dev.ones(4, yl.i32)
    with raises(TypeError, "`R` takes f32 or f64, not i32"):
        axpy[1](ints, ints)
    with raises(TypeError, "`R` takes f32 or f64, not i32"):
        axpy.compile(dev, R=yl.i32)
    with raises(TypeError, "one type variable"):
        yl.ptr(T, yl.f32)


def test_types_by_name():
    """A type that no array has is given by name, and makes variants of its own."""

    @yl.kernel
    def third(y: yl.ptr(yl.f64), a: T):
        y[0] = yl.f64(T(1) / 3 * a)

    for dev in DEVICES:
        y = dev.empty(1, yl.f64)
        third[1](y, 1, T=yl.f64)
        assert y.tolist() == [1 / 3]
        third[1](y, 1, T=yl.f32)
        assert y.tolist() == [float(np.float32(1) / np.float32(3))]

        with raises(TypeError, "give it by name, as in T=yl.f32"):
            third[1](y, 1)

    assert third.stats.variants == 2 * len(DEVICES)


def test_compile():
    dev = yo.device("cpu")
    one = axpy.compile(dev, R=yl.f64, B=8)
    two = axpy.compile(dev, x=yl.f64, y=yl.f64, B=8)

    assert one.types == {"R": yl.f64} and one.dtypes == [yl.f64, yl.f64]
    assert one.yl == two.yl
    with raises(TypeError, "`y` has f32"):
        axpy.compile(dev, x=yl.f64, y=yl.f32)


def test_the_body_may_ask():
    """Types are constants, so Python decides between them."""

    @yl.kernel
    def highest(y: yl.ptr(T)):
        y[0] = T.max if T.signed else 7

    for dev in DEVICES:
        for dtype, want in ((yl.i16, 32767), (yl.u8, 7)):
            y = dev.empty(1, dtype)
            highest[1](y)
            assert y.tolist() == [want]


def test_kernels_in_kernels():
    @yl.kernel
    def twice(x: yl.ptr(R), y: yl.ptr(R)):
        axpy(x, y, 3)
        axpy(y, y, x[0])

    @yl.kernel
    def mixed(x: yl.ptr(yl.f32), y: yl.ptr(yl.f64)):
        axpy(x, y)

    for dev in DEVICES:
        for dtype in (yl.f32, yl.f64):
            x, y = dev.ones(4, dtype), dev.empty(4, dtype)
            twice[1](x, y)
            np.testing.assert_allclose(y.numpy(), [3 + 2 / 3] * 4, rtol=1e-6)

        with raises(TypeError, "`R` is f32"):
            mixed[1](dev.ones(4), dev.ones(4, yl.f64))


def test_arrays_with_gaps():
    """Copies in the place of arrays keep the types that are given by name."""

    @yl.kernel
    def cut(x: yl.ptr(R), y: yl.ptr(R), a: T):
        i = yl.range(4)
        y[i] = x[i] + R(T(1.75) * a)

    for dev in DEVICES:
        x = dev.ones(8, yl.f64)
        y = dev.zeros(4, yl.f64)
        cut[1](x[::2], y, 1, T=yl.f32)
        assert y.tolist() == [2.75] * 4


def test_tune():
    dev = yo.device("cpu")
    y = dev.empty(1, yl.f64)

    @yl.kernel
    def scaled(y: yl.ptr(yl.f64), a: T):
        y[0] = yl.f64(yl.sqrt(T(2)) * a)

    best = yo.tune(scaled, 1, (y, 1.0), T=[yl.f32, yl.f64], repeat=1, remember=False)
    assert best.constants["T"] in (yl.f32, yl.f64) and len(best.trials) == 2


def test_groups():
    assert yl.UInt == (yl.u2, yl.u4, yl.u8, yl.u16, yl.u32, yl.u64)
    assert yl.SInt == (yl.i8, yl.i16, yl.i32, yl.i64)
    assert yl.Float == (yl.f16, yl.bf16, yl.f32, yl.f64)
    assert set(yl.Int) == {*yl.UInt, *yl.SInt} and set(yl.Number) == {*yl.Int, *yl.Float}

    F = TypeVar("F", *yl.Float)

    @yl.kernel
    def half(x: yl.ptr(F), y: yl.ptr(yl.Float, yl.i32), a: F = 0.5):
        i = yl.range(4)
        y[i] = yl.cast(x[i] * a, y.dtype)

    dev = DEVICES[0]
    for dtype in yl.Float:
        y = dev.empty(4, yl.i32)
        half[1](dev.full(4, 6, dtype), y)
        assert y.tolist() == [3] * 4

    ints = dev.ones(4, yl.u8)
    with raises(TypeError, "not u8"):
        half[1](ints, ints)


def test_ranges():
    @yl.kernel
    def fill(y: yl.ptr(T), a: yl.scalar(T, min=1, max=100)):
        y[yl.range(4)] = a

    for dev in DEVICES:
        for dtype in (yl.i8, yl.u8, yl.u32, yl.i64, yl.u64):
            y = dev.zeros(4, dtype)
            fill[1](y, 100)
            assert y.tolist() == [100] * 4
            with raises(ValueError, "`a`: 101 is not from 1 to 100"):
                fill[1](y, 101)
            with raises(ValueError, "`a`: 0 is not from 1 to 100"):
                fill[1](y, 0)

        with raises(ValueError, "only integers have min and max"):
            fill[1](dev.ones(4), 5)

    @yl.kernel
    def large(y: yl.ptr(yl.u32), a: yl.scalar(yl.u32, min=3)):
        y[0] = a

    y = DEVICES[0].zeros(1, yl.u32)
    large[1](y, 2**32 - 1)
    assert y.tolist() == [2**32 - 1]
    with raises(ValueError, "2 is less than 3"):
        large[1](y, 2)


def test_helpers():
    @yl.func
    def norm(x: T, scale: T = 1):
        """Has a text."""
        return yl.sqrt(yl.cast(x * x, yl.f64)) * T(scale).astype(yl.f64), T

    @yl.func
    def fill(y: yl.ptr(T), count):
        for k in yl.loop(count):
            y[k] = T(7) + yl.cast(k, T)

        return T.bits

    seen = []

    @yl.kernel
    def run(x: yl.ptr(R), y: yl.ptr(R)):
        out, dtype = norm(x[yl.range(4)], scale=2)
        seen.append((dtype, fill(y, yl.i32(4)), norm(yl.i8(1))[1], norm(1, T=yl.i16)[1]))
        y[yl.range(4)] = y[yl.range(4)] + R(out)

    assert norm.__doc__ == "Has a text."

    for dev in DEVICES:
        for dtype in (yl.f32, yl.f64):
            y = dev.empty(4, dtype)
            run[1](dev.full(4, -3, dtype), y)
            assert y.tolist() == [13, 14, 15, 16]
            assert seen[-1] == (dtype, dtype.bits, yl.i8, yl.i16)

    @yl.kernel
    def wrong(y: yl.ptr(yl.f32)):
        norm(1)

    with raises(TypeError, "`norm`: no argument tells the type"):
        wrong[1](DEVICES[0].ones(4))


def test_helpers_without_type_parameters():
    """Other annotations mean nothing, even if they cannot be read."""

    def plain(x: "Unknown", *rest: int):  # noqa: F821
        return x

    assert yl.func(plain) is plain


def test_vectors():
    """An index leads to a vector, and a tile of indices to a tile with one more axis."""

    @yl.kernel
    def scalars(p: yl.ptr(yl.Vec(T, N)), q: yl.ptr(yl.Vec(T, N)), a: yl.Vec(T, N)):
        i = yl.group_id()
        v = p[i]
        assert v.lanes == N and p.lanes == N and v.dtype == T
        q[i] = v * a + yl.Vec(T, N)(1)

    @yl.kernel
    def tiles(p: yl.ptr(yl.Vec(T, N)), q: yl.ptr(yl.Vec(T, N)), B: yl.const):
        i = yl.range(B)
        v = p[i]
        assert v.shape == (B, N)
        q[i] = v * 2 - v.sum(axis=1, keepdims=True)

    for dev in DEVICES:
        for lanes in (2, 3, 4, 8):
            for dtype, real in ((yl.f32, np.float32), (yl.i16, np.int16), (yl.u8, np.uint8)):
                x = np.arange(8 * lanes, dtype=real).reshape(8, lanes) % 11
                by = np.arange(lanes, dtype=real)

                q = dev.empty((8, lanes), dtype)
                scalars[8](dev.array(x), q, tuple(range(lanes)))
                np.testing.assert_array_equal(q.numpy(), x * by + real(1))

                tiles[2](dev.array(x), q, B=4)
                want = x * real(2) - x.sum(axis=1, keepdims=True, dtype=real)
                np.testing.assert_array_equal(q.numpy(), want)


def test_guarded_vectors():
    V = yl.Vec(yl.i32, 3)

    @yl.kernel
    def shift(p: yl.ptr(V), q: yl.ptr(V), r: yl.ptr(V)):
        i = yl.range(4)
        yl.store(q, i, yl.load(p, i + 2, boundary=True, other=-1), where=i != 1)
        yl.store(q, i + 3, 9, boundary=True)

        g = yl.i32(yl.group_id())
        v = yl.load(p, g + 3, boundary=True, other=-2)
        yl.store(r, g, v, where=yl.iota(lanes=3) < 2)
        yl.store(r, g + 1, v, where=g > 5)
        r[1] = yl.Vec(yl.i32, 3)(p.size, 5, yl.f32(6.9))

        # The product with the lanes wraps, but this is still far out of bounds.
        far = yl.i32(1431655766)
        yl.store(r, far, 77, boundary=True)

    for dev in DEVICES:
        p = dev.array(np.arange(12, dtype=np.int32).reshape(4, 3))
        q, r = dev.zeros((4, 3), yl.i32), dev.zeros((2, 3), yl.i32)
        shift[1](p, q, r)
        assert q.tolist() == [[6, 7, 8], [0, 0, 0], [-1, -1, -1], [9, 9, 9]]
        assert r.tolist() == [[9, 10, 0], [4, 5, 6]]


def test_vectors_in_memory_of_the_group():
    @yl.kernel
    def swap(p: yl.ptr(yl.Vec(yl.f32, 4))):
        t = yl.private(yl.Vec(yl.f32, 4), 2)
        t[0] = p[0]
        t[1] = p[1]
        p[0] = t[1]
        p[1] = t[0]

    for dev in DEVICES:
        p = dev.array(np.arange(8, dtype=np.float32).reshape(2, 4))
        swap[1](p)
        assert p.tolist() == [[4, 5, 6, 7], [0, 1, 2, 3]]


def test_wrong_vectors():
    dev = DEVICES[0]

    @yl.kernel
    def pair(p: yl.ptr(yl.Vec(T, N)), a: yl.Vec(yl.f32, N) = (1, 2)):
        p[0] = T(0)

    @yl.kernel
    def four(p: yl.ptr(yl.Vec(yl.f32, 4))):
        yl.load(p, 0, lanes=2)

    pair[1](dev.ones((5, 2)))
    with raises(TypeError, "`a` has 2 lanes, but `N` is 3"):
        pair[1](dev.ones((5, 3)))
    with raises(TypeError, "a number for each lane"):
        pair[1](dev.ones((5, 2)), 3)
    with raises(TypeError, "`N` is a whole number"):
        pair[1](dev.ones((5, 2)), N=yl.f32)
    with raises(ValueError, "2 to 64 lanes, not 1"):
        pair[1](dev.ones((5, 1)), (1,))
    with raises(TypeError, "takes vectors of 4 lanes, not 3"):
        four[1](dev.ones((5, 3)))
    with raises(TypeError, "has vectors already"):
        four[1](dev.ones((5, 4)))

    with raises(ValueError, "2 to 64 lanes"):
        yl.Vec(yl.f32, 65)
    with raises(TypeError, "are no vectors"):
        yl.Vec(yl.Vec(yl.f32, 2), 2)
    with raises(TypeError, "no single type"):
        yl.Vec(T, 4).dtype

    assert yl.Vec(yl.f32, 4) == yl.Vec(yl.f32, 4) != yl.Vec(yl.f32, 8)
    assert hash(yl.Vec(yl.f32, 4)) == hash(yl.Vec(yl.f32, 4))
    assert repr(yl.Vec(yl.f32, 4)) == "yl.Vec(yl.f32, 4)"
    assert yl.Vec(yl.f32, 4).lanes == 4 and yl.Vec(yl.f32, 4).dtype == yl.f32


def test_numbers_as_type_parameters():
    @yl.kernel
    def sums(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), k: yl.Vec(yl.i32, 2) = (0, 0)):
        y[0] = yl.load(x, 0, lanes=N).sum() + k[0]

    @yl.kernel
    def wide(x: yl.ptr(yl.i32), y: yl.ptr(yl.Vec(yl.i32, N))):
        y[0] = yl.load(x, 0, lanes=N) + N

    dev = DEVICES[0]
    x = dev.array(list(range(8)), yl.i32)
    with raises(TypeError, ""):
        sums[1](x, x)

    for lanes in (2, 4, 8):
        y = dev.empty((1, lanes), yl.i32)
        wide[1](x, y)
        assert y.tolist() == [[k + lanes for k in range(lanes)]]

    one = wide.compile(yo.device("cpu"), N=4)
    assert one.types == {"N": 4}


def test_the_syntax_of_python_3_12():
    if sys.version_info < (3, 12):
        return

    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "modern.py"
        path.write_text(MODERN)
        spec = importlib.util.spec_from_file_location("modern", path)
        modern = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modern)

        for dev in DEVICES:
            for dtype in (yl.f32, yl.f64):
                x, y = dev.array([1, 2, 3, 4], dtype), dev.empty(4, dtype)
                modern.power[1](x, y, 3, B=4)
                assert y.tolist() == [1, 8, 27, 64]

            out = dev.empty(4, yl.i8)
            modern.convert[1](dev.array([1.5, -2.5, 3, 4], yl.f64), out)
            assert out.tolist() == [1, -2, 3, 4]

            out = dev.zeros(4, yl.u8)
            x = dev.array([1, 2, 3, 4], yl.u8)
            modern.load[1](x, out, N=2)
            assert out.tolist() == [2, 2, 0, 0]
            modern.load[1](x, out, N=4)
            assert out.tolist() == [2, 2, 3, 3]
            with raises(TypeError, "`N` takes 2 or 4, not 3"):
                modern.load[1](x, out, N=3)

        ints = DEVICES[0].ones(4, yl.i32)
        with raises(TypeError, "`T` takes f32 or f64"):
            modern.power[1](ints, ints, 1, B=4)


def test_what_is_no_type_parameter():
    single = TypeVar("single", bound=str)

    with raises(TypeError, "is limited by types"):
        yl.kernel(bounded(single))


def bounded(var):
    def f(x: yl.ptr(var)):
        pass

    return f
