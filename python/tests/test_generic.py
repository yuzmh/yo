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

    raises(TypeError, lambda: axpy[1](x, y), "`y` has f64, but `R` is f32")
    raises(TypeError, lambda: axpy[1](x, x, R=yl.f64), "`x` has f32, but `R` is f64")
    raises(TypeError, lambda: axpy[1](x, x, R=3), "`R` is a type such as yl.f32, not 3")
    raises(TypeError, lambda: axpy[1](x, x, S=yl.f32), "no parameter `S`")

    ints = dev.ones(4, yl.i32)
    raises(TypeError, lambda: axpy[1](ints, ints), "`R` takes f32 or f64, not i32")
    raises(TypeError, lambda: axpy.compile(dev, R=yl.i32), "`R` takes f32 or f64, not i32")
    raises(TypeError, lambda: yl.ptr(T, yl.f32), "one type variable")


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

        raises(TypeError, lambda: third[1](y, 1), "give it by name, as in T=yl.f32")

    assert third.stats.variants == 2 * len(DEVICES)


def test_compile():
    dev = yo.device("cpu")
    one = axpy.compile(dev, R=yl.f64, B=8)
    two = axpy.compile(dev, x=yl.f64, y=yl.f64, B=8)

    assert one.types == {"R": yl.f64} and one.dtypes == [yl.f64, yl.f64]
    assert one.yl == two.yl
    raises(TypeError, lambda: axpy.compile(dev, x=yl.f64, y=yl.f32), "`y` has f32")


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

        raises(TypeError, lambda: mixed[1](dev.ones(4), dev.ones(4, yl.f64)), "`R` is f32")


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

        ints = DEVICES[0].ones(4, yl.i32)
        raises(TypeError, lambda: modern.power[1](ints, ints, 1, B=4), "`T` takes f32 or f64")


def test_what_is_no_type_parameter():
    single = TypeVar("single", bound=int)

    raises(TypeError, lambda: yl.kernel(bounded(single)), "limited by several types")


def bounded(var):
    def f(x: yl.ptr(var)):
        pass

    return f
