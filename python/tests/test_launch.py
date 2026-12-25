"""Launches: arguments, variants, contracts and tuning."""

import gc
import threading
import time
import weakref
from typing import TypeVar

import numpy as np
from util import DEVICES, raises

import yothon as yo
import yothon.lang as yl


def kernel():
    """Returns a new kernel, whose cache is empty."""

    @yl.kernel
    def add(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
        """Adds two arrays."""
        i = yl.range(B)
        y[i] = a[i] + b[i]

    return add


def test_the_example():
    add = kernel()

    for dev in DEVICES:
        a = dev.ones(shape=1024, dtype=yl.f32)
        b = dev.array(np.arange(1024, dtype=np.float32))
        y = dev.empty(shape=1024, dtype=yl.f32)
        add[4](a, b, y, B=256)
        np.testing.assert_array_equal(y.numpy(), 1 + np.arange(1024))

    assert add.__name__ == "add" and add.__doc__ == "Adds two arrays."


def test_grids():
    @yl.kernel
    def place(y: yl.ptr(yl.i32)):
        a, b, c = (yl.group_id(k) for k in range(3))
        n = yl.grid(0) * yl.grid(1)
        y[c * n + b * yl.grid(0) + a] = a + 10 * b + 100 * c

    for dev in DEVICES:
        y = dev.empty((2, 3, 4), yl.i32)
        place[4, 3, 2](y)
        want = [[[a + 10 * b + 100 * c for a in range(4)] for b in range(3)] for c in range(2)]
        assert y.tolist() == want

        place[0](y)
        assert y.tolist() == want

    for wrong in [-1, 1.5, (1, 2, 3, 4), (), "4", 2**31]:
        with raises(ValueError, "up to three numbers"):
            place[wrong]


def test_variants():
    add = kernel()
    dev = DEVICES[0]
    a, y = dev.ones(256), dev.empty(256)

    for _ in range(5):
        add[4](a, a, y, B=64)
    stats = add.stats
    assert (stats.hits, stats.misses, stats.variants) == (4, 1, 1)
    assert stats.seconds > 0

    # Another constant, device, and memory that overlaps or is not aligned.
    add[4](a, a, y, B=32)
    add[2](a, a, a, B=64)
    add[2](a[1:], a, y, B=64)
    add[4](*(DEVICES[1].ones(256) for _ in range(3)), B=64)
    assert (add.stats.misses, add.stats.variants) == (5, 5)
    assert sorted(v.constants["B"] for v in add.variants) == [32, 64, 64, 64, 64]
    assert sum(v.overlap for v in add.variants) == 1
    assert sum(v.aligned for v in add.variants) == 4

    add.clear()
    assert add.stats.variants == 0


def test_constants_are_told_apart():
    @yl.kernel
    def put(y: yl.ptr(yl.f64), V: yl.const):
        y[0] = -1.0 if isinstance(V, bool) else yl.f64(V[0] if isinstance(V, tuple) else V)
        seen.append(V)

    seen = []
    dev = DEVICES[0]
    y = dev.empty(1, yl.f64)
    values = [1, True, 1.0, 0.0, -0.0, (1,), (1.0,), float("nan")]
    for _ in range(2):
        for v in values:
            put[1](y, V=v)
    assert put.stats.variants == len(values)
    assert len(seen) == len(values)

    with raises(TypeError, "unhashable"):
        put[1](y, V=[1])


def test_memory_that_overlaps():
    @yl.kernel
    def shift(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.range(8)
        y[i] = x[i]
        y[i] = x[i] + 1

    for dev in DEVICES:
        a = dev.array(list(range(9)))
        shift[1](a[:8], a[1:])
        # The first store has to finish before the second load.
        x = list(range(9))
        x[1:] = x[:8]
        x[1:] = [v + 1 for v in x[:8]]
        assert a.tolist() == x

    aliased = [v for v in shift.variants if v.overlap]
    assert aliased and all("noalias" not in v.yl for v in aliased)

    add = kernel()
    a, y = DEVICES[0].ones(64), DEVICES[0].empty(64)
    add[1](a, a, y, B=64)
    assert add.variants[0].yl.count("noalias") == 3


def test_contracts():
    @yl.kernel
    def scale(
        x: yl.ptr(yl.f32, yl.f64, noalias=True, align=16),
        y: yl.ptr(noalias=True),
        n: yl.scalar(yl.i32, min=0, max=8),
        by: yl.f32 = 2.0,
        K: yl.const = 3,
    ):
        i = yl.range(8)
        yl.store(y, i, x[i] * by + K, where=i < n)

    for dev in DEVICES:
        x, y = dev.ones(8), dev.zeros(8)
        scale[1](x, y, 5)
        assert y.tolist() == [5.0] * 5 + [0.0] * 3
        scale[1](x, y, n=np.int64(8), by=1, K=0)
        assert y.tolist() == [1.0] * 8

    dev = DEVICES[0]
    x, y = dev.ones(16), dev.ones(16)
    with raises(ValueError, "`n`: 9 is not from 0 to 8"):
        scale[1](x, y, 9)
    with raises(yo.Error, "`x` and `y` overlap"):
        scale[1](x, x, 8)
    with raises(yo.Error, "`x` is not aligned to 16 bytes"):
        scale[1](x[1:], y, 8)
    with raises(TypeError, "`x` takes f32 or f64, not i32"):
        scale[1](dev.ones(8, yl.i32), y, 8)
    with raises(ValueError, "no range of u8"):
        yl.scalar(yl.u8, min=1, max=256)
    with raises(TypeError, "only integers"):
        yl.scalar(yl.f32, min=1)
    with raises(ValueError, "aligned to 1, 2, 4"):
        yl.ptr(align=3)


def test_arguments_of_every_type():
    @yl.kernel
    def put(y: yl.ptr(), a: yl.u4, b: yl.i8, c: yl.u64, d: yl.f16, e: yl.bf16, f: yl.u1):
        y[0] = yl.f64(a) + yl.f64(b)
        y[1] = yl.f64(c >> 32)
        y[2] = yl.f64(d) + yl.f64(e)
        y[3] = yl.f64(f)

    for dev in DEVICES:
        y = dev.empty(4, yl.f64)
        put[1](y, 15, -128, 2**63, 0.5, 1.5, True)
        assert y.tolist() == [-113.0, 2.0**31, 2.0, 1.0]

    with raises(ValueError, "`a`: 16 does not fit into u4"):
        put[1](y, 16, 0, 0, 0, 0, 0)
    with raises(TypeError, "`b`: 0.5 is no integer"):
        put[1](y, 1, 0.5, 0, 0, 0, 0)
    with raises(TypeError, "`c`", "is no number"):
        put[1](y, 1, 0, "0", 0, 0, 0)
    with raises(TypeError, "`c`", "is no number"):
        put[1](y, 1, 0, y, 0, 0, 0)


def test_kernels_are_functions_of_python():
    for other in [3, print, int]:
        with raises(TypeError, "a kernel is a Python function"):
            yl.kernel(other)


def test_wrong_arguments_never_reach_the_device():
    add = kernel()
    dev, other = DEVICES
    a, y = dev.ones(64), dev.zeros(64)

    with raises(TypeError, "test_launch.py", "`y` is missing"):
        add[1](a, a, B=64)
    with raises(TypeError, "`B` is missing"):
        add[1](a, a, y)
    with raises(TypeError, "no parameter `C`"):
        add[1](a, a, y, C=64)
    with raises(TypeError, "`a` is given twice"):
        add[1](a, a, y, a=a, B=64)
    with raises(TypeError, "takes 4 arguments, not 5"):
        add[1](a, a, y, 64, 64)
    with raises(TypeError, "`b` takes a yothon.Array", "ndarray"):
        add[1](a, np.ones(64), y, B=64)
    with raises(TypeError, "`b` takes f32, not i32"):
        add[1](a, dev.ones(64, yl.i32), y, B=64)
    with raises(ValueError, "`b` is on another device"):
        add[1](a, other.ones(64), y, B=64)
    with raises(ValueError, "2147483647 groups with 64 indices"):
        add[2**31 - 1](a, a, y, B=64)
    with raises(TypeError, "say how many groups run"):
        add(a, a, y, B=64)

    freed = dev.ones(64)
    freed.free()
    with raises(ValueError, "`b`", "was freed"):
        add[1](a, freed, y, B=64)
    assert y.tolist() == [0.0] * 64

    @yl.kernel
    def nothing(n: yl.i32):
        pass

    with raises(TypeError, "needs an array"):
        nothing[1](1)


def test_wrong_kernels():
    with raises(TypeError, "test_launch.py", "`x` needs an annotation"):

        @yl.kernel
        def bare(x):
            pass

    with raises(TypeError, "`xs` needs an annotation"):

        @yl.kernel
        def many(*xs: yl.ptr()):
            pass

    @yl.kernel
    def gives(x: yl.ptr()):
        return x[0]

    with raises(TypeError, "returns nothing"):
        gives[1](DEVICES[0].zeros(1))

    @yl.kernel
    def fails(x: yl.ptr()):
        raise KeyError("mine")

    with raises(KeyError, "mine"):
        fails[1](DEVICES[0].zeros(1))
    with raises(ValueError, "strict"):
        yl.kernel(math="wild")


def test_compile_ahead():
    @yl.kernel
    def scale(x: yl.ptr(), y: yl.ptr(yl.f32), n: yl.i32, K: yl.const = 2):
        i = yl.range(64)
        yl.store(y, i, yl.f32(x[i]) * K, boundary=True)

    dev = DEVICES[0]
    ready = scale.compile(dev, x=yl.i8, K=5)
    assert ready.constants == {"K": 5} and ready.dtypes == [yl.i8, yl.f32]
    assert ready.device == dev and ready.versioned and not ready.packed
    assert ready.size > 0 and "y.size" in ready.yl
    assert "kernel scale" in ready.yl and "kernel scale" in ready.opt and ready.asm

    scale[1](dev.ones(64, yl.i8), dev.empty(64), 1, K=5)
    assert (scale.stats.hits, scale.stats.misses) == (1, 1)

    with raises(TypeError, "give the type of `x`"):
        scale.compile(dev)
    with raises(TypeError, "`y` takes f32, not i32"):
        scale.compile(dev, x=yl.i8, y=yl.i32)
    with raises(TypeError, "does not exist"):
        scale.compile(dev, x=yl.i8, Q=1)
    with raises(TypeError, "constant `B` is missing"):
        kernel().compile(dev)


def test_fast_math():
    @yl.kernel(math="fast")
    def total(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32)):
        i = yl.range(64)
        y[yl.group_id()] = (x[i] * x[i] + 1.0).sum() ** 0.5

    text = total.compile(DEVICES[0]).yl
    assert "contract.reassoc.afn" in text and "nnan" not in text
    assert "afn" not in text[text.index("pow") :]

    for dev in DEVICES:
        y = dev.empty(2)
        total[2](dev.ones(128), y)
        np.testing.assert_allclose(y.numpy(), np.sqrt([128, 128]), rtol=1e-6)


def test_assume():
    @yl.kernel
    def halve(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), n: yl.i32):
        i = yl.range(8)
        yl.assume(n > 0)
        yl.assume(x[i] >= 0)
        y[i] = x[i] // 2

    dev = DEVICES[0]
    y = dev.empty(8, yl.i32)
    halve[1](dev.array(list(range(8))), y, 1)
    assert y.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_tune():
    add = kernel()

    for dev in DEVICES:
        a, y = dev.ones(256), dev.empty(256)
        best = yo.tune(add, lambda B: 256 // B, (a, a, y), B=[16, 64, 256], repeat=2)

        assert best.constants["B"] in (16, 64, 256) and best.seconds > 0
        assert len(best.trials) == 3 and best.trials[0] == (best.constants, best.seconds)
        assert [s for _, s in best.trials] == sorted(s for _, s in best.trials)
        assert y.tolist() == [2.0] * 256

    with raises(TypeError, "needs an array"):
        yo.tune(add, 1, (), B=[1])
    with raises(ValueError, "no constants to try"):
        yo.tune(add, 1, (a, a, y), B=[])


def test_threads_share_a_kernel():
    add = kernel()
    dev = DEVICES[0]
    wrong = []

    def work(k):
        a, y = dev.full(256, float(k)), dev.empty(256)
        for B in [32, 64, 128] * 5:
            add[256 // B](a, a, y, B=B)
            if y.tolist() != [2.0 * k] * 256:
                wrong.append(k)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not wrong and add.stats.variants == 3


def test_constants_may_run_python_code():
    """The cache is not locked while constants are compared, or threads would hang."""

    class Slow:
        def __hash__(self):
            return 1

        def __eq__(self, other):
            time.sleep(0.001)
            add[0](a, a, y, B=64)
            return isinstance(other, Slow)

    @yl.kernel
    def put(y: yl.ptr(yl.f32), V: yl.const):
        y[0] = 1.0

    add = kernel()
    dev = DEVICES[0]
    a, y = dev.ones(64), dev.empty(64)

    def work():
        for _ in range(10):
            put[1](y, V=Slow())

    threads = [threading.Thread(target=work, daemon=True) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)

    assert not any(t.is_alive() for t in threads)
    assert put.stats.variants == 1


def test_annotations_as_text():
    names = {"yl": yl}
    code = "from __future__ import annotations\n@yl.kernel\ndef f(y: yl.ptr(yl.i32), n: yl.i32):\n    y[0] = n\n"
    exec(code, names)

    y = DEVICES[0].empty(1, yl.i32)
    names["f"][1](y, 7)
    assert y.tolist() == [7]


def test_a_kernel_without_source():
    names = {"yl": yl}
    exec("@yl.kernel\ndef f(y: yl.ptr(yl.i32)):\n    if y[0] > 0:\n        y[0] = 1\n", names)

    with raises(TypeError, "<string>:3", "no truth value"):
        names["f"][1](DEVICES[0].zeros(1, yl.i32))


def test_kernels_are_collected():
    class Thing:
        pass

    def itself():
        @yl.kernel
        def fill(y: yl.ptr(yl.i32)):
            y[yl.group_id()] = 1 if fill else 2

        return fill, fill

    def constant():
        @yl.kernel
        def fill(y: yl.ptr(yl.i32), c: yl.const):
            y[yl.group_id()] = 1

        thing = Thing()
        thing.kernel = fill
        fill[1](DEVICES[0].zeros(1, yl.i32), c=thing)

        return fill, thing

    def helper():
        thing = Thing()

        @yl.func
        def twice(x: T, n):
            assert thing
            return twice(x + x, n - 1) if n else x

        return twice, thing

    T = TypeVar("T")

    for make in (itself, constant, helper):
        gone = weakref.ref(make()[1])
        gc.collect()
        assert gone() is None, make.__name__


def test_constants_live_as_long_as_a_variant():
    class Thing:
        pass

    def compiled():
        @yl.kernel
        def fill(y: yl.ptr(yl.i32), c: yl.const):
            y[yl.group_id()] = 1

        c = Thing()
        c.list = [Thing(), fill]
        c.list.append(c)

        return fill.compile(DEVICES[0], c=c)

    variant = compiled()
    gc.collect()
    assert len(variant.constants["c"].list) == 3


def test_sizes_that_gain():
    """A length that divides gets a kernel of its own, with the same results."""

    def make(**options):
        @yl.kernel(**options)
        def ring(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const = 8):
            i = yl.range(B)
            y[i] = x[(i + 5) % x.size]

        return ring

    ring = make()
    count = int(DEVICES[0].name != "ref")

    for dev, own in zip(DEVICES, [count, 0]):
        x, y = dev.array([float(k) for k in range(50)]), dev.empty(64)
        ring[8](x, y)
        want = y.tolist()

        fast = ring[8].compile(x, y, B=8)
        assert fast.sizes == ({"x.size": 50} if own else {})
        assert fast.constants == {"B": 8}

        ring[8](x, y)
        assert y.tolist() == want == [float((k + 5) % 50) for k in range(64)]

    sized = [v for v in ring.variants if v.sizes]
    assert len(sized) == ring.stats.sized == count
    assert ring.stats.variants == 2 and not ring.variants[0].sizes

    off = make(sized=False)
    x, y = DEVICES[0].ones(50), DEVICES[0].empty(64)
    assert off[8].compile(x, y).sizes == {} and off.stats.sized == 0

    with raises(TypeError, "`y` is missing"):
        ring[8].compile(x)


def test_powers_have_no_modulo():
    x = DEVICES[0].ones(2, yl.i32)
    with raises(TypeError, "modulo"):
        pow(x, 2, 3)

    @yl.kernel
    def power(y: yl.ptr(yl.i32)):
        y[0] = pow(yl.group_id(), 2, 3)

    with raises(TypeError, "modulo"):
        power[1](x)
