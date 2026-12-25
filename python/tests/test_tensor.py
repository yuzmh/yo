"""Operations on arrays against NumPy."""

import itertools
import pathlib
import tempfile

import numpy as np
from util import DEVICES, data, raises

import yothon as yo
import yothon.lang as yl

#: Shapes with all that is special: no axis, no element, one, and tiles that end early.
SHAPES = [(), (0,), (3, 0, 2), (1,), (7,), (1030,), (3, 5), (40, 33), (2, 3, 4), (5, 1, 300)]


def numbers(shape, dtype=np.float32, seed=0):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return rng.normal(0, 2, shape).astype(dtype)
    if np.dtype(dtype).kind == "b":
        return rng.integers(0, 2, shape).astype(bool)

    low = -9 if np.dtype(dtype).kind == "i" else 0
    return rng.integers(low, 10, shape).astype(dtype)


def same(got, want, tol=0.0):
    """Compares an array with one of NumPy, whose types may be wider."""
    got, want = got.numpy(), np.asarray(want)
    assert got.shape == want.shape, (got.shape, want.shape)

    if tol:
        np.testing.assert_allclose(got, want.astype(got.dtype), rtol=tol, atol=tol)
    else:
        np.testing.assert_array_equal(got, want.astype(got.dtype))


def test_elements():
    ones = [
        ("sqrt", np.sqrt),
        ("exp", np.exp),
        ("log", np.log),
        ("sin", np.sin),
        ("cos", np.cos),
        ("tanh", np.tanh),
        ("floor", np.floor),
        ("ceil", np.ceil),
        ("round", np.round),
        ("trunc", np.trunc),
        ("__abs__", np.abs),
        ("__neg__", np.negative),
    ]
    for dev, shape in itertools.product(DEVICES, SHAPES):
        x = np.abs(numbers(shape)) + np.float32(0.1)
        a = dev.array(x)

        for name, f in ones:
            same(getattr(a, name)(), f(x), 1e-5)


def test_operators_on_every_type():
    ops = [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a * b,
        lambda a, b: a < b,
        lambda a, b: a == b,
        lambda a, b: a >= b,
    ]
    ints = [
        lambda a, b: a & b,
        lambda a, b: a | b,
        lambda a, b: a ^ b,
        lambda a, b: a // (b | 1),
        lambda a, b: a % (b | 1),
        lambda a, b: a << 1,
        lambda a, b: a >> 2,
    ]
    types = ["f2", "f4", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f8"]

    for dev, dtype in itertools.product(DEVICES, types):
        x, y = numbers((9, 31), dtype, 1), numbers((9, 31), dtype, 2)
        a, b = dev.array(x), dev.array(y)

        for f in ops + (ints if x.dtype.kind != "f" else []):
            got = f(a, b)
            same(got, f(x, y))
            assert got.numpy().dtype == f(x, y).dtype


def test_booleans_and_packed_types():
    for dev, n in itertools.product(DEVICES, [0, 1, 31, 32, 33, 1500]):
        x, y = numbers(n, bool, 1), numbers(n, bool, 2)
        a, b = dev.array(x), dev.array(y)

        same(a & b, x & y)
        same(~(a ^ b), ~(x ^ y))
        same((a | b).astype(yl.f32) * 2, (x | y) * 2)
        same(a.sum(), x.sum())
        assert bool(a.any()) == x.any() and bool(a.all()) == x.all()

        z = numbers(n, "u1") & 3
        c = dev.array(z, dtype=yl.u2)
        same(c + c, (z + z) & 3)
        same(c[3:], z[3:])
        c[1::2] = 1
        z[1::2] = 1
        same(c, z)


def test_types_and_numbers():
    dev = DEVICES[0]
    make = lambda t: dev.zeros(3, t)

    assert (make(yl.i16) + make(yl.i8)).dtype == yl.i16
    assert (make(yl.u8) + make(yl.i8)).dtype == yl.i16
    assert (make(yl.i32) + make(yl.f32)).dtype == yl.f32
    assert (make(yl.i32) + 1).dtype == yl.i32
    assert (make(yl.i32) + 1.5).dtype == yl.f32
    assert (make(yl.i32) / 2).dtype == yl.f32
    assert (make(yl.f16) * 2).dtype == yl.f16
    assert (1 - make(yl.f32)).tolist() == [1, 1, 1]
    assert (2 ** make(yl.f32)).tolist() == [1, 1, 1]

    with raises(ValueError, "300 does not fit into u8"):
        make(yl.u8) + 300
    with raises(TypeError, "unsupported operand"):
        make(yl.u8) + "a"
    with raises(ValueError, "broadcast"):
        make(yl.u8) + dev.zeros(4, yl.u8)


def test_broadcasting():
    pairs = [((3, 1), (1, 4)), ((5, 1, 300), (40, 1)), ((), (3, 2)), ((1, 0), (4, 1)), ((2, 3), (3,))]
    for dev, (s, t) in itertools.product(DEVICES, pairs):
        x, y = numbers(s, seed=1), numbers(t, seed=2)

        same(dev.array(x) * dev.array(y) + 1, x * y + 1)
        same(dev.array(x) - y, x - y)
        same(y - dev.array(x), y - x)
        same(dev.array(x).broadcast_to((2, *np.broadcast_shapes(s, t))).sum(), np.broadcast_to(x, (2, *np.broadcast_shapes(s, t))).sum(), 1e-4)
        same(yo.where(dev.array(x) > 0, dev.array(y), 7), np.where(x > 0, y, 7))


def reductions():
    """Yields an array of each device and shape in both kinds, with every choice of axes."""
    for dev, shape in itertools.product(DEVICES, SHAPES):
        x = numbers(shape)
        a = dev.array(x)
        axes = [None, *range(-len(shape), len(shape)), *itertools.combinations(range(len(shape)), 2)]

        for axis, keep in itertools.product(axes, [False, True]):
            yield a, x, {"axis": axis, "keepdims": keep}


def test_sums():
    for a, x, both in reductions():
        same(a.sum(**both), x.sum(**both), 1e-4)
        same((a * 0.5).prod(**both), (x * 0.5).prod(**both), 1e-4)

    for dev, shape in itertools.product(DEVICES, SHAPES):
        x = numbers(shape)
        for axis in [None, *range(len(shape))]:
            same(dev.array(x).cumsum(axis), x.cumsum(axis), 1e-3)


def test_any_and_all():
    for a, x, both in reductions():
        same((a > 1).any(**both), (x > 1).any(**both))
        same((a > -3).all(**both), (x > -3).all(**both))


def test_least_and_greatest():
    for a, x, both in reductions():
        if not x.size:
            continue

        same(a.min(**both), x.min(**both))
        same((a + 1).max(**both), (x + 1).max(**both))
        if not isinstance(both["axis"], tuple):
            same(a.argmax(**both), x.argmax(**both))
            same(a.argmin(**both), x.argmin(**both))


def test_means():
    for a, x, both in reductions():
        if x.size:
            same(a.mean(**both), x.mean(**both), 1e-4)
            same(a.var(**both), x.var(**both), 1e-3)
            same(a.std(**both), x.std(**both), 1e-3)


def test_reductions_without_elements():
    a = DEVICES[0].zeros((0, 3))
    assert a.min(axis=1).shape == (0,)
    with raises(ValueError, "no elements"):
        a.max()
    with raises(ValueError, "no axis 2 among 2"):
        a.sum(2)


def test_reductions_of_small_types():
    types = ["f2", "i1", "u1", "i2", "u2", "i8", "u8"]
    for dev, dtype in itertools.product(DEVICES, types):
        x = numbers((37, 65), dtype)
        a = dev.array(x)

        for axis in (None, 0, 1):
            same(a.max(axis), x.max(axis))
            same(a.argmin(axis), x.argmin(axis))
            if x.dtype.kind != "f":
                same(a.sum(axis), x.sum(axis))


def test_matrix_products():
    shapes = [
        ((3,), (3,)),
        ((3,), (3, 4)),
        ((2, 3), (3,)),
        ((2, 3), (3, 4)),
        ((65, 33), (33, 17)),
        ((5, 1, 3), (3, 1)),
        ((4, 2, 3), (3, 5)),
        ((2, 1, 9, 7), (3, 7, 8)),
        ((2, 0), (0, 3)),
        ((0, 2), (2, 3)),
    ]
    for dev, (s, t), dtype in itertools.product(DEVICES, shapes, ["f4", "i4"]):
        x, y = numbers(s, dtype, 1), numbers(t, dtype, 2)
        a, b = dev.array(x), dev.array(y)
        same(a @ b, x @ y, 1e-4 if dtype == "f4" else 0)

        if len(s) == len(t) == 2:
            same(b.T @ a.T, y.T @ x.T, 1e-4 if dtype == "f4" else 0)

    with raises(ValueError, "no product"):
        DEVICES[0].ones((2, 3)) @ DEVICES[0].ones((2, 3))


def test_views():
    keys = [
        np.s_[1],
        np.s_[-1, 2:],
        np.s_[::-1],
        np.s_[1:0],
        np.s_[..., 0],
        np.s_[::2, ::-3],
        np.s_[None, 1:3, None, ..., -1],
        np.s_[:, 1:-1, ::4],
    ]
    for dev, key in itertools.product(DEVICES, keys):
        x = numbers((6, 7, 35))
        a = dev.array(x)
        same(a[key], x[key])
        same(a[key] * 2 + 1, x[key] * 2 + 1)
        same(a.transpose(2, 0, 1)[key], x.transpose(2, 0, 1)[key])

        # A write goes to the memory of all.
        a[key] = 5
        x[key] = 5
        same(a, x)
        a[key] += 1
        x[key] += 1
        same(a, x)
        part = numbers(x[key].shape, seed=3)
        a[key] = part
        x[key] = part
        same(a, x)

    a = DEVICES[0].array(numbers((6, 7)))
    with raises(IndexError, "too many"):
        a[0, 0, 0]
    with raises(ValueError, "broadcast"):
        a[1:3] = a[:3]


def test_shapes():
    for dev in DEVICES:
        x = numbers((4, 1, 6))
        a = dev.array(x)
        same(a.T, x.T)
        same(a.T.reshape(8, 3), x.T.reshape(8, 3))
        same(a.T.flatten(), x.T.flatten())
        same(a.squeeze(), x.squeeze())
        same(a.squeeze(1).expand_dims(-1), x.squeeze(1)[..., None])
        same(yo.concatenate([a, a + 1], axis=1), np.concatenate([x, x + 1], 1))
        same(yo.concatenate([a[:0], a], axis=0), x)
        same(yo.stack([a, a * 2], axis=-1), np.stack([x, x * 2], -1))
        for got, want in zip(yo.split(a, 3, axis=2), np.split(x, 3, 2), strict=True):
            same(got, want)
        for got, want in zip(yo.split(a, [1, 3]), np.split(x, [1, 3]), strict=True):
            same(got, want)
        for got, want in zip(yo.split(a, np.array([-3, 99]), -1), np.split(x, [-3, 99], -1), strict=True):
            same(got, want)
        for got, want in zip(a, x, strict=True):
            same(got, want)

    with raises(ValueError, "4 elements have no 3 equal parts"):
        yo.split(a, 3)
    with raises(ValueError, "no axis 3 among 3"):
        yo.split(a, 1, axis=3)


def test_positions():
    for dev in DEVICES:
        x = numbers((5, 40, 3))
        a = dev.array(x)
        at = np.array([[2, 0], [-1, 2]])
        same(a[at], x[at])
        same(a[:, at], x[:, at])
        same((a * 2)[1, [39, -40]], (x * 2)[1, [39, -40]])
        same(a.take(at, axis=-1), x.take(at, axis=-1))
        same(a.T.take([1, 1], 1), x.T.take([1, 1], 1))

        # Positions that do not exist read nothing.
        same(a.take([5, 100_000, -6, -(2**31), 1])[:4], np.zeros((4, 40, 3)))
        same(a[:0].take([0, 1]), np.zeros((2, 40, 3)))
        same(a.take(np.zeros((0, 2), int)), np.zeros((0, 2, 40, 3)))

        a[a < 0] = 0
        x[x < 0] = 0
        same(a, x)
        a[dev.array([True, False, True, False, False])] = 9
        x[[0, 2]] = 9
        same(a, x)

    with raises(IndexError, "yothon.where"):
        a[a > 0]
    with raises(IndexError, "one ... at most"):
        a[..., ...]
    with raises(IndexError, "one array at most"):
        a[[0], [0]]
    with raises(IndexError, "a mask of shape"):
        a[dev.array([True])] = 1
    with raises(ValueError, "slice step"):
        a[::0]


def test_results_do_not_see_later_writes():
    for dev in DEVICES:
        x = numbers((50, 40))
        a = dev.array(x)
        lazy = a * 2 + a.sum(0)
        view = a[::2]
        more = view + lazy[::2]
        want = x * 2 + x.sum(0)
        half = x[::2] + want[::2]

        a[:] = 0
        same(lazy, want, 1e-4)
        same(more, half, 1e-4)
        same(view, np.zeros((25, 40)))

        # In place, with a source that overlaps.
        b = dev.array(x)
        y = x.copy()
        b[1:] += b[:-1]
        y[1:] += y[:-1].copy()
        same(b, y)
        b[:] = b[::-1]
        same(b, y[::-1])

        # A name of its own is not another array.
        c = d = dev.array(x)
        e = c * 1
        c += 1
        same(d, x + 1)
        same(e, x)

        f = dev.arange(5)
        with raises(ValueError, "cannot hold"):
            f += 0.5


def test_kernels_and_expressions():
    @yl.kernel
    def double(x: yl.ptr(), y: yl.ptr(), B: yl.const):
        i = yl.range(B)
        y[i] = x[i] * 2

    for dev in DEVICES:
        x = numbers((8, 16))
        a, y = dev.array(x), dev.zeros((8, 16))
        before = y + 1

        double[2](a + 1, y, B=64)
        same(y, (x + 1) * 2)
        same(before, np.ones((8, 16)))

        # Arrays with gaps go through a copy.
        z = dev.zeros((16, 8))
        double[2](a, z.T, B=64)
        same(z, x.T * 2)
        with raises(ValueError, "copy()"):
            double[1](a[:, ::2], a[:, 1::2], B=64)


def test_new_arrays():
    for dev in DEVICES:
        for args in [(5,), (2, 9), (9, 2, -3), (0, 1, 0.25), (3, 3), (5, 0)]:
            same(dev.arange(*args), np.arange(*args))
        same(dev.arange(3, dtype=yl.u8), np.arange(3))
        same(dev.linspace(0, 1, 5), np.linspace(0, 1, 5), 1e-6)
        same(dev.eye(4, 6, k=-1), np.eye(4, 6, -1))

        a = dev.uniform((100, 100), 2, 4, seed=1)
        assert 2 <= float(a.min()) and float(a.max()) <= 4 and abs(float(a.mean()) - 3) < 0.03
        b = dev.normal(20_000, 1, 2, seed=1)
        assert abs(float(b.mean()) - 1) < 0.06 and abs(float(b.std()) - 2) < 0.06
        c = dev.ints(10_000, -3, 4, seed=1).numpy()
        assert set(c) == set(range(-3, 4)) and np.bincount(c + 3).min() > 1200

        with raises(TypeError, "i32 holds no fractions"):
            dev.uniform(3, dtype=yl.i32)
        with raises(ValueError, "the step is not zero"):
            dev.arange(1, 2, 0)
        for new in [dev.ones, dev.empty, lambda shape: dev.array(np.ones(shape))]:
            assert new((1,) * 16).shape == (1,) * 16
            with raises(ValueError, "at most 16 axes"):
                new((1,) * 17)

        # The same seed gives the same numbers everywhere.
        ref = yo.device("ref")
        same(dev.ints(99, 0, 2**20, seed=7), ref.ints(99, 0, 2**20, seed=7).numpy())
        assert (dev.uniform(9) != dev.uniform(9)).any()


def test_numpy_shares_memory():
    for dev in DEVICES:
        x = numbers((4, 6))
        a = dev.array(x)
        np.testing.assert_array_equal(np.asarray(a.T), x.T)
        np.testing.assert_array_equal(np.asarray(a, dtype=np.float64), x)

        if dev.kind != "cpu" or dev.name == "ref":
            continue

        view = a.numpy(copy=False)
        lazy = a + 1
        view[0] = 5
        assert a[0].tolist() == [5.0] * 6
        same(lazy, x + 1)
        a[1] = 6
        assert view[1].tolist() == [6.0] * 6

        # The memory lives as long as somebody uses it.
        view = dev.array(x)[:, ::2].numpy(copy=False)
        np.testing.assert_array_equal(view, x[:, ::2])


def test_numbers_text_and_files():
    for dev in DEVICES:
        assert dev.array([[7]]).item() == 7 and float(dev.array(1.5)) == 1.5
        with raises(ValueError, "one"):
            bool(dev.ones(2))
        assert repr(dev.array([[1, 2], [3, 40]])).startswith("yothon.Array([[ 1,  2],\n              [ 3, 40]], dtype=i32")
        text = repr(dev.arange(1_000_000))
        assert "[     0,      1,      2, ..., 999997" in text

        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "a.npy"
            for dtype, shape in itertools.product(["f4", "f2", "i8", "u1", "?"], SHAPES):
                x = numbers(shape, dtype)
                dev.array(x).save(path)
                same(dev.load(path), x)
                assert np.load(path).dtype == x.dtype and np.load(path).shape == shape

            x = numbers((3, 4))
            np.save(path, np.asfortranarray(x))
            same(dev.load(path), x)
            path.write_bytes(b"no array")
            with raises(yo.Error, "no .npy"):
                dev.load(path)


def test_devices():
    a = DEVICES[0].arange(5) * 2
    b = a.to(yo.device("ref"))
    assert b.device.name == "ref" and b.tolist() == [0, 2, 4, 6, 8]
    with raises(ValueError, "`to`"):
        a + DEVICES[1].arange(5)
    with raises(ValueError, "`to`"):
        a[:] = DEVICES[1].arange(5) * 2
    with raises(ValueError, "`to`"):
        DEVICES[0].ones((2, 2)) @ DEVICES[1].ones((2, 2))


def test_long_expressions():
    for dev in DEVICES:
        x = data(yl.f32)
        a, y = dev.array(x), x
        for k in range(200):
            a = a * 0.5 + k
            y = y * np.float32(0.5) + np.float32(k)
        same(a, y, 1e-5)
