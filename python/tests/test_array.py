"""Devices and arrays."""

import ctypes
import gc
import pickle
import subprocess
import sys

import numpy as np
from util import DEVICES, FLOATS, INTS, data, numpy_type, raises

import yothon as yo
import yothon.lang as yl

EVERY = [yl.u1, yl.u2, yl.u4, *INTS, *FLOATS, yl.bf16]


def test_devices():
    dev = DEVICES[0]
    assert yo.device(dev.name) == dev
    assert yo.device(dev.name) != yo.device(dev.name, level="none")
    assert yo.device(dev.name) == yo.device(dev.name, level="balanced")
    assert repr(yo.device(dev.name, level="max")).endswith('level="max")')

    with raises(ValueError, "there are"):
        yo.device(dev.name, level="fast")
    assert len({dev, yo.device(dev.name)}) == 1
    assert dev.kind in ("cpu", "gpu") and dev.description

    with raises(yo.Error, "no device `tpu`", "`cpu`"):
        yo.device("tpu")


def test_numpy_and_back():
    for t in EVERY:
        x = data(t, 1, 24).reshape(2, 3, 4)
        for dev in DEVICES:
            a = dev.array(x, dtype=t)
            assert (a.shape, a.dtype, a.size, len(a)) == ((2, 3, 4), t, 24, 2)
            assert a.nbytes == 24 * t.bits // 8

            out = a.numpy()
            assert out.dtype == numpy_type(t) and out.flags.writeable
            np.testing.assert_array_equal(out, x)
            np.testing.assert_array_equal(np.asarray(a), x)
            assert np.asarray(a, dtype=np.float64).dtype == np.float64
            np.testing.assert_array_equal(np.array(a.tolist()), x)


def test_types_of_data():
    dev = DEVICES[0]

    for t in [yl.u1, *INTS, *FLOATS]:
        assert dev.array(np.zeros(3, numpy_type(t))).dtype == t
    assert dev.array([1, 2]).dtype == yl.i32
    assert dev.array([1, 2.5]).dtype == yl.f32
    assert dev.array([True, False]).dtype == yl.u1
    assert dev.array(b"abc").tolist() == [97, 98, 99]

    # Arrays with gaps between their elements, or another order.
    x = np.arange(24, dtype=np.int32).reshape(4, 6)
    np.testing.assert_array_equal(dev.array(x[::2, ::-3]).numpy(), x[::2, ::-3])
    np.testing.assert_array_equal(dev.array(x.T).numpy(), x.T)

    scalar = dev.array(5)
    assert scalar.shape == () and scalar.tolist() == 5
    assert dev.array([]).shape == (0,) and dev.array([]).numpy().size == 0


def test_filled_arrays():
    for t in EVERY:
        for dev in DEVICES:
            assert dev.zeros(9, t).tolist() == [0] * 9
            assert dev.ones((3, 3), t).tolist() == [[1] * 3] * 3
            assert dev.full(5, 1, dtype=t).tolist() == [1] * 5

            a = dev.empty(shape=(2, 5), dtype=t)
            a.fill(1)
            assert a.tolist() == [[1] * 5] * 2

    dev = DEVICES[0]
    assert dev.zeros(2).dtype == yl.f32
    assert dev.full(3, 7).dtype == yl.i32
    assert dev.full(3, -0.5).tolist() == [-0.5] * 3
    big = dev.full(700_000, 0x0102030405060708, dtype=yl.i64).numpy()
    assert (big == 0x0102030405060708).all()


def test_conversion_checks_numbers():
    dev = DEVICES[0]

    with raises(ValueError, "300 does not fit into u8"):
        dev.array([1, 300], dtype=yl.u8)
    with raises(ValueError, "-1 does not fit into u32"):
        dev.array(np.array([-1]), dtype=yl.u32)
    with raises(ValueError, "0.5 is no integer"):
        dev.full(3, 0.5, dtype=yl.i32)
    with raises(TypeError, "no type for elements"):
        dev.array(np.zeros(3, np.complex64))
    with raises(ValueError, "different lengths"):
        dev.array([[1, 2], [3]])
    with raises(ValueError, "different lengths"):
        dev.array([[1, 2], 3])
    with raises(TypeError, "holds no numbers"):
        dev.array(["a", "b"])
    assert dev.array(np.array([0.1]), dtype=yl.f32).tolist() == [np.float32(0.1)]


def test_wrong_shapes():
    dev = DEVICES[0]

    for wrong in [-1, (2, -1), 1.5, "2", None]:
        with raises(ValueError, "a shape is a count or several"):
            dev.zeros(wrong)
    with raises(ValueError, "too large"):
        dev.zeros((2**40, 2**40))
    with raises(yo.Error, "bytes"):
        dev.zeros(2**50)


def test_views_share_memory():
    for dev in DEVICES:
        a = dev.array(np.arange(12, dtype=np.int32))
        b = a.reshape(3, 4)
        assert b[1].tolist() == [4, 5, 6, 7]
        assert b[-1:].tolist() == [[8, 9, 10, 11]]
        assert b[1:].reshape(-1).tolist() == list(range(4, 12))

        a[2:4].fill(0)
        assert b.tolist()[0] == [0, 1, 0, 0]
        b[2].write([1, 2, 3, 4])
        assert a.tolist()[8:] == [1, 2, 3, 4]

    dev = DEVICES[0]
    bits = dev.zeros(64, yl.u1)
    bits[32:].fill(1)
    assert sum(bits.tolist()) == 32
    assert sum(bits[8:33].tolist()) == 1
    with raises(IndexError, "not within 12"):
        a[12]
    with raises(ValueError, "12 elements do not have the shape [5, -1]"):
        a.reshape(5, -1)
    with raises(ValueError, "the shape [3, 4], and the data [12]"):
        b.write(np.zeros(12, np.int32))


def test_conversions_give_arrays_of_their_own():
    for dev in DEVICES:
        x = dev.arange(4)
        y = x.astype(x.dtype)
        y[0] = 9
        assert (x.tolist(), y.tolist()) == ([0, 1, 2, 3], [9, 1, 2, 3])

        # The write comes after the conversion.
        y = x.astype(x.dtype)
        x[1] = 7
        assert (x.tolist(), y.tolist()) == ([0, 7, 2, 3], [0, 1, 2, 3])

        # Neither is computed yet.
        x = dev.arange(4) + 1
        y = x.astype(x.dtype)
        y[0] = 9
        assert (x.tolist(), y.tolist()) == ([1, 2, 3, 4], [9, 2, 3, 4])

        # Operations that change nothing do the same.
        for f in (lambda a: a**1, lambda a: a[:1].cumsum()):
            x = dev.arange(4)
            f(x)[0] = 9
            assert x.tolist() == [0, 1, 2, 3]


def test_memory_lives_as_long_as_it_is_used():
    dev = yo.device(DEVICES[0].name)
    a = dev.array([1, 2, 3])
    part = a[1:]
    a.free()
    a.free()
    with raises(ValueError, "was freed"):
        a.numpy()
    with raises(ValueError, "was freed"):
        a[0]
    assert part.tolist() == [2, 3]
    assert a.shape == (3,)

    del dev, a
    gc.collect()
    assert part.device.array([4]).tolist() == [4]


def test_types_as_objects():
    assert repr(yl.f32) == "yl.f32" and yl.f32.name == "f32"
    assert (yl.u8.min, yl.u8.max, yl.i8.min, yl.u64.max) == (0, 255, -128, 2**64 - 1)
    assert yl.f16.max == 65504 and yl.f32.max == np.finfo(np.float32).max
    assert yl.u4.bits == 4 and not yl.u4.signed and yl.i64.signed
    assert pickle.loads(pickle.dumps(yl.bf16)) == yl.bf16
    assert len({yl.i32, yl.u32, yl.i32}) == 2


def test_numpy_is_optional():
    code = (
        "import sys; sys.modules['numpy'] = None\n"
        "import yothon as yo, yothon.lang as yl\n"
        "a = yo.device('ref').array([[1.5, 2], [3, 4]])\n"
        "assert a.tolist() == [[1.5, 2.0], [3.0, 4.0]]\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_errors_as_objects():
    assert repr(pickle.loads(pickle.dumps(yo.Error("no")))) == "Error('no')"
    assert yo.Error.__module__ == "yothon"


def test_numbers_that_are_none():
    dev = DEVICES[0]

    class Endless:
        def __index__(self):
            return self

    with raises(TypeError, "__index__"):
        dev.full(3, Endless())

    endless = []
    endless.append(endless)
    with raises(ValueError, "lists inside of each other"):
        dev.array(endless)


def test_great_shapes():
    dev = DEVICES[0]

    x = dev.ones(1).broadcast_to(2**62)
    assert x.size == 2**62 and x.nbytes == 2**64

    x = dev.empty((2**40, 2**40, 0))
    assert x.size == x.nbytes == 0

    for k in (2**32, 2**63 - 1, -(2**63)):
        assert dev.eye(4, 4, k).tolist() == np.zeros((4, 4)).tolist()


def test_wrong_indices():
    x = DEVICES[0].ones((3, 2))
    with raises(IndexError, "not within"):
        x[2**70]
    assert x[[]].shape == (0, 2) and x.take([], axis=1).shape == (3, 0)
    assert x.reshape(np.int64(6)).shape == (6,)


class View(ctypes.Structure):
    """The start of `Py_buffer`."""

    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("rest", ctypes.c_void_p * 2),
    ]


def test_buffers():
    dev = yo.device("cpu")
    get, release = ctypes.pythonapi.PyObject_GetBuffer, ctypes.pythonapi.PyBuffer_Release
    get.argtypes = [ctypes.py_object, ctypes.c_void_p, ctypes.c_int]
    release.argtypes = [ctypes.c_void_p]
    release.restype = None

    simple, strides, rows, columns, either = 0, 0x18, 0x38, 0x58, 0x98
    x = dev.arange(6).reshape(2, 3).eval()

    for array, fits in (
        (x, {simple, strides, rows, either}),
        (x.T, {strides, columns, either}),
        (x[:, ::2], {strides}),
        (x[0], {simple, strides, rows, columns, either}),
    ):
        for flags in (simple, strides, rows, columns, either):
            view = View(obj=1)

            try:
                get(array, ctypes.byref(view), flags)
            except BufferError:
                assert flags not in fits and view.obj is None
                continue

            assert flags in fits
            assert (view.shape is None) == (view.strides is None) == (flags == simple)
            release(ctypes.byref(view))


def test_memory_without_a_format():
    x = yo.device("cpu").ones(3, yl.bf16)
    with raises(BufferError, "bf16"):
        x.numpy(copy=False)
