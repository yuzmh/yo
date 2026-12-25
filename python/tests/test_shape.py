"""Tiles and vectors: broadcasting, reductions, scans and other shapes."""

import numpy as np
from util import DEVICES, FLOATS, INTS, data, raises

import yothon.lang as yl

SHAPE = (6, 10)


@yl.kernel
def shaped(x: yl.ptr(), y: yl.ptr(), f: yl.const, S: yl.const, M: yl.const):
    """Applies a function to a tile of the shape S, and stores the M results."""
    n = int(np.prod(S))
    group = yl.group_id()
    v = f(x[group * n + yl.iota(S)])
    y[group * M + yl.iota(M)] = yl.broadcast_to(v.reshape(-1), M)


def check(f, expect, dtype=yl.i32, out=None, shape=SHAPE, tol=0.0):
    out = out or dtype
    n = int(np.prod(shape))
    x = data(dtype, 1, 3 * n)
    want = np.stack([np.asarray(expect(part.reshape(shape))).reshape(-1) for part in np.split(x, 3)])

    for dev in DEVICES:
        y = dev.zeros(want.shape, out)
        shaped[3](dev.array(x, dtype=dtype), y, f=f, S=shape, M=want.shape[1])
        if tol:
            np.testing.assert_allclose(y.numpy(), want, rtol=tol, atol=tol)
        else:
            np.testing.assert_array_equal(y.numpy(), want)


def test_reductions():
    for t in [yl.i32, yl.u32, yl.i64, yl.f32, yl.f64]:
        kind = {"dtype": t, "tol": 1e-4 if t in FLOATS else 0}
        same = np.dtype(f"{'i' if t.signed else 'u'}{t.bits // 8}") if t in INTS else None

        for axis in [None, 0, 1, -1, (0, 1)]:
            check(lambda x: x.sum(axis), lambda x: x.sum(axis, dtype=same), **kind)
            check(lambda x: x.min(axis), lambda x: x.min(axis), **kind)
            check(lambda x: x.max(axis), lambda x: x.max(axis), **kind)

        check(lambda x: x.sum(1, keepdims=True) + x, lambda x: x.sum(1, same, keepdims=True) + x, **kind)

    check(lambda x: x.prod(0), lambda x: x.prod(0, dtype=np.int32))
    check(lambda x: yl.reduce(x, "xor", 0), lambda x: np.bitwise_xor.reduce(x, 0))
    check(lambda x: (x > 0).any(1), lambda x: (x > 0).any(1), out=yl.u1)
    check(lambda x: (x > 0).all(0), lambda x: (x > 0).all(0), out=yl.u1)
    check(lambda x: (x > 0).sum(), lambda x: (x > 0).sum())
    check(lambda x: (x > 0).sum(1), lambda x: (x > 0).sum(1))


def test_scans():
    check(lambda x: yl.scan(x), lambda x: np.cumsum(x, 1, dtype=np.int32))
    check(lambda x: yl.scan(x, axis=0), lambda x: np.cumsum(x, 0, dtype=np.int32))
    check(lambda x: yl.scan(x, "mul"), lambda x: np.cumprod(x, 1, dtype=np.int32))
    check(lambda x: yl.scan(x > 0), lambda x: np.cumsum(x > 0, 1, dtype=np.int32))
    check(lambda x: yl.scan(x, "max"), lambda x: np.maximum.accumulate(x, 1))
    check(lambda x: yl.scan(x, "min", 0), lambda x: np.minimum.accumulate(x, 0), dtype=yl.f32)


def test_shapes():
    check(lambda x: x.permute(1, 0), lambda x: x.T)
    check(lambda x: x.T, lambda x: x.T, dtype=yl.u8)
    check(lambda x: x.reshape(10, 6), lambda x: x.reshape(10, 6))
    check(lambda x: x.reshape(4, -1).T, lambda x: x.reshape(4, -1).T)
    check(lambda x: x.permute(2, 0, 1), lambda x: x.transpose(2, 0, 1), shape=(3, 4, 5))
    check(lambda x: x.permute((0, -1, 1)), lambda x: x.transpose(0, 2, 1), shape=(3, 4, 5))


def test_broadcasting():
    row, column = np.arange(10), np.arange(6).reshape(6, 1)

    check(lambda x: x + yl.iota(10), lambda x: x + row.astype(np.int32))
    check(lambda x: x * yl.iota(6, 1), lambda x: x * column.astype(np.int32))
    check(lambda x: yl.iota(6, 1) * yl.iota(10), lambda x: column * row)
    check(lambda x: yl.broadcast_to(x.max(0), 6, 10), lambda x: np.broadcast_to(x.max(0), (6, 10)))


def test_matrix_product():
    @yl.kernel
    def matmul(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), c: yl.ptr(yl.f32), n: yl.i32, B: yl.const):
        row = yl.range(B).reshape(B, 1)
        column = yl.range(B, axis=1)
        total = yl.broadcast_to(0.0, B, B)
        for k in yl.loop(n):
            total = total + a[row * n + k] * b[k * n + column]
        c[row * n + column] = total

    a, b = data(yl.f32, 1, 256).reshape(16, 16), data(yl.f32, 2, 256).reshape(16, 16)
    for dev in DEVICES:
        c = dev.empty((16, 16))
        matmul[4, 4](dev.array(a), dev.array(b), c, 16, B=4)
        np.testing.assert_allclose(c.numpy(), a @ b, rtol=1e-3, atol=1e-3)


def test_vectors():
    @yl.kernel
    def dot(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), z: yl.ptr(yl.i32), n: yl.i32):
        total = yl.splat(0.0, 8)
        for k in yl.loop(0, n, 8):
            total = yl.fma(yl.load(a, k, lanes=8), yl.load(b, k, lanes=8), total)
        y[0] = yl.reduce(total)
        y[1] = total[0] + total[-1]

        v = yl.vec(1, 2, 3, 4) * yl.iota(lanes=4)
        yl.store(z, 0, v)
        z[yl.iota(lanes=4) * 2 + 4] = v

    a, b = data(yl.f32, 1, 64), data(yl.f32, 2, 64)
    for dev in DEVICES:
        y, z = dev.empty(2), dev.zeros(12, yl.i32)
        dot[1](dev.array(a), dev.array(b), y, z, 64)

        lanes = (a * b).reshape(-1, 8).sum(0)
        np.testing.assert_allclose(y.numpy(), [a @ b, lanes[0] + lanes[-1]], rtol=1e-4)
        assert z.tolist() == [0, 2, 6, 12, 0, 0, 2, 0, 6, 0, 12, 0]


def test_errors_of_shapes():
    dev = DEVICES[0]

    def run(f):
        shaped[1](dev.zeros(60, yl.i32), dev.zeros(60, yl.i32), f=f, S=SHAPE, M=60)

    with raises(ValueError, "[6, 10] and a tile of shape [6] do not broadcast"):
        run(lambda x: x + yl.iota(6))
    with raises(ValueError, "60 elements do not have the shape [7, 9]"):
        run(lambda x: x.reshape(7, 9))
    with raises(ValueError, "no axis 2 among 2"):
        run(lambda x: x.sum(2))
    with raises(ValueError, "each of 2 axes once"):
        run(lambda x: x.permute(0, 0))
    with raises(TypeError, "no lanes to index"):
        run(lambda x: x[0])
    with raises(ValueError, '"plus" is no operation'):
        run(lambda x: yl.reduce(x, "plus"))
    with raises(TypeError, "& works on integers"):
        run(lambda x: yl.reduce(yl.f32(x), "and"))
    with raises(ValueError, "1 to 4 positive dimensions"):
        run(lambda x: x.reshape(1, 6, 1, 10, 1))
    with raises(ValueError, "2 to 64 lanes"):
        run(lambda x: yl.iota(lanes=100))
