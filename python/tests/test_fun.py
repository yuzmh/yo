"""Functions made of operations, products of parts, bits, random numbers and lanes."""

import math

import numpy as np
from util import DEVICES, GROUPS, IS_GPU, N, check, data, raises

import yo
import yo.lang as yl

UNSIGNED = [yl.u8, yl.u16, yl.u32, yl.u64]
SIGNED = [yl.i8, yl.i16, yl.i32, yl.i64]


def each(f, *types):
    """Returns a function of arrays that computes each element with numbers of Python."""
    return np.vectorize(lambda *args: f(*(a.item() for a in args)), otypes=[*types] or None)


def test_functions_of_floats():
    small = lambda x: np.tanh(x)
    kinds = [
        (yl.tan, np.tan, None),
        (yl.asin, np.arcsin, small),
        (yl.acos, np.arccos, small),
        (yl.atan, np.arctan, None),
        (yl.sinpi, lambda x: np.sin(np.pi * np.fmod(x, 2)), None),
        (yl.cospi, lambda x: np.cos(np.pi * np.fmod(x, 2)), None),
        (yl.sinh, np.sinh, None),
        (yl.cosh, np.cosh, None),
        (yl.expm1, np.expm1, None),
        (yl.log1p, np.log1p, np.abs),
        (yl.erf, each(math.erf, float), None),
        (yl.cbrt, np.cbrt, None),
        (yl.rsqrt, lambda x: 1 / np.sqrt(x), lambda x: np.abs(x) + 0.1),
        (yl.sigmoid, lambda x: 1 / (1 + np.exp(-x)), None),
        (yl.softplus, lambda x: np.log1p(np.exp(x)), None),
        (yl.gelu, each(lambda x: x * math.erfc(-x / 2**0.5) / 2, float), None),
    ]

    for t, tol in [(yl.f32, 1e-5), (yl.f64, 1e-13)]:
        x = data(t, 1) / 4

        for f, want, change in kinds:
            # GPUs have no sine of double precision, which the tangent takes.
            if IS_GPU and t == yl.f64 and f is yl.tan:
                continue

            y = x if change is None else change(x)
            check(f, want, y, types=[t], out=t, tol=tol)

        y = data(t, 2)
        check(yl.atan2, np.arctan2, x, y, types=[t, t], out=t, tol=tol)
        check(yl.hypot, np.hypot, x, y, types=[t, t], out=t, tol=tol)

    with raises(TypeError, "floats", "i32"):
        check(yl.erf, np.abs, data(yl.i32), types=[yl.i32], out=yl.i32)


def test_products_of_parts():
    def dot(count, kinds):
        def f(a, b, c):
            a, b = (v.view(k).reshape(-1, count).astype(np.int64) for v, k in zip([a, b], kinds))
            return ((a * b).sum(1) + c).astype(np.uint64).astype(np.uint32).view(c.dtype)

        return f

    args = [data(yl.u32, seed) for seed in (1, 2, 3)]
    bytes_of = {yl.u32: np.uint8, yl.i32: np.int8}

    for a in bytes_of:
        for b in bytes_of:
            out = yl.u32 if a == b == yl.u32 else yl.i32
            types = [a, b, out]
            vals = [v.view(f"{'i' if t.signed else 'u'}4") for v, t in zip(args, types)]
            want = dot(4, [bytes_of[a], bytes_of[b]])
            check(yl.dot4, want, *vals, types=types, out=out)

    vals = [v.view(np.int32) for v in args]
    check(yl.dot2, dot(2, [np.int16] * 2), *vals, types=[yl.i32] * 3, out=yl.i32)

    with raises(TypeError, "words"):
        check(yl.dot4, dot(4, "bb"), *[data(yl.u8)] * 3, types=[yl.u8] * 3, out=yl.u8)


def test_bits():
    def pdep(x, mask):
        places = [k for k in range(64) if mask >> k & 1]
        return sum((x >> j & 1) << k for j, k in enumerate(places))

    def pext(x, mask):
        places = [k for k in range(64) if mask >> k & 1]
        return sum((x >> k & 1) << j for j, k in enumerate(places))

    def clmul(x, y):
        out = 0
        for k in range(64):
            out ^= (x << k) * (y >> k & 1)
        return out

    for t in UNSIGNED:
        a, b = data(t, 1), data(t, 2)
        kind = {"types": [t, t], "out": t}
        bits = t.bits
        kept = lambda f: each(f, np.uint64)

        check(yl.pdep, kept(pdep), a, b, **kind)
        check(yl.pext, kept(pext), a, b, **kind)
        check(lambda a, b: yl.clmul(a, b)[0], kept(lambda x, y: clmul(x, y) & t.max), a, b, **kind)
        check(lambda a, b: yl.clmul(a, b)[1], kept(lambda x, y: clmul(x, y) >> bits), a, b, **kind)
        check(lambda a, b: yl.bswap(a), lambda a, b: a.byteswap(), a, b, **kind)


def test_integers_with_room():
    for t in [*UNSIGNED, *SIGNED]:
        a, b = data(t, 1), data(t, 2)
        kind = {"types": [t, t], "out": t}
        plain = {**kind, "out": yo.DType(t.name.replace("i", "u"))}
        mask = 2**t.bits - 1
        whole = np.int64 if t.signed else np.uint64

        check(yl.avg_floor, each(lambda x, y: x + y >> 1, whole), a, b, **kind)
        check(yl.avg_ceil, each(lambda x, y: x + y + 1 >> 1, whole), a, b, **kind)
        check(yl.abs_diff, each(lambda x, y: abs(x - y), np.uint64), a, b, **plain)

        low = each(lambda x, y: x * y & mask, np.uint64)
        high = each(lambda x, y: x * y >> t.bits, whole)
        check(lambda a, b: yl.mul_wide(a, b)[0], low, a, b, **plain)
        check(lambda a, b: yl.mul_wide(a, b)[1], high, a, b, **kind)

        # The greatest number wraps when it is rounded up.
        a = a // 2
        check(lambda a, b: yl.round_shift(a, 3), each(lambda x, y: x + 4 >> 3, whole), a, b, **kind)

    for t in UNSIGNED:
        a, b = data(t, 1), data(t, 2)
        kind = {"types": [t, t], "out": t}
        mask = t.max

        for c in (0, 1):
            add = each(lambda x, y: x + y + c & mask, np.uint64)
            over = each(lambda x, y: int(x + y + c > mask), np.uint64)
            rest = each(lambda x, y: x - y - c & mask, np.uint64)
            under = each(lambda x, y: int(x - y - c < 0), np.uint64)

            check(lambda a, b: yl.add_carry(a, b, c == 1)[0], add, a, b, **kind)
            check(lambda a, b: yl.add_carry(a, b, c == 1)[1].astype(t), over, a, b, **kind)
            check(lambda a, b: yl.sub_borrow(a, b, c == 1)[0], rest, a, b, **kind)
            check(lambda a, b: yl.sub_borrow(a, b, c == 1)[1].astype(t), under, a, b, **kind)


def test_random_numbers():
    @yl.kernel
    def draw(y: yl.ptr(yl.f32), z: yl.ptr(yl.f32), k: yl.ptr(yl.u32), B: yl.const = 64):
        i = yl.range(B)
        a, b, c, d = yl.philox((i, 0, 0, 0), key=(7, 0))
        y[i] = yl.uniform(a)
        z[i], _ = yl.normal(b, c)
        k[i] = yl.mix(d)

    results = []

    for dev in DEVICES:
        n = 4096
        y, z, k = dev.empty(n), dev.empty(n), dev.empty(n, yl.u32)
        draw[n // 64](y, z, k)
        results.append([x.numpy() for x in (y, z, k)])

    y, z, k = results[0]
    assert y.min() >= 0 and y.max() < 1 and abs(y.mean() - 0.5) < 0.02
    assert abs(z.mean()) < 0.06 and abs(z.std() - 1) < 0.05
    assert len(set(k.tolist())) > 4090

    for a, b in zip(*results):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_philox_gives_the_published_words():
    @yl.kernel
    def words(y: yl.ptr(yl.u32)):
        for k, v in enumerate(yl.philox((0, 0, 0, 0))):
            y[yl.group_id() * 4 + k] = v

    for dev in DEVICES:
        y = dev.empty(4, yl.u32)
        words[1](y)
        assert y.tolist() == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]


def test_sorting_networks():
    def middle(a, b, c):
        return yl.sort(a, b, c)[1]

    for t in (yl.f32, yl.i32, yl.u8):
        args = [data(t, seed) for seed in (1, 2, 3)]
        want = lambda *args: np.sort(np.stack(args), axis=0)[1]
        check(middle, want, *args, types=[t] * 3, out=t)


def test_lanes():
    @yl.kernel
    def lanes(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), z: yl.ptr(yl.i32), t: yl.ptr(yl.i32)):
        i = yl.group_id()
        v = yl.load(x, i * 8, lanes=8)
        front = yl.compress(v, v > 0)
        yl.store(y, i * 8, front)
        yl.store(z, i * 8, yl.expand(front, v > 0))
        yl.store(t, i * 8, yl.shuffle(v, [7, 6, 5, 4, 3, 2, 1, 0]))

    @yl.kernel
    def table(x: yl.ptr(yl.u32), y: yl.ptr(yl.f32), B: yl.const = N):
        i = yl.range(B)
        y[i] = yl.lookup(yl.vector(1.5, 2.5, -1.0, 0.25), x[i] % 4)

    x = np.random.default_rng(3).integers(-9, 9, 32, np.int32)
    rows = x.reshape(4, 8)
    front = np.array([[*r[r > 0], *([0] * (r <= 0).sum())] for r in rows])

    for dev in DEVICES:
        outs = [dev.empty(32, yl.i32) for _ in range(3)]
        lanes[4](dev.array(x), *outs)
        y, z, t = (o.numpy().reshape(4, 8) for o in outs)

        np.testing.assert_array_equal(y, front)
        np.testing.assert_array_equal(z, np.maximum(rows, 0))
        np.testing.assert_array_equal(t, rows[:, ::-1])

        index = data(yl.u32)
        y = dev.empty(N * GROUPS)
        table[GROUPS](dev.array(index), y)
        np.testing.assert_array_equal(y.numpy(), np.array([1.5, 2.5, -1.0, 0.25])[index % 4])
