"""Operations on elements, against NumPy."""

import numpy as np
from util import FLOATS, GROUPS, INTS, IS_GPU, N, check, data, raises, two

import yo
import yo.lang as yl

SMALL = [yl.u1, yl.u2, yl.u4]


def test_every_type_moves():
    for t in [*SMALL, *INTS, *FLOATS, yl.bf16]:
        check(lambda x: x, lambda x: x, data(t), types=[t], out=t)


def test_integer_arithmetic_wraps():
    for t in INTS:
        a, b = data(t, 1), data(t, 2)
        kind = {"types": [t, t], "out": t}

        check(lambda a, b: a + b, np.add, a, b, **kind)
        check(lambda a, b: a - b, np.subtract, a, b, **kind)
        check(lambda a, b: a * b, np.multiply, a, b, **kind)
        check(lambda a, b: a & b, np.bitwise_and, a, b, **kind)
        check(lambda a, b: a | b, np.bitwise_or, a, b, **kind)
        check(lambda a, b: a ^ b, np.bitwise_xor, a, b, **kind)
        check(lambda a, b: yl.minimum(a, b), np.minimum, a, b, **kind)
        check(lambda a, b: yl.maximum(a, b), np.maximum, a, b, **kind)
        check(lambda a, b: -a, lambda a, b: np.negative(a), a, b, **kind)
        check(lambda a, b: ~a, lambda a, b: np.invert(a), a, b, **kind)
        check(lambda a, b: abs(a), lambda a, b: np.abs(a), a, b, **kind)
        check(lambda a, b: a**3, lambda a, b: a * a * a, a, b, **kind)


def test_packed_integers():
    for t in SMALL:
        a, b = data(t, 1), data(t, 2)
        kind = {"types": [t, t], "out": t}
        mask = t.max

        check(lambda a, b: a & b, lambda a, b: a & b, a, b, **kind)
        check(lambda a, b: a ^ b, lambda a, b: a ^ b, a, b, **kind)
        check(lambda a, b: a | b, lambda a, b: a | b, a, b, **kind)
        if t != yl.u1:
            check(lambda a, b: a + b, lambda a, b: (a + b) & mask, a, b, **kind)
            check(lambda a, b: a * b, lambda a, b: (a * b) & mask, a, b, **kind)
            check(lambda a, b: a - b, lambda a, b: (a - b) & mask, a, b, **kind)


def test_division_rounds_down():
    for t in INTS:
        a, b = data(t, 3), data(t, 4)
        b[b == 0] = 3
        if t.signed:
            b[b == -1] = 5
        kind = {"types": [t, t], "out": t}

        check(lambda a, b: a // b, np.floor_divide, a, b, **kind)
        check(lambda a, b: a % b, np.remainder, a, b, **kind)
        check(lambda a, b: yl.rem(a, b), np.fmod, a, b, **kind)
        check(lambda a, b: yl.quot(a, b) * b + yl.rem(a, b), lambda a, b: a, a, b, **kind)

        for k in [1, 2, 3, 16, 100]:
            check(lambda a, b: a // k, lambda a, b: a // k, a, b, **kind)
            check(lambda a, b: a % k, lambda a, b: a % k, a, b, **kind)


def test_shifts():
    for t in INTS:
        a = data(t, 5)
        by = (data(yl.u8, 6) % t.bits).astype(a.dtype)
        kind = {"types": [t, t], "out": t}

        check(lambda a, b: a << b, np.left_shift, a, by, **kind)
        check(lambda a, b: a >> b, np.right_shift, a, by, **kind)
        check(lambda a, b: a >> 3, lambda a, b: a >> 3, a, by, **kind)
        check(lambda a, b: 1 << b, lambda a, b: np.ones_like(a) << b, a, by, **kind)


def test_bits():
    for t in INTS:
        x, y = data(t, 7), data(t, 8)
        w = t.bits
        wide = [int(v) & ((1 << w) - 1) for v in x]
        other = [int(v) & ((1 << w) - 1) for v in y]
        kind = {"types": [t], "out": yl.u8}

        def text(v):
            return format(v, f"0{w}b")

        def given(values, dtype=np.uint8):
            return lambda *_: np.array(values, dtype)

        check(lambda x: yl.u8(yl.popcount(x)), given([v.bit_count() for v in wide]), x, **kind)
        check(lambda x: yl.u8(yl.clz(x)), given([w - v.bit_length() for v in wide]), x, **kind)
        low = [w if v == 0 else (v & -v).bit_length() - 1 for v in wide]
        check(lambda x: yl.u8(yl.ctz(x)), given(low), x, **kind)

        plain = {"types": [t, t], "out": yl.u64}
        unsigned = {8: yl.u8, 16: yl.u16, 32: yl.u32, 64: yl.u64}[w]
        back = [int(text(v)[::-1], 2) for v in wide]
        turned = [((v << 5) | (v >> (w - 5))) & ((1 << w) - 1) for v in wide]
        funnel = [((v << 3) | (u >> (w - 3))) & ((1 << w) - 1) for v, u in zip(wide, other)]

        def bits(v):
            return yl.u64(yl.bitcast(v, unsigned))

        check(lambda a, b: bits(yl.bitreverse(a)), given(back, np.uint64), x, y, **plain)
        check(lambda a, b: bits(yl.rotl(a, 5)), given(turned, np.uint64), x, y, **plain)
        check(lambda a, b: bits(yl.fshl(a, b, 3)), given(funnel, np.uint64), x, y, **plain)

        high = [int(a) * int(b) >> w for a, b in zip(x, y)]
        total = [min(max(int(a) + int(b), t.min), t.max) for a, b in zip(x, y)]
        rest = [min(max(int(a) - int(b), t.min), t.max) for a, b in zip(x, y)]
        same = {"types": [t, t], "out": t}
        check(lambda a, b: yl.mulhi(a, b), given(high, x.dtype), x, y, **same)
        check(lambda a, b: yl.add_sat(a, b), given(total, x.dtype), x, y, **same)
        check(lambda a, b: yl.sub_sat(a, b), given(rest, x.dtype), x, y, **same)


def test_comparisons():
    for t in [*INTS, *FLOATS, yl.bf16]:
        a, b = data(t, 9), data(t, 10)
        b[::3] = a[::3]
        if t in FLOATS:
            a[7] = np.nan
        kind = {"types": [t, t], "out": yl.u1}

        check(lambda a, b: a < b, np.less, a, b, **kind)
        check(lambda a, b: a <= b, np.less_equal, a, b, **kind)
        check(lambda a, b: a > b, np.greater, a, b, **kind)
        check(lambda a, b: a >= b, np.greater_equal, a, b, **kind)
        check(lambda a, b: a == b, np.equal, a, b, **kind)
        check(lambda a, b: a != b, np.not_equal, a, b, **kind)
        check(lambda a, b: (a < b) | ~(a == b), lambda a, b: (a < b) | (a != b), a, b, **kind)


def test_float_arithmetic():
    for t in [*FLOATS, yl.bf16]:
        a, b = data(t, 11), data(t, 12)
        b[b == 0] = 1.5
        kind = {"types": [t, t], "out": t}
        if t == yl.bf16:
            # One operation rounds twice, first to f32.
            kind["tol"] = 1e-2

        check(lambda a, b: a + b, np.add, a, b, **kind)
        check(lambda a, b: a - b, np.subtract, a, b, **kind)
        check(lambda a, b: a * b, np.multiply, a, b, **kind)
        check(lambda a, b: a / b, np.divide, a, b, **kind)
        check(lambda a, b: 1 - a, lambda a, b: 1 - a, a, b, **kind)
        check(lambda a, b: 2 / b, lambda a, b: 2 / b, a, b, **kind)
        check(lambda a, b: a * 0.5, lambda a, b: a * a.dtype.type(0.5), a, b, **kind)
        check(lambda a, b: -a, lambda a, b: -a, a, b, **kind)
        check(lambda a, b: abs(a), lambda a, b: np.abs(a), a, b, **kind)
        check(lambda a, b: a**2, lambda a, b: a * a, a, b, **kind)
        check(lambda a, b: yl.minimum(a, b), np.fmin, a, b, **kind)
        check(lambda a, b: yl.maximum(a, b), np.fmax, a, b, **kind)
        check(lambda a, b: yl.copysign(a, b), np.copysign, a, b, **kind)


def test_math():
    names = "exp exp2 sin cos tanh".split()
    pairs = [(getattr(yl, n), getattr(np, n)) for n in names]

    for t, tol in [(yl.f16, 3e-3), (yl.f32, 1e-6), (yl.f64, 1e-14)]:
        if IS_GPU and t == yl.f64:
            with raises(yo.Error, "in double precision"):
                check(yl.exp, np.exp, data(t), types=[t], out=t)
            continue

        x = data(t, 13) / 4
        for ours, theirs in pairs:
            check(ours, theirs, x, types=[t], out=t, tol=tol)

        x = np.abs(x) + 0.25
        for name in ["log", "log2"]:
            check(getattr(yl, name), getattr(np, name), x, types=[t], out=t, tol=tol)

        y = data(t, 14) / 8
        kind = {"types": [t, t], "out": t, "tol": 4 * tol}
        check(lambda a, b: a**b, np.power, x, y, **kind)
        check(lambda a, b: yl.pow(a, b), np.power, x, y, **kind)
        check(lambda a, b: yl.pow(a, b, positive=True), np.power, x, y, **kind)


def test_roots_and_rounding():
    for t, tol in [(yl.f16, 2e-3), (yl.f32, 2e-7), (yl.f64, 4e-16)]:
        x = data(t, 13) / 4
        for ours, theirs in [
            (yl.floor, np.floor),
            (yl.ceil, np.ceil),
            (yl.trunc, np.trunc),
            (yl.round, np.rint),
        ]:
            check(ours, theirs, x, types=[t], out=t)

        check(yl.sqrt, np.sqrt, np.abs(x), types=[t], out=t, tol=tol)


def test_fma_rounds_once():
    a, b = data(yl.f32, 15), data(yl.f32, 16)
    c = data(yl.f32, 17)
    exact = a.astype(np.float64) * b + c

    check(
        yl.fma,
        lambda *_: exact.astype(np.float32),
        a,
        b,
        c,
        types=[yl.f32] * 3,
        out=yl.f32,
        tol=1e-7,
    )


def test_select():
    for t in [*SMALL, *INTS, *FLOATS, yl.bf16]:
        a, b = data(t, 18), data(t, 19)
        kind = {"types": [t, t], "out": t}

        check(lambda a, b: yl.select(a < b, a, b), lambda a, b: np.where(a < b, a, b), a, b, **kind)
        check(lambda a, b: yl.select(a < b, 1, b), lambda a, b: np.where(a < b, 1, b), a, b, **kind)


def test_casts():
    everything = [*SMALL, *INTS, *FLOATS, yl.bf16]

    for source in everything:
        x = data(source, 20)
        for to in everything:
            fits = x
            if source in [*FLOATS, yl.bf16] and to not in [*FLOATS, yl.bf16]:
                # NumPy leaves open what happens outside of the range.
                fits = np.clip(x, max(to.min, -100), min(to.max, 100)).astype(x.dtype)

            def expect(x):
                if to == yl.u1:
                    return x != 0
                if to.bits < 8:
                    return x.astype(np.int64) & to.max
                if to == yl.bf16:
                    return x.astype(np.float32)
                return x.astype({yl.f16: "f2", yl.f32: "f4", yl.f64: "f8"}.get(to, None) or
                                f"{'i' if to.signed else 'u'}{to.bits // 8}")

            tol = 1e-2 if to == yl.bf16 else 1e-3 if to == yl.f16 else 0
            if tol and source.bits == 64 or tol and source.bits == 32:
                fits = (fits % 1000).astype(x.dtype)
            check(to, expect, fits, types=[source], out=to, tol=tol)


def test_float_casts_stop_at_the_limits():
    x = np.zeros(N * GROUPS, np.float32)
    x[:6] = [np.nan, np.inf, -np.inf, 1e10, -1e10, -3.7]
    want = np.zeros(N * GROUPS, np.int8)
    want[:6] = [0, 127, -128, 127, -128, -3]

    check(yl.i8, lambda _: want, x, types=[yl.f32], out=yl.i8)
    check(yl.u8, lambda _: np.array([0, 255, 0, 255, 0, 0] + [0] * (len(x) - 6)), x,
          types=[yl.f32], out=yl.u8)


def test_bitcast():
    x = data(yl.f32, 21)
    check(lambda x: yl.bitcast(x, yl.u32), lambda x: x.view(np.uint32), x,
          types=[yl.f32], out=yl.u32)
    check(lambda x: yl.bitcast(yl.bitcast(x, yl.i32), yl.f32), lambda x: x, x,
          types=[yl.f32], out=yl.f32)


def test_types_widen_on_their_own():
    a, b = data(yl.i16, 22), data(yl.i32, 23)
    check(lambda a, b: a + b, lambda a, b: a + b, a, b, types=[yl.i16, yl.i32], out=yl.i32)

    b = data(yl.f32, 24)
    check(lambda a, b: a + b, lambda a, b: a + b, a, b, types=[yl.i16, yl.f32], out=yl.f32)

    a = data(yl.u1, 25)
    check(lambda a, b: a + b, lambda a, b: a + b, a, b, types=[yl.u1, yl.f32], out=yl.f32)


def test_types_never_narrow_on_their_own():
    from util import DEVICES

    dev = DEVICES[0]

    def run(f, a, b, out):
        two[1](dev.zeros(N, a), dev.zeros(N, b), dev.zeros(N, out), f=f)

    with raises(TypeError, "test_ops.py", "u32 and i32 do not mix"):
        run(lambda a, b: a + b, yl.u32, yl.i32, yl.i32)
    with raises(TypeError, "i32 and f32 do not mix"):
        run(lambda a, b: a * b, yl.i32, yl.f32, yl.f32)
    with raises(TypeError, "i64 does not become i32", "yl.i32(x)"):
        run(lambda a, b: a + b, yl.i32, yl.i64, yl.i32)
    with raises(ValueError, "300 does not fit into u8"):
        run(lambda a, b: a + 300, yl.u8, yl.u8, yl.u8)
    with raises(ValueError, "0.5 is no integer"):
        run(lambda a, b: a * 0.5, yl.i32, yl.i32, yl.i32)
    with raises(TypeError, "/ works on floats"):
        run(lambda a, b: a / b, yl.i32, yl.i32, yl.i32)
    with raises(TypeError, "// and % work on integers"):
        run(lambda a, b: a // b, yl.f32, yl.f32, yl.f32)
    with raises(TypeError, "& works on integers"):
        run(lambda a, b: a & b, yl.f32, yl.f32, yl.f32)
    with raises(TypeError, "exp works on floats"):
        run(lambda a, b: yl.exp(a), yl.i32, yl.i32, yl.i32)
    with raises(TypeError, "popcnt works on integers"):
        run(lambda a, b: yl.popcount(a), yl.f32, yl.f32, yl.f32)
    with raises(ValueError, "no bit 32"):
        run(lambda a, b: a << 32, yl.i32, yl.i32, yl.i32)
    with raises(ValueError, "division by zero"):
        run(lambda a, b: a // 0, yl.i32, yl.i32, yl.i32)
    with raises(TypeError, "a condition is a u1"):
        run(lambda a, b: yl.select(a, a, b), yl.i32, yl.i32, yl.i32)
    with raises(TypeError, "different widths"):
        run(lambda a, b: yl.bitcast(a, yl.i64), yl.i32, yl.i32, yl.i32)
