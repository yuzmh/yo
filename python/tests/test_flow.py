"""Loops and conditions, unrolled or as part of the kernel."""

import functools

import numpy as np
from util import DEVICES, raises

import yothon.lang as yl


def run(kernel, n=16, dtype=yl.i32, inputs=None, **named):
    """Runs a kernel `(x, y, ...)` with one group for each element, on every device."""
    x = np.arange(n) - 3 if inputs is None else np.asarray(inputs)
    results = []

    for dev in DEVICES:
        y = dev.zeros(len(x), dtype)
        kernel[len(x)](dev.array(x.astype(np.int32)), y, **named)
        results.append(y.tolist())

    assert results[0] == results[1]
    return x.tolist(), results[0]


def test_range_unrolls():
    @yl.kernel
    def power(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), N: yl.const):
        i = yl.group_id()
        v = 1
        for _ in range(N):
            v = v * x[i]
        y[i] = v

    x, y = run(power, N=3)
    assert y == [v**3 for v in x]
    assert "loop" not in power.variants[0].yl


def test_loop():
    @yl.kernel
    def total(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        s = 0
        last = -1
        for k in yl.loop(2, i, 3):
            t = k * 2
            s += t
            last = k
        y[i] = s + last

    x, y = run(total)
    assert y == [sum(2 * k for k in range(2, i, 3)) + max([-1, *range(2, i, 3)]) for i in range(16)]
    assert "loop" in total.variants[0].yl


def test_nested_loops_with_conditions():
    @yl.kernel
    def primes(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        count = 0
        for n in yl.loop(2, i + 1):
            prime = True
            for d in yl.loop(2, n):
                if n % d == 0:
                    prime = False
            if prime:
                count += 1
        y[i] = count

    _, y = run(primes, 30)
    known = [n for n in range(2, 30) if all(n % d for d in range(2, n))]
    assert y == [sum(p <= i for p in known) for i in range(30)]


def test_while():
    @yl.kernel
    def collatz(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        v = x[i]
        steps = 0
        while v > 1:
            if v % 2 == 0:
                v = v // 2
            else:
                v = 3 * v + 1
            steps += 1
        y[i] = steps

    def steps(v):
        n = 0
        while v > 1:
            v = v // 2 if v % 2 == 0 else 3 * v + 1
            n += 1
        return n

    x, y = run(collatz, 40)
    assert y == [steps(v) for v in x]


def test_a_python_while_becomes_one_of_the_kernel():
    @yl.kernel
    def grow(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        k = 1
        while k < 100:
            k = k + yl.max(x[i], 1)
        y[i] = k

    def expect(v):
        k = 1
        while k < 100:
            k += max(v, 1)
        return k

    x, y = run(grow)
    assert y == [expect(v) for v in x]


def test_if_assigns_on_both_sides():
    @yl.kernel
    def sign(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        if x[i] > 0:
            s = 1
        elif x[i] < 0:
            s = -1
        else:
            s = x[i]
        y[i] = s

    x, y = run(sign)
    assert y == [int(np.sign(v)) for v in x]


def test_operators_that_python_decides():
    @yl.kernel
    def window(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), LOW: yl.const):
        i = yl.group_id()
        v = x[i]
        inside = LOW <= v < 5 and v != 2 or v == 9
        y[i] = (10 if inside else 20) if not v == 4 else 30

    x, y = run(window, LOW=0)
    assert y == [
        30 if v == 4 else 10 if (0 <= v < 5 and v != 2) or v == 9 else 20 for v in x
    ]


def test_and_does_not_compute_what_it_need_not():
    @yl.kernel
    def guarded(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        k = i * 4
        # The device "ref" stops at a load out of bounds.
        if k < x.size and x[k] > 0:
            y[i] = x[k]

    x, y = run(guarded)
    assert y == [max(x[4 * i], 0) if 4 * i < 16 else 0 for i in range(16)]


def test_closures_defaults_and_helpers():
    offset = 5

    def clamp(v):
        return yl.min(v, 7)

    @yl.func
    def half(v):
        if v % 2 == 0:
            out = v // 2
        else:
            out = v
        return out

    @yl.kernel
    def mixed(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), STEP: yl.const = 2):
        i = yl.group_id()
        s = offset
        for k in yl.loop(3):
            s = s + clamp(k * STEP) + half(x[i])
        y[i] = s

    x, y = run(mixed)
    assert y == [5 + 6 + 3 * (v // 2 if v % 2 == 0 else v) for v in x]

    offset = 6
    mixed.clear()
    _, y = run(mixed)
    assert y[3] == 6 + 6 + 3 * 0


def test_kernels_inline_kernels():
    @yl.kernel
    def square(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), K: yl.const):
        i = yl.group_id()
        if x[i] > 0:
            y[i] = x[i] * x[i] * K

    @yl.kernel
    def outer(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        square(x, y, K=3)

    x, y = run(outer)
    assert y == [3 * v * v if v > 0 else 0 for v in x]


def test_loops_carry_types_and_tiles():
    @yl.kernel
    def carried(x: yl.ptr(yl.i32), y: yl.ptr(yl.f32)):
        i = yl.range(8)
        s = 0
        f = 1.0
        for k in yl.loop(4):
            s = s + i * k
            f = f * 0.5
        y[i] = yl.f32(s) + f

    for dev in DEVICES:
        y = dev.empty(16)
        carried[2](dev.zeros(1, yl.i32), y)
        assert y.tolist() == [6 * k + 0.0625 for k in range(16)]


def test_a_failed_trial_leaves_nothing():
    @yl.kernel
    def once(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        s = 0
        for k in yl.loop(3):
            y[i] = y[i] + 1
            s = s + yl.i64(k)
        yl.atomic_add(y, i, yl.i32(s))

    _, y = run(once)
    assert y == [6] * 16
    assert once.variants[0].yl.count("store") == 1


def test_errors_of_control_flow():
    dev = DEVICES[0]
    x, y = dev.zeros(4, yl.i32), dev.zeros(4, yl.i32)

    @yl.kernel
    def returns(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        if x[0] > 0:
            return
        y[0] = 1

    with raises(TypeError, "test_flow.py", "no truth value", "`return`"):
        returns[1](x, y)
    line = returns.__wrapped__.__code__.co_firstlineno + 2
    with raises(TypeError, f"test_flow.py:{line}"):
        returns[1](x, y)

    @yl.kernel
    def breaks(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        for k in yl.loop(4):
            if k == 2:
                break

    with raises(TypeError, "yl.loop works in a `for`", "`break`"):
        breaks[1](x, y)

    @yl.kernel
    def tiled(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        if yl.range(4) > 2:
            y[0] = 1

    with raises(TypeError, "a condition is one Boolean", "yl.select"):
        tiled[1](x, y)

    @yl.kernel
    def half(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        if x[0] > 0:
            v = 1
        y[0] = v

    with raises(ValueError, "`v` has no value", "only one side"):
        half[1](x, y)

    @yl.kernel
    def changes(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        s = x[0]
        for k in yl.loop(4):
            s = s * yl.f32(0.5)
        y[0] = 1

    with raises(TypeError, "i32 and f32 do not mix"):
        changes[1](x, y)

    @yl.kernel
    def leaks(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        seen = []
        for k in yl.loop(4):
            seen.append(k * 2)
        y[0] = seen[0]

    with raises(ValueError, "from inside of a loop"):
        leaks[1](x, y)

    def helper(v):
        if v > 0:
            return v
        return -v

    @yl.kernel
    def calls(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        y[0] = helper(x[0])

    line = helper.__code__.co_firstlineno + 1
    with raises(TypeError, "@yl.func", f"test_flow.py:{line}"):
        calls[1](x, y)


def test_a_block_that_fails_ends():
    @yl.kernel
    def caught(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()

        try:
            if x[i] > 0:
                raise KeyError
        except KeyError:
            pass

        try:
            for k in yl.loop(3):
                y[i] = k + 0.5
        except TypeError:
            pass

        y[i] = 7

    assert run(caught, 4)[1] == [7] * 4


def test_only_a_loop_takes_its_break():
    @yl.kernel
    def nested(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        n = 0

        for _ in range(3):
            for _ in range(2):
                n += 1
            else:
                break

        if x[i] > 0:
            n = n + x[i]
        y[i] = n

    x, y = run(nested)
    assert y == [2 + max(v, 0) for v in x]


def test_all_ways_to_assign():
    @yl.kernel
    def assigns(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), M: yl.const):
        v = x[yl.group_id()]
        last = 0

        if M:
            match M:
                case (first, *rest, {"a": 3, **more}):
                    pass
            _ = [last := k for k in range(4)]

        if v > 0:
            v = v + first + len(rest) + len(more) + last
        y[yl.group_id()] = v

    class Hashed(dict):
        def __hash__(self):
            return 0

    x, y = run(assigns, M=(10, 20, 30, Hashed(a=3, b=4)))
    assert y == [v + 10 + 2 + 1 + 3 if v > 0 else v for v in x]


def test_what_a_test_assigns_is_not_lost():
    @yl.kernel
    def walrus(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        v = x[yl.group_id()]
        last = v

        while (last := v - 1) > 0:
            v = last
        y[yl.group_id()] = v

    with raises(TypeError, "no truth value", ":="):
        run(walrus)


def test_blocks_with_del():
    @yl.kernel
    def deletes(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), M: yl.const):
        v = x[yl.group_id()]
        if M:
            t = v + 1
            v = t * 2
            del t

        if v > 0:
            v = v + 1
        y[yl.group_id()] = v

    x, y = run(deletes, M=True)
    assert y == [2 * v + 3 if v + 1 > 0 else 2 * v + 2 for v in x]


def test_chains_stop_at_the_first_that_fails():
    @yl.kernel
    def chain(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), M: yl.const):
        v = x[yl.group_id()]
        n = 1 if 0 < M < 8 // M < 5 else 0
        y[yl.group_id()] = n + 2 if 0 <= v < 5 <= v + 3 else n

    for m, n in ((0, 0), (2, 1), (1, 0)):
        x, y = run(chain, M=m)
        assert y == [n + 2 if v in (2, 3, 4) else n for v in x]


def test_classes_in_kernels():
    @yl.kernel
    def grouped(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        class Two:
            a = 1
            b = 2 if a else 3

        v = x[yl.group_id()]
        if v > 0:
            v = v * Two.b
        y[yl.group_id()] = v

    x, y = run(grouped)
    assert y == [2 * v if v > 0 else v for v in x]


class Adder:
    __count = 3

    @yl.func
    def add(self, v, n: "int" = 1):
        """Adds."""
        text = """a
            b"""
        if v > 0:
            v = v + self.__count + len(text) + n
        return v


def test_helpers_are_the_same_functions():
    @yl.kernel
    def private(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        y[i] = Adder().add(x[i])

    x, y = run(private)
    assert y == [v + 3 + 15 + 1 if v > 0 else v for v in x]
    assert Adder.add.__doc__ == "Adds." and Adder.add.__annotations__ == {"n": "int"}

    def twice(f):
        @functools.wraps(f)
        def call(x):
            return f(x) * 2 if x.dtype == yl.i32 else x

        return call

    @yl.func
    @twice
    def one(x):
        return x + 1

    @yl.kernel
    def wrapped(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id()
        y[i] = one(x[i])

    x, y = run(wrapped)
    assert y == [2 * (v + 1) for v in x]
