"""Memory in kernels: bounds, masks, atomics, shared memory and threads."""

import numpy as np
from util import DEVICES, FLOATS, INTS, data, raises

import yothon as yo
import yothon.lang as yl


def test_boundary():
    @yl.kernel
    def neighbors(x: yl.ptr(), y: yl.ptr(), B: yl.const):
        i = yl.range(B)
        before = yl.load(x, i - 1, boundary=True)
        after = yl.load(x, i + 1, boundary=True, other=7)
        yl.store(y, i, before + after, boundary=True)

    for t in [yl.i32, yl.f32, yl.u8, yl.u4]:
        for n in [1, 63, 64, 65, 100, 128]:
            x = data(t, n, max(n, 8))[:n] % 50
            wide = np.concatenate([[0], x, [7]]).astype(np.float64)
            want = wide[:-2] + wide[2:]
            want = want % (t.max + 1) if t in (yl.u4, yl.u8) else want

            for dev in DEVICES:
                y = dev.empty(n, t)
                neighbors[2](dev.array(x, dtype=t), y, B=64)
                np.testing.assert_allclose(y.numpy(), want, rtol=1e-6)

    assert neighbors.variants[0].versioned


def test_boundary_of_vectors_and_scalars():
    @yl.kernel
    def shifted(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        g = yl.group_id()
        yl.store(y, g * 8, yl.load(x, g * 8 - 3, lanes=8, boundary=True, other=-1), boundary=True)
        yl.store(y, g + 1000, 5, boundary=True)

    x = np.arange(20, dtype=np.int32)
    for dev in DEVICES:
        y = dev.zeros(20, yl.i32)
        shifted[3](dev.array(x), y)
        assert y.tolist() == [-1, -1, -1, *range(17)]


def test_wide_indices():
    @yl.kernel
    def wide(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), at: yl.i64):
        i = yl.range(4)
        yl.store(y, i, yl.load(x, i + at, boundary=True, other=9))

    for dev in DEVICES:
        y = dev.empty(4, yl.i32)
        wide[1](dev.array([1, 2, 3, 4]), y, 2)
        assert y.tolist() == [3, 4, 9, 9]
        wide[1](dev.array([1, 2, 3, 4]), y, 1 << 40)
        assert y.tolist() == [9, 9, 9, 9]
    assert "x.size: i64" in wide.variants[0].yl


def test_masks():
    @yl.kernel
    def even(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.range(16)
        v = yl.load(x, i, where=i % 4 != 0, other=-1)
        yl.store(y, i, v, where=i % 2 == 0)

    for dev in DEVICES:
        y = dev.full(16, 50)
        even[1](dev.array(list(range(16))), y)
        assert y.tolist() == [50 if k % 2 else k if k % 4 else -1 for k in range(16)]


def test_size():
    @yl.kernel
    def backwards(x: yl.ptr(), y: yl.ptr()):
        i = yl.range(16)
        yl.store(y, x.size - 1 - i, x[i])

    for dev in DEVICES:
        y = dev.empty(16, yl.i32)
        backwards[1](dev.array(list(range(16))), y)
        assert y.tolist() == list(range(15, -1, -1))


def test_the_reference_device_finds_mistakes():
    if DEVICES[0].name != "ref":
        return

    @yl.kernel
    def beyond(y: yl.ptr(yl.i32)):
        i = yl.range(16)
        y[i + 1] = i

    for dev in DEVICES:
        with raises(yo.Error, "beyond", "test_mem.py", "out of bounds"):
            beyond[1](dev.zeros(16, yl.i32))


def test_atomics():
    @yl.kernel
    def histogram(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        yl.atomic_add(y, x[yl.range(64)], 1)

    x = data(yl.u8, 1, 256).astype(np.int32) % 10
    for dev in DEVICES:
        y = dev.zeros(10, yl.i32)
        histogram[4](dev.array(x), y)
        assert y.tolist() == np.bincount(x, minlength=10).tolist()

    cases = [
        (yl.atomic_add, lambda a, b: a + b),
        (yl.atomic_min, min),
        (yl.atomic_max, max),
        (yl.atomic_and, lambda a, b: a & b),
        (yl.atomic_or, lambda a, b: a | b),
        (yl.atomic_xor, lambda a, b: a ^ b),
        (yl.atomic_exchange, lambda a, b: b),
    ]

    @yl.kernel
    def change(y: yl.ptr(), old: yl.ptr(), F: yl.const, V: yl.const):
        i = yl.group_id()
        old[i] = F(y, i, V)

    for t in [yl.i32, yl.u32, yl.i64, yl.u64]:
        for f, expect in cases:
            for dev in DEVICES:
                y, old = dev.array([1, 6, 12], dtype=t), dev.empty(3, t)
                change[3](y, old, F=f, V=10)
                assert old.tolist() == [1, 6, 12]
                assert y.tolist() == [expect(v, 10) for v in [1, 6, 12]]


def test_compare_and_swap():
    @yl.kernel
    def swap(y: yl.ptr(yl.u32)):
        yl.atomic_cas(y, yl.group_id(), 5, 9)

    for dev in DEVICES:
        y = dev.array([4, 5, 6], dtype=yl.u32)
        swap[3](y)
        assert y.tolist() == [4, 9, 6]


def test_local_memory():
    @yl.kernel
    def reverse(x: yl.ptr(), y: yl.ptr()):
        i = yl.range(16)
        lane = yl.iota(16)
        for memory in (yl.shared(x.dtype, 16), yl.private(x.dtype, 16)):
            memory[15 - lane] = x[i]
            yl.barrier()
            y[i] = memory[lane]

    for t in [*INTS, *FLOATS, yl.bf16]:
        x = data(t, 2, 32)
        for dev in DEVICES:
            y = dev.empty(32, t)
            reverse[2](dev.array(x, dtype=t), y)
            np.testing.assert_array_equal(y.numpy(), x.reshape(2, 16)[:, ::-1].reshape(-1))


def test_one_thread_is_a_group_of_its_own():
    @yl.kernel
    def threads(y: yl.ptr(yl.i32), T: yl.const):
        yl.group(threads=T)
        i = yl.thread_range()
        yl.barrier()
        y[i] = yl.sub_reduce(i) + yl.sub_scan(1) + yl.thread_id() + yl.sub_id()

    for dev in DEVICES:
        y = dev.empty(5, yl.i32)
        threads[5](y, T=1)
        assert y.tolist() == [1, 2, 3, 4, 5]


def test_threads():
    """Compiles for a group of threads, and runs it where the device has them."""

    @yl.kernel
    def rotate(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), T: yl.const):
        yl.group(threads=T)
        t = yl.thread_id()
        box = yl.shared(yl.i32, T)
        box[t] = x[yl.thread_range()]
        yl.barrier()
        y[yl.thread_range()] = box[(t + 1) % T]

    for dev in DEVICES:
        x, y = dev.array(list(range(32))), dev.empty(32, yl.i32)
        if dev.max_threads < 16:
            with raises(yo.Error, "at most 1 threads, not 16"):
                rotate[2](x, y, T=16)
        else:
            rotate[2](x, y, T=16)
            assert y.tolist() == [16 * g + (t + 1) % 16 for g in range(2) for t in range(16)]


def test_negative_indices():
    """An array that starts inside of another one has elements on both sides."""

    @yl.kernel
    def one(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32)):
        i = yl.group_id(0)
        y[i] = x[i - 10]

    @yl.kernel
    def tile(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), B: yl.const):
        i = yl.range(B)
        y[i] = x[i - 10]

    want = np.arange(74, dtype=np.int32)

    for dev in DEVICES:
        # The interpreter allows only what an array has itself.
        if dev.name == "ref":
            continue

        x, y, z = dev.array(want), dev.empty(64, yl.i32), dev.empty(64, yl.i32)
        one[64](x[10:], y)
        tile[4](x[10:], z, B=16)

        assert (y.numpy() == want[:64]).all()
        assert (z.numpy() == want[:64]).all()


def test_subgroups():
    @yl.kernel
    def sums(y: yl.ptr(yl.i32)):
        yl.group(threads=64, subgroup=32)
        t = yl.thread_id()
        y[t] = yl.sub_reduce(1)
        y[64 + t] = yl.sub_scan(1) + yl.sub_id() * 32
        y[128 + t] = yl.sub_reduce(t, "max")

    dev = DEVICES[0]
    if dev.max_threads < 64:
        return

    y = dev.empty(192, yl.i32)

    # The software driver only has subgroups of 8 threads.
    if "llvmpipe" in dev.description:
        with raises(RuntimeError, "subgroups of 32 threads"):
            sums[1](y)
        return

    sums[1](y)
    size, steps, last = y.numpy().reshape(3, 64)
    assert (size == 32).all()
    # A scan includes its own thread.
    assert steps.tolist() == list(range(1, 65))
    assert sorted(set(last.tolist())) == [31, 63]


def test_errors_of_memory():
    dev = DEVICES[0]
    y = dev.zeros(8, yl.i32)

    @yl.kernel
    def store(y: yl.ptr(), f: yl.const):
        f(y)

    def put(y, i, v):
        y[i] = v

    with raises(TypeError, "i64 does not become i32"):
        store[1](y, f=lambda y: put(y, 0, yl.i64(1)))
    with raises(TypeError, "an index is an integer, not f32"):
        store[1](y, f=lambda y: y[1.5])
    with raises(ValueError, "the index -1 is negative"):
        store[1](y, f=lambda y: y[-1])
    with raises(ValueError, "the value is a tile of shape [8]", "a scalar"):
        store[1](y, f=lambda y: put(y, 0, yl.iota(8)))
    with raises(ValueError, "no use without boundary=True"):
        store[1](y, f=lambda y: yl.load(y, 0, other=1))
    with raises(TypeError, "atomics work on elements of 32 and 64 bits"):
        store[1](dev.zeros(8, yl.u8), f=lambda y: yl.atomic_add(y, 0, 1))
    with raises(TypeError, "neither a traced value nor a number"):
        store[1](y, f=lambda y: put(y, 0, "one"))
    with raises(ValueError, "tiles belong to the whole group"):
        store[1](y, f=lambda y: (yl.group(8), yl.range(8)))
    with raises(ValueError, "yl.group comes first"):
        store[1](y, f=lambda y: (yl.group_id(), yl.group(8)))
    with raises(TypeError, "needs a scalar index"):
        store[1](y, f=lambda y: yl.load(y, yl.iota(4), lanes=4))
    with raises(RuntimeError, "only while a kernel is compiled"):
        yl.range(4)


def test_threads_read_what_others_wrote():
    """Compiles for a group of threads, and runs it where the device has them."""

    @yl.kernel
    def swap(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), T: yl.const):
        yl.group(threads=T)
        t, first = yl.thread_id(), yl.group_id(0) * T
        x[first + t] = 100 + t
        yl.barrier()
        y[first + t] = x[first + (t + 1) % T]

    for dev in DEVICES:
        T = min(dev.max_threads, 64)
        x, y = dev.zeros(3 * T, yl.i32), dev.empty(3 * T, yl.i32)
        swap[3](x, y, T=T)
        assert y.tolist() == [100 + (t + 1) % T for t in range(T)] * 3


def test_more_values_than_registers():
    """All values are in use at once, so that a device has to move some to memory."""
    count, points = 400, 40

    @yl.kernel
    def mix(x: yl.ptr(yl.u32), y: yl.ptr(yl.u32)):
        i = yl.group_id(0)
        v = [x[i * count + k] for k in range(count)]
        a, b = yl.u32(1), yl.u32(1)
        for k in range(count):
            a = a * 31 + v[k]
            b = b * 31 + v[count - 1 - k]
        y[i] = a ^ b

    x = data(yl.u32, 3, count * points)
    rows = [[int(n) for n in row] for row in x.reshape(points, count)]
    want = []
    for row in rows:
        a = b = 1
        for one, other in zip(row, reversed(row)):
            a, b = (a * 31 + one) % 2**32, (b * 31 + other) % 2**32
        want.append(a ^ b)

    for dev in DEVICES:
        y = dev.empty(points, yl.u32)
        mix[points](dev.array(x, dtype=yl.u32), y)
        assert y.tolist() == want
