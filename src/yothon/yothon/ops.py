"""Reductions, scans and sorting, for arrays and for the values of a kernel."""

import builtins
import functools
import math
import operator

from yothon import _core
from yothon._core import Array, Device
from yothon.arr import (
    dtype,
    extend,
    find_axis,
    is_known,
    is_same,
    reduce,
    where,
    widen,
)
from yothon.kern import axes, bind, jit, loop, var

_maximum, _minimum = _core.max, _core.min


def _last(x, axis):
    """Return ``x`` as rows along ``axis``, and a function that undoes this."""
    if axis is None:
        x, axis = x.reshape(-1), 0
    axis = find_axis(x, axis)
    order = [i for i in range(x.ndim) if i != axis] + [axis]
    y = x.transpose(order)
    back = sorted(range(x.ndim), key=order.__getitem__)
    return y.reshape(-1, y.shape[-1]), lambda z: z.reshape(
        *y.shape[:-1], z.shape[-1]
    ).transpose(back)


def _plain(x, least):
    """Return numbers as the next type that processors have, with ``least`` bits or more."""
    kind = "f" if x.dtype.is_float else "i" if x.dtype.is_signed else "u"
    least = max(x.dtype.bits, 32 if x.dtype.name == "bf16" else least)
    return x.astype(kind + str(next(n for n in (8, 16, 32, 64, least) if n >= least)))


# Reductions. The axes are the numbers of those of an array, or axes of a kernel.


def _axes(x, axes, axis):
    """Return the axes of a reduction as a tuple."""
    axes = axes or (axis if axis is not None else tuple(range(x.ndim)),)
    return axes[0] if isinstance(axes[0], tuple) else axes


def _reduction(op, doc, of=lambda x: x):
    """Return the function that combines what ``of`` gives with an operation."""

    def reduction(x, *axes, axis=None, keepdims=False):
        """Combine the elements, like the function that returned this."""
        return reduce(op, of(x), _axes(x, axes, axis), keepdims)

    reduction.__doc__ = doc
    return reduction


sum = _reduction("add", "Return the sum. Integers below 32 bits get this width.")
prod = _reduction("mul", "Return the product.")
any = _reduction("or", "Return whether an element is not 0.", lambda x: x != 0)
all = _reduction("and", "Return whether no element is 0.", lambda x: x != 0)


def _get_size(x, axes):
    """Return how many elements a reduction combines."""
    n = 1
    for i in axes:
        if not is_known(i):
            raise TypeError("for an axis of a kernel, divide the sum by its length")
        n = n * x.shape[i]
    return n


def mean(x, *axes, axis=None, keepdims=False):
    """Return the mean, as floats."""
    axes = _axes(x, axes, axis)
    return reduce("add", x, axes, keepdims) / _get_size(x, axes)


def std(x, *axes, axis=None, keepdims=False):
    """Return the standard deviation, as floats."""
    axes = _axes(x, axes, axis)
    d = x - mean(x, axis=axes, keepdims=True)
    return _core.sqrt(mean(d * d, axis=axes, keepdims=keepdims))


def norm(x, *axes, axis=None, keepdims=False):
    """Return the square root of the sum of the squares, as floats."""
    return _core.sqrt(reduce("add", x * x, _axes(x, axes, axis), keepdims))


def softmax(x, axis=-1):
    """Return positive numbers that add up to 1 along an axis, in the ratios of exp(x)."""
    y = _core.exp(x - reduce("max", x, axis, True))
    return y / reduce("add", y, axis, True)


@jit
def _find(op, x, axis, keepdims):
    """Return the first position of the least or the greatest element of an axis."""
    best = reduce(op, x, axis, True)
    same = x == best
    if x.dtype.is_float:
        same |= x != x
    n = x.shape[axis]
    i = _core._value(axes(n)[0], dtype("i32").code)
    i = bind(i)[(...,) + (None,) * (x.ndim - 1 - axis)]
    return reduce("min", where(same, i, n), axis, keepdims)


def _finder(op, doc):
    """Return the function that finds what an operation keeps."""

    def finder(x, axis=None, keepdims=False):
        """Find an element, like the function that returned this."""
        if axis is None:
            out = _find(op, x.reshape(-1), 0, False)
            return out.reshape((1,) * x.ndim) if keepdims else out
        return _find(op, x, find_axis(x, axis), keepdims)

    finder.__doc__ = doc
    return finder


argmin = _finder("min", "Return the position of the least element, as i32.")
argmax = _finder("max", "Return the position of the greatest element, as i32.")


# Elements at positions


@jit
def _take(x, places, axis):
    """Return the elements at positions along an axis."""
    at = list(axes(*places.shape))
    i, at[axis] = places[tuple(at)], at[axis]
    return bind(x[(*at[:axis], i, *at[axis + 1 :])], *at)


def take_along_axis(x, places, axis=-1):
    """Return the element at each position along an axis, such as those of ``argsort``."""
    return _take(x, places, find_axis(x, axis))


@jit
def _count(places, weights, n):
    """Add up the weights, or ones, for each position."""
    out = var(n, "i32" if weights is None else weights.dtype)
    out[...] = 0
    i = axes(places.shape[0])[0]
    out[places[i]] += 1 if weights is None else weights[i]
    return out


def bincount(places, n, weights=None):
    """Return how often each number below ``n`` occurs, or the sum of its weights."""
    if weights is not None:
        weights = weights.reshape(-1)
    return _count(places.reshape(-1), weights, n)


@jit
def _uniform(out, seed: dtype("u32")):
    """Store random numbers, which Philox computes from their positions."""
    i = axes(out.shape[0])[0]
    a, b = i.astype("u32"), dtype("u32")(0)
    for _ in range(10):
        a, b = _core.mulhi(a, 0xD256D193) ^ seed ^ b, a * 0xD256D193
        seed = seed + 0x9E3779B9
    out[i] = (a >> 8).astype("f32") * 2.0**-24


def _random(device, shape, seed=0):
    """Return random numbers from 0 to below 1. The same seed gives the same ones."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    out = device.empty(math.prod(shape))
    _uniform(out, seed)
    return out.reshape(shape)


# Products and joins


@jit
def einsum(formula, *xs):
    """Return the sum of products that a formula such as "ik,kj->ij" describes."""
    left, arrow, right = formula.replace(" ", "").partition("->")
    names = left.split(",")
    if not left.replace(",", "").isalpha() or right and not right.isalpha():
        raise ValueError(f"{formula!r} is no formula such as 'ik,kj->ij'")
    if len(names) != len(xs) or builtins.any(map(_differs, names, xs)):
        raise ValueError(f"{formula!r} does not fit to the axes of the arrays")
    if not arrow:
        letters = left.replace(",", "")
        right = "".join(c for c in sorted(letters) if letters.count(c) == 1)
    at = {}
    for name, x in zip(names, xs):
        for c, n in zip(name, x.shape):
            if at.setdefault(c, n) is not n and not is_same(at[c], n):
                raise ValueError(f"the axis {c!r} has different lengths")
    if len(set(right)) != len(right) or not set(right) <= set(at):
        raise ValueError(f"{right!r} does not name axes of the arrays once")
    at = {c: axes(n)[0] for c, n in at.items()}
    out = functools.reduce(
        operator.mul, (x[tuple(at[c] for c in name)] for name, x in zip(names, xs))
    )
    gone = [i for c, i in at.items() if c not in right]
    out = reduce("add", out, gone) if gone else out
    return bind(out, *(at[c] for c in right)) if right else out


def _differs(name, x):
    """Return whether an array has another number of axes than its letters."""
    return len(name) != x.ndim


@jit
def _concat(axis, *xs):
    """Join arrays of one type."""
    n = builtins.sum(x.shape[axis] for x in xs)
    out = var((*xs[0].shape[:axis], n, *xs[0].shape[axis + 1 :]), xs[0].dtype)
    n = 0
    for x in xs:
        out[(slice(None),) * axis + (slice(n, n + x.shape[axis]),)] = x
        n += x.shape[axis]
    return out


def concat(arrays, axis=0):
    """Return the arrays one after another along an axis."""
    xs = _core._operands(*arrays)
    if not xs:
        raise ValueError("there are no arrays to join")
    axis = find_axis(xs[0], axis)
    for x in xs:
        if x.ndim != xs[0].ndim or not builtins.all(
            i == axis or is_same(x.shape[i], xs[0].shape[i]) for i in range(x.ndim)
        ):
            raise ValueError("the arrays differ in more than the axis that joins them")
    return _concat(axis, *xs) if len(xs) > 1 else xs[0]


def stack(arrays, axis=0):
    """Return the arrays along a new axis."""
    xs = _core._operands(*arrays)
    if xs and not -xs[0].ndim - 1 <= axis <= xs[0].ndim:
        raise ValueError(f"an array with {xs[0].ndim} axes gets no axis {axis}")
    return concat(
        [x[(slice(None),) * (axis % (x.ndim + 1)) + (None,)] for x in xs], axis
    )


# Scans. Each round combines blocks, and the next one scans what these give. This needs
# more additions than a loop, but all blocks run at once.

# The elements of a block, which are in one line of the cache.
_BLOCK = 16

# How a scan combines two values.
_COMBINE = {
    "add": operator.add,
    "mul": operator.mul,
    "min": _minimum,
    "max": _maximum,
}


def _neutral(op, t):
    """Return the number of a type that changes nothing in a scan."""
    if op == "add":
        return -0.0 if t.is_float else 0
    if op == "mul":
        return 1
    if t.is_float:
        return math.inf if op == "min" else -math.inf
    bits = t.bits - t.is_signed
    return (1 << bits) - 1 if op == "min" else -(1 << bits) if t.is_signed else 0


def _block(op, x, r, at, rest):
    """Return an element of each row, or what changes nothing behind the last one."""
    n = x.shape[1]
    if n % _BLOCK == 0:
        return x[r, at, *rest]
    return where(at < n, x[r, _minimum(at, n - 1), *rest], _neutral(op, x.dtype))


@jit
def _reduce_blocks(op, x):
    """Combine the elements of each block."""
    r, k, t, *rest = axes(x.shape[0], -(-x.shape[1] // _BLOCK), _BLOCK, *x.shape[2:])
    return bind(reduce(op, _block(op, x, r, k * _BLOCK + t, rest), t), r, k, *rest)


@jit
def _scan_blocks(op, x, before, with_own):
    """Scan each block on top of what comes before it, with or without an element."""
    rows, n, *more = x.shape
    r, k, i, *rest, t = axes(rows, -(-n // _BLOCK), _BLOCK, *more, _BLOCK)
    known = t <= i if with_own else t < i
    out = _block(op, x, r, k * _BLOCK + t, rest)
    out = reduce(op, where(known, out, _neutral(op, x.dtype)), t)
    if before is not None:
        out = _COMBINE[op](before[r, k, *rest], out)
    return bind(out, r, k, i, *rest).reshape(rows, -1, *more)[:, :n]


def _scan(op, x, with_own=True):
    """Scan the rows with blocks."""
    before = None
    if x.shape[1] > _BLOCK:
        before = _scan(op, _reduce_blocks(op, x), False)
    return _scan_blocks(op, x, before, with_own)


@jit
def _scan_odd(op, x):
    """Scan rows whose last block is shorter, so that only this one takes longer."""
    rows, n, *more = x.shape
    blocks = n // _BLOCK
    n = blocks * _BLOCK
    sums = var((rows, blocks + 1, *more), x.dtype)
    sums[:, :blocks] = _reduce_blocks(op, x[:, :n])
    sums[:, blocks:] = _neutral(op, x.dtype)
    before = _scan(op, sums, False)
    out = var(x.shape, x.dtype)
    out[:, :n] = _scan_blocks(op, x[:, :n], before[:, :blocks], True)
    out[:, n:] = _scan_blocks(op, x[:, n:], before[:, blocks:], True)
    return out


def scan(op, x, axis=None):
    """Combine each element with all before it, with "add", "mul", "min" or "max"."""
    if op not in _COMBINE:
        raise ValueError(f"there is no scan with {op!r}")
    if op in ("add", "mul"):
        x = widen(x)
    if axis is None:
        x, axis = x.reshape(-1), 0
    axis, shape = find_axis(x, axis), x.shape
    n, rest = shape[axis], math.prod(shape[axis + 1 :])
    rows = x.reshape(math.prod(shape[:axis]), n, *(rest,) * (rest > 1))
    is_odd = n % _BLOCK and n > _BLOCK**2
    return (_scan_odd(op, rows) if is_odd else _scan(op, rows)).reshape(shape)


def cumprod(x, axis=None):
    """Return the products of all elements up to each one."""
    return scan("mul", x, axis)


def cumsum(x, axis=None):
    """Return the sums of all elements up to each one."""
    return scan("add", x, axis)


# Sorting. The numbers become integers without a sign in the same order. Each round sorts
# them by four bits, from the lowest on, and keeps the order of equal ones. Blocks have as
# many numbers as a word has bits, so that a word tells which of them have a bit.

_KEYS = 64
_FEW = 1 << 16


def _sign(key):
    """Return the highest bit of the integers of a key."""
    return key.dtype(1) << key.dtype.bits - 1


def _encode(x):
    """Return integers without a sign in the order of the numbers. NaN comes last."""
    key = x.bitcast(f"u{x.dtype.bits}")
    sign = _sign(key)
    if x.dtype.is_float:
        return where(x != x, ~key.dtype(0), where(key >= sign, ~key, key | sign))
    return key ^ sign if x.dtype.is_signed else key


def _decode(key, to):
    """Return the numbers of a type for what ``_encode`` returned."""
    sign = _sign(key)
    if to.is_float:
        key = where(key >= sign, key ^ sign, ~key)
    elif to.is_signed:
        key = key ^ sign
    return key.bitcast(to)


@jit
def _sort_rows(x, want_places):
    """Return the sorted rows, or the positions that sort them."""
    rows, n = x.shape
    blocks = -(-n // _KEYS)
    size = blocks * _KEYS
    r, i = axes(rows, n)
    key = _encode(x[r, i])
    if want_places and x.dtype.is_float:
        key = where(x[r, i] == 0, _sign(key), key)

    # Integers are often close to each other. Those from 0 on need less rounds, but on a
    # GPU, reading their number takes longer than all rounds of a few.
    least, rounds = var((), key.dtype), key.dtype.bits // 8
    is_short = isinstance(rows, int) and isinstance(n, int) and rows * n < _FEW
    if not x.dtype.is_float and rounds > 1 and not is_short:
        least[...] = reduce("min", key, (r, i))
        span, count = reduce("max", key, (r, i)) - least[...], var((), "i32")
        count[...] = builtins.sum((span >> 8 * k != 0).astype("i32") for k in range(rounds))
        key, rounds = key - least[...], count[...]
    else:
        least = None

    # What fills the last block comes after all others.
    old = var((rows, size), key.dtype), var((rows, size), "i32") if want_places else None
    new = tuple(y if y is None else var(y.shape, y.dtype) for y in old)
    old[0][...] = ~key.dtype(0)
    old[0][r, i] = key
    if want_places:
        r, i = axes(rows, size)
        old[1][r, i] = i.astype("i32")

    planes = var((rows, blocks, 4), "u64")
    counts = var((rows, 16 * blocks), "i32")

    def find(r, block, digit):
        """Return a word that tells which numbers of a block have a digit."""
        digit = digit.astype("u64")
        words = (planes[r, block, b] ^ ((digit >> b & 1) - 1) for b in range(4))
        return functools.reduce(operator.and_, words)

    def move(old, new, shift):
        """Sort by the four bits after ``shift``."""
        r, block, b, t = axes(rows, blocks, 4, _KEYS)
        bit = old[0][r, block * _KEYS + t] >> (shift + b.astype(key.dtype)) & 1
        planes[r, block, b] = reduce("or", bit.astype("u64") << t.astype("u64"), t)

        r, digit, block = axes(rows, 16, blocks)
        count = _core.popcount(find(r, block, digit))
        counts[r, digit * blocks + block] = count.astype("i32")
        ends = _scan("add", counts)

        # An element goes before those of its digit in later blocks, and later in its own.
        r, block, i = axes(rows, blocks, _KEYS)
        digit = old[0][r, block * _KEYS + i] >> shift & 15
        left = find(r, block, digit) >> i.astype("u64")
        end = ends[r, digit.astype("index") * blocks + block]
        to = (end - _core.popcount(left).astype("i32")).astype("index")
        for y, z in zip(old, new):
            if y is not None:
                z[r, to] = y[r, block * _KEYS + i]

    for n_round in loop(rounds):
        shift = n_round.astype(key.dtype) * 8
        move(old, new, shift)
        move(new, old, shift + 4)

    r, i = axes(rows, n)
    if want_places:
        return old[1][r, i]
    key = old[0][r, i]
    return _decode(key if least is None else key + least[...], x.dtype)


def _sort(x, want_places):
    """Return the sorted rows, or the positions that sort them."""
    out = _sort_rows(_plain(x, 16 if x.dtype.is_float else 8), want_places)
    return out if want_places else out.astype(x.dtype)


def sort(x, axis=-1, descending=False):
    """Return the elements in their order along ``axis``. NaN comes last."""
    rows, back = _last(x, axis)
    out = _sort(rows, False)
    return back(out[:, ::-1] if descending else out)


def argsort(x, axis=-1, descending=False):
    """Return the positions, as i32, that sort ``x``. Equal elements keep their order."""
    rows, back = _last(x, axis)
    if not descending:
        return back(_sort(rows, True))
    return back(rows.shape[1] - 1 - _sort(rows[:, ::-1], True)[:, ::-1])


extend(Device, {"random": _random})
extend(
    Array,
    {
        "min": _reduction("min", "Return the least element, or NaN if there is one."),
        "max": _reduction("max", "Return the greatest one, or NaN if there is one."),
        "reduce": lambda x, op, axis=None, keepdims=False: reduce(op, x, axis, keepdims),
        **{f.__name__: f for f in (mean, std, cumsum, cumprod, sort, argsort)},
        **{"argmin": argmin, "argmax": argmax, "sum": sum, "prod": prod, "any": any, "all": all},
    },
)
