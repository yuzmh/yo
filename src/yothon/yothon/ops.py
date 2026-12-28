"""Reductions, scans and sorting, for arrays and for the values of a kernel."""

import builtins
import functools
import math
import operator

from yothon import _core
from yothon._core import Array, in_kernel
from yothon.arr import (
    CODES,
    dtype,
    expand_dims,
    extend,
    find_axis,
    is_known,
    is_same,
    reduce,
    where,
    widen,
)
from yothon.fn import axes, bind, func, kernel, var

_maximum, _minimum = _core.max, _core.min


def _last(x, axis):
    """Return ``x`` as rows along ``axis``, and a function that undoes this."""
    if axis is None:
        x, axis = x.reshape(-1), 0
    axis = find_axis(x, axis)
    order = [i for i in range(x.ndim) if i != axis] + [axis]
    y = x.permute(order)
    back = sorted(range(x.ndim), key=order.__getitem__)
    return y.reshape(-1, y.shape[-1]), lambda z: z.reshape(
        *y.shape[:-1], z.shape[-1]
    ).permute(back)


def _plain(x, least):
    """Return numbers as the next type that processors have, with ``least`` bits or more."""
    kind = "f" if x.dtype.is_float else "i" if x.dtype.is_signed else "u"
    least = max(x.dtype.bits, 32 if x.dtype.name == "bf16" else least)
    return x.astype(kind + str(next(n for n in (8, 16, 32, 64, least) if n >= least)))


def _new(like, shape, dtype):
    """Return new memory, which is a variable in a kernel."""
    return var(shape, dtype) if in_kernel() else like.device.empty(shape, dtype)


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


@func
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


# Products and joins


@func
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


@func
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
    return concat([expand_dims(x, axis) for x in arrays], axis)


# Scans. Each round adds up blocks, and the next one scans what these give. This needs
# more additions than a loop, but all of them run at once.

_BLOCK = 16

# How a scan combines two values.
_COMBINE = {
    "add": operator.add,
    "mul": operator.mul,
    "min": _minimum,
    "max": _maximum,
}


@func
def _scan_blocks(op, x, carry):
    """Scan each block of the rows, after what comes before it."""
    n = x.shape[1]
    m, i, t = axes(*x.shape, _BLOCK)
    start = i // _BLOCK * _BLOCK
    nothing = {"add": 0, "mul": 1}.get(op, x[m, start])
    out = reduce(op, where(start + t <= i, x[m, _minimum(start + t, n - 1)], nothing), t)
    if carry is not None:
        before = carry[m, _maximum(i // _BLOCK - 1, 0)]
        both = _COMBINE[op](out, before)
        out = where(i >= _BLOCK, both, out)
    return bind(out, m, i)


@func
def _reduce_blocks(op, x):
    """Combine the elements of each block but the last one."""
    m, k, t = axes(x.shape[0], (x.shape[1] - 1) // _BLOCK, _BLOCK)
    return bind(reduce(op, x[m, k * _BLOCK + t], t), m, k)


def _scan(op, x):
    """Scan the rows with blocks."""
    if x.shape[1] <= _BLOCK:
        return _scan_blocks(op, x, None)
    return _scan_blocks(op, x, _scan(op, _reduce_blocks(op, x)))


def _scan_host(op, x, axis):
    """Scan an axis on a processor, which has code for numbers of 32 and 64 bits."""
    axis, rows = find_axis(x, axis), _plain(x, 32)
    rows = rows.reshape(-1, x.shape[axis], math.prod(x.shape[axis + 1 :]))
    return _core._scan(rows, CODES[op]).reshape(x.shape).astype(x.dtype)


def scan(op, x, axis=None):
    """Combine each element with all before it, with "add", "mul", "min" or "max"."""
    if op not in _COMBINE:
        raise ValueError(f"there is no scan with {op!r}")
    if op in ("add", "mul"):
        x = widen(x)
    if axis is None:
        x, axis = x.reshape(-1), 0
    if not in_kernel() and not x.device.is_gpu and x.dtype.bits <= 64:
        return _scan_host(op, x, axis)
    rows, back = _last(x, axis)
    return back(_scan(op, rows))


def cumprod(x, axis=None):
    """Return the products of all elements up to each one."""
    return scan("mul", x, axis)


def cumsum(x, axis=None):
    """Return the sums of all elements up to each one."""
    return scan("add", x, axis)


# Sorting. A processor has code for this. Otherwise, sorted blocks are merged in pairs.
# Each element looks in the other block of its pair for the number of those before it.


def _is_before(a, b, or_equal):
    """Return whether ``a`` comes before ``b``. NaN comes last."""
    out = (a < b) | (or_equal & (a == b))
    if a.dtype.is_float:
        out |= (a == a) & (b != b) | or_equal & (a != a) & (b != b)
    return out


@kernel
def _sort_blocks(rows, out, places, size):
    """Sort each block of the rows, where each element counts those before it."""
    r, i, t = axes(*rows.shape, size)
    n = rows.shape[1]
    other = i // size * size + t
    x = rows[r, i]
    before = _is_before(rows[r, _minimum(other, n - 1)], x, other < i) & (other < n)
    to = i // size * size + sum(before, t).astype("index")
    out[r, to] = x
    if places is not None:
        places[r, to] = i.astype("i32")


@kernel
def _merge(rows, out, places, out_places, size):
    """Merge pairs of blocks, where each element looks for its place by halves."""
    r, i = axes(*rows.shape)
    n = rows.shape[1]
    x = rows[r, i]
    i32 = i.astype("i32")
    is_right = (i32 & size) != 0
    other = (i32 ^ size) & -size
    before = i32 * 0
    for step in (*(size >> k for k in range(1, size.bit_length())), 1):
        at = other + before + step - 1
        y = rows[r, _minimum(at, n - 1).astype("index")]
        before += where((at < n) & _is_before(y, x, is_right), step, 0)
    to = ((i32 & -2 * size) + (i32 & size - 1) + before).astype("index")
    out[r, to] = x
    if places is not None:
        out_places[r, to] = places[r, i]


def _sort(x, want_places):
    """Return the sorted rows, or the positions that sort them."""
    old, on_host = x.dtype, not in_kernel() and not x.device.is_gpu and x.dtype.bits <= 64
    x = _plain(x, 16 if on_host or old.is_float else 8)
    if on_host:
        out = _core._sort(x, want_places)
        return out if want_places else out.astype(old)
    size, n = 32, x.shape[1]
    out = _new(x, x.shape, x.dtype), _new(x, x.shape, "i32") if want_places else None
    _sort_blocks(x, *out, size)
    if size < n:
        other = tuple(y if y is None else _new(x, x.shape, y.dtype) for y in out)
    while size < n:
        _merge(out[0], other[0], out[1], other[1], size)
        out, other = other, out
        size *= 2
    return out[1] if want_places else out[0].astype(old)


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
