"""Functions that consist of others.

Most only write down a formula, so they work on arrays and on the values of a kernel.
"""

import math
import os
from types import GenericAlias
from typing import TypeVar

from yothon import _core
from yothon._core import Array, Device, bind, exp, func, kernel, log, loop, sqrt, where


def _all(axis):
    """Return a key that takes all of the axes before ``axis``."""
    return (slice(None),) * axis


def _last(x, axis):
    """Return ``x`` as rows along ``axis``, and a function that undoes this."""
    if axis is None:
        x, axis = x.reshape(-1), 0
    order = [i for i in range(x.ndim) if i != axis % x.ndim] + [axis % x.ndim]
    y = x.permute(*order)
    back = sorted(range(x.ndim), key=order.__getitem__)
    return y.reshape(-1, y.shape[-1]), lambda z: z.reshape(
        *y.shape[:-1], z.shape[-1]
    ).permute(*back)


# Reductions. The axes are the numbers of those of an array, or axes of a kernel.


def _axes(x, axes, axis):
    """Return the axes of a reduction as a tuple."""
    axes = axes or ((axis,) if axis is not None else tuple(range(x.ndim)))
    return axes[0] if isinstance(axes[0], tuple) else axes


def reduce(op, x, *axes, axis=None, keepdims=False):
    """Combine ``x`` with "add", "mul", "min", "max", "and", "or" or "xor"."""
    if not axes and axis is None:
        return x.reduce(op, None, keepdims)
    return x.reduce(op, _axes(x, axes, axis), keepdims)


def _reduction(op, doc, of=lambda x: x):
    def reduction(x, *axes, axis=None, keepdims=False):
        return reduce(op, of(x), *axes, axis=axis, keepdims=keepdims)

    reduction.__doc__ = doc
    return reduction


sum = _reduction("add", "Return the sum. Integers below 32 bits get this width.")
prod = _reduction("mul", "Return the product.")
any = _reduction("or", "Return whether an element is not 0.", lambda x: x != 0)
all = _reduction("and", "Return whether no element is 0.", lambda x: x != 0)


def _count(x, axes):
    """Return how many elements a reduction combines."""
    n = 1
    for i in axes:
        if not isinstance(i, int):
            raise TypeError("for an axis of a kernel, divide the sum by its length")
        n = n * x.shape[i]
    return n


def mean(x, *axes, axis=None, keepdims=False):
    """Return the mean, as floats."""
    axes = _axes(x, axes, axis)
    return x.reduce("add", axes, keepdims) / _count(x, axes)


def variance(x, *axes, axis=None, keepdims=False, ddof=0):
    """Return the mean of the squared distance to the mean."""
    axes = _axes(x, axes, axis)
    d = x - mean(x, axes, keepdims=True)
    return (d * d).reduce("add", axes, keepdims) / (_count(x, axes) - ddof)


def std(x, *axes, axis=None, keepdims=False, ddof=0):
    """Return the standard deviation."""
    return sqrt(variance(x, *axes, axis=axis, keepdims=keepdims, ddof=ddof))


def norm(x, *axes, axis=None, keepdims=False):
    """Return the square root of the sum of the squares."""
    return sqrt(reduce("add", x * x, *axes, axis=axis, keepdims=keepdims))


def dot(x, y):
    """Return the sum of the products of all elements."""
    return (x * y).reduce("add")


def logsumexp(x, *axes, axis=None, keepdims=False):
    """Return log(sum(exp(x))) without large numbers in between."""
    axes = _axes(x, axes, axis)
    top = x.reduce("max", axes, True)
    out = log(exp(x - top).reduce("add", axes, True)) + top
    return out if keepdims else out.reduce("max", axes)


def _find(op, x, axis, keepdims):
    if axis is None:
        x, axis = x.reshape(-1), 0
    n = x.shape[axis]
    line = [1] * x.ndim
    line[axis] = n
    place = _core._count(n, x).astype("i32").reshape(line)
    found = (x == x.reduce(op, axis, True)) | (x != x)
    return where(found, place, 0x7FFFFFFF).reduce("min", axis, keepdims)


def argmin(x, axis=None, keepdims=False):
    """Return the first position of the least element, or of NaN, as i32."""
    return _find("min", x, axis, keepdims)


def argmax(x, axis=None, keepdims=False):
    """Return the first position of the greatest element, or of NaN, as i32."""
    return _find("max", x, axis, keepdims)


@func
def _einsum(inputs, output, *arrays):
    axes = {}
    for names, x in zip(inputs, arrays):
        if len(names) != x.ndim:
            raise ValueError(f"'{names}' names {len(names)} axes of {x.ndim}")
        for name, n in zip(names, x.shape):
            if name not in axes:
                axes[name] = _core.axis(n), n
            elif isinstance(n, int) and n != axes[name][1]:
                raise ValueError(f"the axis '{name}' has different lengths")
    out = None
    for names, x in zip(inputs, arrays):
        element = x[tuple(axes[name][0] for name in names)]
        out = element if out is None else out * element
    rest = tuple(axis for name, (axis, _) in axes.items() if name not in output)
    if rest:
        out = out.reduce("add", rest)
    return bind(out, *(axes[name][0] for name in output)) if output else out


def einsum(formula, *arrays):
    """Multiply arrays and add up some axes, as "ij,jk->ik" says."""
    left, arrow, output = formula.replace(" ", "").partition("->")
    inputs = tuple(left.split(","))
    if len(inputs) != len(arrays):
        raise ValueError(f"'{formula}' is not for {len(arrays)} arrays")
    if not arrow:
        output = "".join(c for c in sorted(set(left) - {","}) if left.count(c) == 1)
    return _einsum(inputs, output, *arrays)


# Scans. Each round adds up blocks, and the next one scans what these give. This needs
# more additions than a loop, but all of them run at once.

_BLOCK = 16


@func
def _scan_blocks(op, x, carry):
    m, k, j, t = _core.axes(*x.shape, x.shape[2])
    out = where(t <= j, x[m, k, t], _NEUTRAL.get(op, x[m, k, 0])).reduce(op, t)
    if carry is not None:
        before = where(k > 0, carry[m, _core.max(k - 1, 0)], _NEUTRAL.get(op, out))
        out = _COMBINE[op](out, before)
    return bind(out, m, k, j)


_NEUTRAL = {"add": 0, "mul": 1}
_COMBINE = {
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "min": _core.min,
    "max": _core.max,
}


def _scan(op, x):
    m, n = x.shape
    if n <= _BLOCK:
        return _scan_blocks(op, x.reshape(m, 1, n), None).reshape(m, n)
    k = -(-n // _BLOCK)
    if n % _BLOCK:
        x = pad(x, ((0, 0), (0, k * _BLOCK - n)))
    x = x.reshape(m, k, _BLOCK)
    out = _scan_blocks(op, x, _scan(op, x.reduce(op, -1)))
    return out.reshape(m, k * _BLOCK)[:, :n]


def scan(op, x, axis=None):
    """Combine each element with all before it, with "add", "mul", "min" or "max"."""
    if op not in _COMBINE:
        raise ValueError(f"there is no scan with {op!r}")
    if op in _NEUTRAL and not x.dtype.is_float and x.dtype.bits < 32:
        x = x.astype("i32" if x.dtype.is_signed or x.dtype.bits == 1 else "u32")
    if axis is None:
        x, axis = x.reshape(-1), 0
    if not _core.in_kernel() and not x.device.info["is_gpu"]:
        axis %= x.ndim
        size = math.prod(x.shape[axis + 1 :])
        out = _core.scan(x.reshape(-1, x.shape[axis], size), op)
        if out is not None:
            return out.reshape(x.shape)
    rows, back = _last(x, axis)
    return back(_scan(op, rows))


def cumsum(x, axis=None):
    """Return the sums of all elements up to each one."""
    return scan("add", x, axis)


def cumprod(x, axis=None):
    """Return the products of all elements up to each one."""
    return scan("mul", x, axis)


# Sorting. A processor sorts by digits. For a GPU there is a network, in which each round
# compares pairs of elements that no other pair has.


@kernel
def _sort_network(rows, places, masks):
    r, i = _core.axes(*rows.shape)
    n = rows.shape[1]
    table = _core.constant(masks)
    for t in loop(len(masks)):
        other = (i.astype("i32") ^ table[t]).astype("index")
        j = _core.min(other, n - 1)
        a, b = rows[r, i], rows[r, j]
        if places is None:
            new = where(i < other, _core.min(a, b), _core.max(a, b))
            rows[r, i] = where(other < n, new, a)
        else:
            p, q = places[r, i], places[r, j]
            is_first = (a < b) | ((a == b) & (p < q))
            keeps = (is_first == (i < other)) | (other >= n)
            rows[r, i] = where(keeps, a, b)
            places[r, i] = where(keeps, p, q)


def _get_masks(n):
    masks = []
    for step in range((n - 1).bit_length()):
        masks.append((2 << step) - 1)
        masks += [1 << i for i in reversed(range(step))]
    return tuple(masks)


def _keys(x):
    """Return integers in the order of the elements, and a function that undoes this."""
    if not x.dtype.is_float:
        return x, lambda y: y
    old, bits = x.dtype, x.dtype.bits

    def flip(y):
        return where(y < 0, y ^ ((1 << (bits - 1)) - 1), y)

    return flip(x.bitcast(f"i{bits}")), lambda y: flip(y).bitcast(old)


def _sort(x, want_places):
    old = x.dtype
    if old.bits < 8:
        x = x.astype("i8" if old.is_signed and old.bits > 1 else "u8")
    if not _core.in_kernel() and not x.device.info["is_gpu"]:
        out = _core.sort(x, want_places)
    else:
        keys, back = _keys(x)
        data, places = _new(x, x.shape, keys.dtype), None
        data[...] = keys
        if want_places:
            places = _new(x, x.shape, "i32")
            places[...] = _core._count(x.shape[1], x).astype("i32")
        masks = _get_masks(x.shape[1])
        if masks:
            _sort_network(data, places, masks)
        out = places if want_places else back(data)
    return out if want_places else out.astype(old)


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


def topk(x, k, axis=-1):
    """Return the ``k`` greatest elements in descending order, and their positions."""
    rows, back = _last(x, axis)
    places = argsort(rows, -1, True)[:, :k]
    return back(_gather(rows, places)), back(places)


@func
def _gather(x, places):
    r, i = _core.axes(*places.shape)
    return bind(x[r, places[r, i]], r, i)


# Parts and shapes.


def take(x, places, axis=0):
    """Return the elements at ``places`` along an axis. These must be inside of it."""
    return x[_all(axis % x.ndim) + (places,)]


@kernel
def _join(out, axis, *arrays):
    at = 0
    for x in arrays:
        end = at + x.shape[axis]
        out[_all(axis) + (slice(at, end),)] = x
        at = end


def _new(like, shape, dtype):
    """Return new memory, which is a variable in a kernel."""
    if _core.in_kernel():
        return _core.var(shape, dtype)
    return like.device.empty(shape, dtype)


def concatenate(arrays, axis=0):
    """Return the arrays one after another along an axis."""
    arrays = list(arrays)
    shape = list(arrays[0].shape)
    axis %= len(shape)
    shape[axis] = 0
    for x in arrays:
        shape[axis] = x.shape[axis] + shape[axis]
    out = _new(arrays[0], shape, _core._common_type(*arrays))
    _join(out, axis, *arrays)
    return out


def stack(arrays, axis=0):
    """Return arrays of one shape along a new axis."""
    return concatenate([expand_dims(x, axis) for x in arrays], axis)


def split(x, parts, axis=0):
    """Cut an array into equal parts, or before the given positions."""
    axis %= x.ndim
    n = x.shape[axis]
    if isinstance(parts, int):
        if n % parts:
            raise ValueError(f"an axis of {n} has no {parts} equal parts")
        parts = range(n // parts, n, n // parts)
    ends = [*parts, n]
    return [
        x[_all(axis) + (slice(start, end),)] for start, end in zip([0, *ends], ends)
    ]


@kernel
def _pad(out, x, before, value):
    out[...] = value
    out[tuple(slice(b, b + n) for b, n in zip(before, x.shape))] = x


def pad(x, widths, value=0):
    """Add ``value`` around an array: (before, after) for each axis."""
    out = _new(x, [b + n + a for (b, a), n in zip(widths, x.shape)], x.dtype)
    _pad(out, x, tuple(b for b, _ in widths), value)
    return out


def flip(x, axis=None):
    """Return the elements in the opposite order along one axis, or all of them."""
    turned = range(x.ndim) if axis is None else (axis % x.ndim,)
    return x[tuple(slice(None, None, -1 if i in turned else 1) for i in range(x.ndim))]


def roll(x, shift, axis=0):
    """Move the elements along an axis, and the last ones to its start."""
    axis %= x.ndim
    shift %= x.shape[axis]
    if not shift:
        return x
    return concatenate(split(x, [x.shape[axis] - shift], axis)[::-1], axis)


def diff(x, axis=-1):
    """Return the differences of neighbors."""
    key = _all(axis % x.ndim)
    return x[key + (slice(1, None),)] - x[key + (slice(None, -1),)]


def expand_dims(x, axis):
    """Add an axis of length 1."""
    axis %= x.ndim + 1
    return x[_all(axis) + (None,)]


def squeeze(x, axis=None):
    """Remove an axis of length 1, or all of them."""
    if axis is None:
        return x.reshape([n for n in x.shape if not (isinstance(n, int) and n == 1)])
    axis %= x.ndim
    return x[_all(axis) + (0,)] if x.shape[axis] == 1 else x


def _triangle(x, k):
    rows, columns = x.shape[-2:]
    i = _core._count(rows, x).astype("i32")[:, None]
    return _core._count(columns, x).astype("i32") - i, k


def tril(x, k=0):
    """Return the elements below the diagonal number ``k`` and on it, and zeros."""
    place, k = _triangle(x, k)
    return where(place <= k, x, 0)


def triu(x, k=0):
    """Return the elements above the diagonal number ``k`` and on it, and zeros."""
    place, k = _triangle(x, k)
    return where(place >= k, x, 0)


@func
def _bincount(x, size, weights):
    out = _core.var(size, "i32" if weights is None else weights.dtype)
    out[...] = 0
    i = _core.axis(x.shape[0])
    out[x[i]] += 1 if weights is None else weights[i]
    return out


def bincount(x, size, weights=None):
    """Count how often each number below ``size`` occurs. All must be below it."""
    if weights is not None:
        weights = weights.reshape(-1)
    return _bincount(x.reshape(-1), size, weights)


# Functions of elements.


def clip(x, low=None, high=None):
    """Return the elements, but at least ``low`` and at most ``high``."""
    x = x if low is None else _core.max(x, low)
    return x if high is None else _core.min(x, high)


def cast(x, dtype):
    """Convert a number, an array or a value to a type."""
    return _core.dtype(dtype)(x)


def relu(x):
    return _core.max(x, 0)


def sigmoid(x):
    return 1 / (1 + exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return _core.max(x, 0) + _core.log1p(exp(-abs(x)))


def gelu(x):
    return x * 0.5 * (1 + _core.erf(x * math.sqrt(0.5)))


def softmax(x, axis=-1):
    e = exp(x - x.reduce("max", axis, True))
    return e / e.reduce("add", axis, True)


def log_softmax(x, axis=-1):
    return x - logsumexp(x, axis, keepdims=True)


def store(place, value, where=None):
    """Store to an element of memory such as ``y[i]``, only where a condition is true."""
    _core.update(None, place, value, where)


# New arrays.


def _zeros(device, shape, dtype=None):
    """Return an array of zeros."""
    return device.full(shape, 0, dtype or "f32")


def _ones(device, shape, dtype=None):
    """Return an array of ones."""
    return device.full(shape, 1, dtype or "f32")


def _arange(device, start, stop=None, step=1, dtype=None):
    """Return the numbers from ``start`` up to ``stop``, which is not included."""
    if stop is None:
        start, stop = 0, start
    if dtype is None:
        reals = isinstance(start + stop + step, float)
        dtype = "f32" if reals else "i32" if max(abs(start), abs(stop)) < 1 << 31 else "i64"
    n = math.ceil((stop - start) / step)
    return _core._count(n, device).astype(dtype) * step + start


def _linspace(device, start, stop, count=50, dtype=None):
    """Return ``count`` numbers from ``start`` to ``stop``, both included."""
    step = (stop - start) / max(count - 1, 1)
    return _core._count(count, device).astype(dtype or "f32") * step + start


def _eye(device, rows, columns=None, k=0, dtype=None):
    """Return ones on the diagonal number ``k``, and zeros elsewhere."""
    i = _core._count(rows, device).astype("i32")[:, None]
    j = _core._count(columns or rows, device).astype("i32")
    return (j - i == k).astype(dtype or "f32")


_T = TypeVar("_T")


@kernel
def _fill_random(out: Array[_T, ...], seed: _core.dtype("i64"), kind, a: _T, b: _T):
    # This is the generator Philox2x32, so each element only depends on its position.
    i = _core.axis(out.shape[0])
    x, y = i.astype("u32"), (seed >> 32).astype("u32")
    key = seed.astype("u32")
    for _ in range(10):
        x, y = _core.mulhi(x, 0xD256D193) ^ key ^ y, x * 0xD256D193
        key = key + 0x9E3779B9
    if kind == "integers":
        out[i] = a + _core.mulhi(x, (b - a).astype("u32")).astype(out.dtype)
        return
    if out.dtype.bits == 64:
        x = (x.astype("u64") << 32) | y
        u = (x >> 11).astype("f64") * 2.0**-53
    else:
        u = (x >> 8).astype("f32") * 2.0**-24
    if kind == "normal":
        turn = y.astype(u.dtype) * (2.0**-31 * math.pi)
        u = sqrt(-2 * log(1 - u)) * _core.cos(turn)
        out[i] = a + b * u.astype(out.dtype)
    else:
        out[i] = a + (b - a) * u.astype(out.dtype)


def _random(device, shape, kind, a, b, seed, dtype):
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    out = device.empty(math.prod(shape), dtype)
    if seed is None:
        seed = int.from_bytes(os.urandom(8), "little")
    _fill_random(out, seed, kind, a, b)
    return out.reshape(shape)


def _uniform(device, shape, low=0.0, high=1.0, *, seed=None, dtype="f32"):
    """Return random numbers from ``low`` up to ``high``."""
    return _random(device, shape, "uniform", low, high, seed, dtype)


def _normal(device, shape, mean=0.0, std=1.0, *, seed=None, dtype="f32"):
    """Return random numbers with a mean and a standard deviation."""
    return _random(device, shape, "normal", mean, std, seed, dtype)


def _integers(device, shape, low, high, *, seed=None, dtype="i32"):
    """Return random integers from ``low`` up to ``high``, which is not included."""
    return _random(device, shape, "integers", low, high, seed, dtype)


# Methods.


def _numpy(x):
    """Return a copy as an array of NumPy. ``numpy.asarray`` may not need one."""
    import numpy

    return numpy.array(x)


def _transpose(x, *axes):
    """Return the axes in another order, or in the opposite one."""
    return x.permute(*(axes or reversed(range(x.ndim))))


def _size(x):
    return math.prod(x.shape)


def _length(x):
    if not x.ndim:
        raise TypeError("an array without axes has no length")
    return x.shape[0]


for _name, _method in {
    "sum": sum,
    "prod": prod,
    "any": any,
    "all": all,
    "min": _reduction("min", "Return the least element, or NaN if there is one."),
    "max": _reduction("max", "Return the greatest element, or NaN if there is one."),
    "mean": mean,
    "var": variance,
    "std": std,
    "argmin": argmin,
    "argmax": argmax,
    "cumsum": cumsum,
    "cumprod": cumprod,
    "sort": sort,
    "argsort": argsort,
    "take": take,
    "clip": clip,
    "squeeze": squeeze,
    "expand_dims": expand_dims,
    "transpose": _transpose,
    "T": property(_transpose, doc="The array with its axes in the opposite order."),
    "size": property(_size, doc="The number of elements."),
    "numpy": _numpy,
    "to": lambda x, device: device.array(x),
    "copy": lambda x: x.device.array(x) + 0,
    "__len__": _length,
    "__iter__": lambda x: (x[i] for i in range(len(x))),
    # NumPy leaves operators with one of its arrays to this type.
    "__array_ufunc__": None,
    "__class_getitem__": classmethod(GenericAlias),
}.items():
    setattr(Array, _name, _method)

for _name, _method in {
    "zeros": _zeros,
    "ones": _ones,
    "arange": _arange,
    "linspace": _linspace,
    "eye": _eye,
    "uniform": _uniform,
    "normal": _normal,
    "integers": _integers,
}.items():
    setattr(Device, _name, _method)

#: What the module gives out: the functions with a public name that are written here.
__all__ = [
    name
    for name, value in globals().items()
    if getattr(value, "__module__", None) == __name__ and not name.startswith("_")
]
