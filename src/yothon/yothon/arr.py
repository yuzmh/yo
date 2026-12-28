"""Arrays: their methods, and devices.

Everything here also works on the values of a kernel, if it makes sense there.
"""

import math
from array import array
from itertools import chain
from types import GenericAlias

from yothon import _core
from yothon._core import Array, Device, DType, dtype, in_kernel

# The kinds of _core._apply, in the order of OpKind.
_COUNT, _UNARY, _BINARY, _SELECT, _FMA = range(2, 7)
_REDUCE, _PRODUCT, _INDEX, _PERMUTE, _BROADCAST = range(9, 14)

#: The operations that combine many elements, with their numbers.
CODES = {"add": 0, "mul": 1, "min": 2, "max": 3, "and": 4, "or": 5, "xor": 6}


def _code(op):
    if op not in CODES:
        raise ValueError(f"{op!r} is none of {', '.join(map(repr, CODES))}")
    return CODES[op]


def is_known(n):
    """Return whether a length is a number, and not dynamic."""
    return isinstance(n, int)


# Shapes


def _axis(x, axis):
    """Return the number of an axis, which counts from the end if it is negative."""
    n = x.ndim
    if not -n <= axis < n:
        raise ValueError(f"an array with {n} axes has no axis {axis}")
    return axis % n


def _list(args):
    """Return the lengths or axes of a call: several numbers, or one sequence."""
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(args[0])
    return args


def reshape(x, *shape):
    """Return the elements in another shape. One length may be -1."""
    shape, old = _list(shape), x.shape
    if not all(map(is_known, shape + old)):
        # An axis of length 1 comes and goes. The others have to stay.
        key = []
        rest = iter(old)
        for n in shape:
            if is_known(n) and n == 1:
                key.append(None)
                continue
            for m in rest:
                key.append(0 if is_known(m) and m == 1 else slice(None))
                if key[-1] != 0:
                    break
        key += [0] * sum(1 for _ in rest)
        if len(shape) - shape.count(1) != sum(k == slice(None) for k in key):
            raise ValueError("axes of a dynamic length cannot be joined or cut")
        return x[tuple(key)]

    size = math.prod(old)
    if -1 in shape:
        i = shape.index(-1)
        known = math.prod(shape[:i] + shape[i + 1 :])
        shape = (*shape[:i], size // known if known > 0 else 0, *shape[i + 1 :])
    if math.prod(shape) != size or min(shape, default=1) < 1:
        raise ValueError(f"an array of {size} elements has no shape {shape}")
    if shape == old:
        return x
    return x._reshape(shape)


def permute(x, *order):
    """Return the axes in another order."""
    order = tuple(_axis(x, i) for i in _list(order))
    if sorted(order) != list(range(x.ndim)):
        raise ValueError("permute() needs each axis once")
    if order == tuple(range(x.ndim)):
        return x
    return _core._apply(_PERMUTE, 0, order, x)


def broadcast_to(x, shape):
    """Repeat axes of length 1."""
    return _core._apply(_BROADCAST, 0, shape, x)


def transpose(x, *axes):
    """Return the axes in another order, or in the opposite one."""
    return permute(x, *(axes or reversed(range(x.ndim))))


# Reductions


def widen(x):
    """Return integers below 32 bits with this width."""
    if x.dtype.is_float or x.dtype.bits >= 32:
        return x
    return x.astype("i32" if x.dtype.is_signed or x.dtype.bits == 1 else "u32")


def reduce(op, x, axis=None, keepdims=False):
    """Combine the elements along axes, or a value over axes of a kernel."""
    code = _code(op)
    if code < 2:
        x = widen(x)
    if axis is None:
        axis = range(x.ndim)
    elif not isinstance(axis, (tuple, list)):
        axis = (axis,)
    if axis and isinstance(axis[0], Array):
        return _core._reduce_axes(code, x, *axis)
    mask = 0
    for i in axis:
        mask |= 1 << _axis(x, i)
    return _core._apply(_REDUCE, code, (mask, bool(keepdims)), x) if mask else x


# Elements


def where(condition, x, y):
    """Return elements of ``x`` where the condition is true, and of ``y`` elsewhere."""
    condition = _core._value(condition)
    if condition.dtype.name != "u1":
        raise TypeError("a condition has the type u1; use a comparison")
    return _core._apply(_SELECT, 0, (), condition, *_core._operands(x, y))


def _reals(*args):
    args = _core._operands(*args)
    return args if args[0].dtype.is_float else [x.astype("f32") for x in args]


def fma(a, b, c):
    """Return a * b + c, rounded once."""
    return _core._apply(_FMA, 0, (), *_reals(a, b, c))


def _log2(n):
    """Return the k with n = 2**k, or None."""
    is_power = type(n) is int and n > 0 and not n & (n - 1)
    return n.bit_length() - 1 if is_power else None


def _divide(a, b, want_rest):
    """Return a / b rounded down, or the rest of it, as Python does."""
    x, y = _core._operands(a, b)
    if x.dtype.is_float and not want_rest:
        return _core.floor(x / y)
    signed = x.dtype.is_signed and x.dtype.name != "index"
    log = _log2(b)
    if signed and not x.dtype.is_float and log is not None:
        return x & (b - 1) if want_rest else x >> log
    out = _core.rem(x, y) if want_rest else _core.quot(x, y)
    if not signed:
        return out
    rest = out if want_rest else _core.rem(x, y)
    moves = (rest != 0) & ((rest < 0) != (y < 0))
    return where(moves, out + y if want_rest else out - 1, out)


def _power(x, y):
    """Return x**y, with products or a root for a few numbers."""
    size = abs(y) if isinstance(y, (int, float)) else math.inf
    real = _core._value(x).dtype.is_float
    if size == 0.5 and (real or y > 0):
        return _core.sqrt(x) if y > 0 else _core.rsqrt(x)
    if size > 16 or size != int(size) or (y < 0 and not real):
        return _core.power(*_reals(x, y))
    out, n = None, int(size)
    while n:
        if n & 1:
            out = x if out is None else out * x
        n >>= 1
        x = x * x if n else x
    if out is None:
        return where(x == x, 1, _core._operands(x, 1)[1])
    return out if y > 0 else 1 / out


def _product(x, y):
    x, y = map(widen, _core._operands(x, y))
    return _core._apply(_PRODUCT, 0, (), x, y)


# Python


def _read_list(data):
    """Return the numbers of nested lists as a buffer. The core calls this."""
    shape, flat = [], [data]
    while isinstance(flat[0], (list, tuple)):
        n = len(flat[0])
        if not n:
            raise ValueError("an array has at least one element")
        if not all(isinstance(x, (list, tuple)) and len(x) == n for x in flat):
            raise ValueError("the lists have different lengths or depths")
        shape.append(n)
        flat = list(chain.from_iterable(flat))
    if any(isinstance(x, (list, tuple)) for x in flat):
        raise ValueError("the lists have different depths")
    if not all(isinstance(x, (int, float)) for x in flat):
        raise TypeError(f"{type(data).__name__} has something that is no number")
    kinds = set(map(type, flat))
    if kinds == {bool}:
        kind = "?"
    elif any(isinstance(x, float) for x in flat):
        kind = "f"
    else:
        kind = "i" if -(1 << 31) <= min(flat) and max(flat) < 1 << 31 else "q"
        if max(flat) >= 1 << 63:
            flat = [(x + (1 << 63)) % (1 << 64) - (1 << 63) for x in flat]
    memory = memoryview(array("b" if kind == "?" else kind, flat)).cast("B")
    return memory.cast(kind, shape)


def _only(x):
    """Return the only element as a number."""
    if math.prod(x.shape) != 1:
        raise ValueError("only an array with one element is a number")
    return x._reshape(()).tolist()


def _bool(x):
    if in_kernel():
        raise TypeError(
            "Python cannot decide with a value that only the kernel knows; use "
            "yo.where, yo.when or yo.loop(when=...)"
        )
    return bool(_only(x))


def _repr(x):
    if in_kernel():
        return f"<value of a kernel, {x.dtype}, {len(x.shape)} axes>"
    if math.prod(x.shape) > 1000:
        return f"<array of {x.dtype}, {x.shape}>"
    return f"array({x.tolist()}, {x.dtype})"


def _numpy(x):
    """Return a copy as an array of NumPy. ``numpy.asarray`` may not need one."""
    import numpy

    return numpy.array(x)


def _copy_from(x, source, source_offset=0, offset=0, size=None):
    """Copy bytes of another array of the device."""
    x._copy(source, source_offset, offset, source.nbytes if size is None else size)


def _length(x):
    if not x.ndim:
        raise TypeError("an array without axes has no length")
    return x.shape[0]


def extend(kind, methods):
    """Add methods to a class of the core."""
    for name, method in methods.items():
        setattr(kind, name, method)


extend(DType, {"__getitem__": lambda self, dims: GenericAlias(
    Array, (self, *dims) if isinstance(dims, tuple) else (self, dims))})  # fmt: skip

extend(
    Array,
    {
        "ndim": property(lambda x: len(x.shape), doc="The number of axes."),
        "size": property(lambda x: math.prod(x.shape), doc="The number of elements."),
        "T": property(transpose, doc="The array with its axes in the opposite order."),
        "reshape": reshape,
        "permute": permute,
        "transpose": transpose,
        "broadcast_to": broadcast_to,
        "tolist": lambda x: memoryview(x).tolist(),
        "item": _only,
        "numpy": _numpy,
        "to": lambda x, device: device.array(x),
        "copy": lambda x: x + 0,
        "read": lambda x, target, offset=0: x._read(target, offset),
        "write": lambda x, source, offset=0: x._write(source, offset),
        "copy_from": _copy_from,
        "__repr__": _repr,
        "__bool__": _bool,
        "__int__": lambda x: int(_only(x)),
        "__float__": lambda x: float(_only(x)),
        "__len__": _length,
        "__iter__": lambda x: (x[i] for i in range(len(x))),
        "__pos__": lambda x: x,
        "__floordiv__": lambda x, y: _divide(x, y, False),
        "__rfloordiv__": lambda x, y: _divide(y, x, False),
        "__mod__": lambda x, y: _divide(x, y, True),
        "__rmod__": lambda x, y: _divide(y, x, True),
        "__pow__": _power,
        "__rpow__": lambda x, y: _core.power(*_reals(y, x)),
        "__matmul__": _product,
        "__rmatmul__": lambda x, y: _product(y, x),
        # NumPy leaves operators with one of its arrays to this type.
        "__array_ufunc__": None,
        "__class_getitem__": classmethod(GenericAlias),
    },
)


# Devices

_open_devices = {}


def device(name="cpu", threads=None, cache=True):
    """Open "cpu", or "rocm" or "rocm:N" for a GPU of AMD."""
    # The same device is opened once. It stays open, like the kernels for it.
    key = "rocm:0" if name == "rocm" else name, threads or 0, bool(cache)
    if key not in _open_devices:
        _open_devices[key] = _core._open(*key)
    return _open_devices[key]


def _array(device, data, dtype=None):
    """Copy numbers, lists, an array or a buffer, such as an array of NumPy."""
    if isinstance(data, (int, float)):
        return full(device, (), data, dtype)
    x = data
    if not isinstance(x, Array) or x.device is not device:
        x = device._copy(x)
    return x if dtype is None else x.astype(dtype)


def full(device, shape, value, dtype=None):
    """Return an array of one number."""
    if not isinstance(value, (int, float)):
        raise TypeError(f"{value!r} is not a number")
    x = _core._value(value) if dtype is None else _core.dtype(dtype)(value)
    return broadcast_to(device._adopt(x), shape)


def count(device, n):
    """Return the numbers from 0 to ``n`` as positions."""
    if is_known(n) and n < 1:
        raise ValueError("an array has at least one element")
    x = _core._apply(_COUNT, 0, n)
    return x if in_kernel() else device._adopt(x)


def _arange(device, start, stop=None, step=1, dtype=None):
    """Return the numbers from ``start`` up to ``stop``, which is not included."""
    if stop is None:
        start, stop = 0, start
    if dtype is None:
        reals = isinstance(start + stop + step, float)
        small = max(abs(start), abs(stop)) < 1 << 31
        dtype = "f32" if reals else "i32" if small else "i64"
    x = count(device, math.ceil((stop - start) / step)).astype(dtype)
    return x * step + start


def _wrap(device, data, shape=None, dtype=None):
    """Use memory without a copy: a buffer such as an array of NumPy, or an address with
    a shape and a type. It has to be aligned to 64 bytes. A kernel that writes to the
    array writes to this memory."""
    return device._wrap(data, shape, dtype)


extend(
    Device,
    {
        "array": _array,
        "empty": lambda self, shape, dtype="f32": self._empty(shape, dtype),
        "full": full,
        "zeros": lambda self, shape, dtype="f32": full(self, shape, 0, dtype),
        "ones": lambda self, shape, dtype="f32": full(self, shape, 1, dtype),
        "arange": _arange,
        "wrap": _wrap,
        "load": lambda self, data: _core._load(self, data),
    },
)
