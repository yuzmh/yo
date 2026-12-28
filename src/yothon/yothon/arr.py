"""Types, arrays and devices: all methods that need not be fast.

Everything here also works on the values of a kernel, if it makes sense there.
"""

import marshal
import math
from array import array
from itertools import chain
from types import GenericAlias

from yothon import _core
from yothon._core import Array, Compiled, Device, in_kernel

# The kinds of _core._apply, in the order of opkind in mod.h.
_COUNT = 2
_SELECT, _FMA, _CAST, _BITS, _REDUCE = range(5, 10)

#: The operations that combine many elements, with their numbers.
CODES = {"add": 0, "mul": 1, "min": 2, "max": 3, "and": 4, "or": 5, "xor": 6}


def extend(kind, methods):
    """Add methods, by their names, to a class of the core."""
    for name, method in methods.items():
        setattr(kind, name, method)


# Types


class DType:
    """The type of an element. ``f32(x)`` converts, and ``f32["n", 8]`` is an array."""

    __slots__ = ("code", "name", "bits", "is_float", "is_signed")

    def __init__(self, code):
        """Use the number of a type. Only ``_from_code`` calls this."""
        kind = code >> 24
        name = _core._typename(code)
        self.code = code
        self.name = "u1" if name == "bool" else name
        self.bits = code & 0xFFFFFF
        self.is_float = kind > 2 and name != "index"
        self.is_signed = kind != 1

    def __repr__(self):
        """Return the name."""
        return self.name

    def __eq__(self, other):
        """Compare with a type or with the name of one."""
        return self is other or isinstance(other, str) and other == self.name

    def __hash__(self):
        """Return the hash of the name, which is equal to the type."""
        return hash(self.name)

    def __call__(self, x):
        """Convert a number or an array."""
        return _core._value(x, self.code)

    def __getitem__(self, dims):
        """Return the annotation for an array of this type."""
        return GenericAlias(Array, (self, *(dims if isinstance(dims, tuple) else (dims,))))


_types = {}


def _from_code(code):
    """Return the type with a number. There is one object for each."""
    if code not in _types:
        _types[code] = DType(code)
    return _types[code]


# The types of Python, and how the names of NumPy begin.
_PYTHON = {bool: "bool", int: "i32", float: "f32"}
_NUMPY = {"float": "f", "int": "i", "uint": "u"}


def dtype(name):
    """Return the type with a name, such as "f32", or the one that a type of NumPy or
    Python stands for. Raise ``TypeError`` if there is none."""
    if isinstance(name, DType):
        return name
    if not isinstance(name, str):
        text = getattr(name, "name", None) or getattr(name, "__name__", "")
        kind = text.rstrip("0123456789")
        name = _PYTHON.get(name) if name in _PYTHON else (
            _NUMPY[kind] + text[len(kind) :] if kind in _NUMPY else text or name
        )
    code = isinstance(name, str) and _core._typeby("bool" if name == "u1" else name)
    if not code:
        raise TypeError(f"{name!r} is not a type of elements")
    return _from_code(code)


# Parameters with this name hide it.
_dtype = dtype


def astype(x, to):
    """Convert the elements to a type."""
    return _core._apply(_CAST, 0, dtype(to).code, x)


def bitcast(x, to):
    """Return the same bits as another type of the same width."""
    return _core._apply(_BITS, 0, dtype(to).code, x)


# Shapes


def is_known(n):
    """Return whether a length is a number, and not dynamic."""
    return isinstance(n, int)


def is_same(a, b):
    """Return whether two lengths are equal, also if both are dynamic."""
    if is_known(a) or is_known(b):
        return is_known(a) and is_known(b) and a == b
    return a._len == b._len


def _is_one(n):
    """Return whether a length is 1."""
    return is_known(n) and n == 1


def find_axis(x, i):
    """Return the number of an axis, which counts from the end if it is negative."""
    if not -x.ndim <= i < x.ndim:
        raise ValueError(f"an array with {x.ndim} axes has no axis {i}")
    return i % x.ndim


def _list(args):
    """Return the lengths or axes of a call: several numbers, or one sequence."""
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(args[0])
    return args


def _reshape_open(x, shape):
    """Reshape an array with dynamic lengths, where only axes of length 1 come and go."""
    old = [n for n in x.shape if not _is_one(n)]
    new = [n for n in shape if not _is_one(n)]
    if len(old) != len(new) or not all(map(is_same, old, new)):
        raise ValueError("axes of a dynamic length cannot be joined or cut")
    x = x[tuple(0 if _is_one(n) else slice(None) for n in x.shape)]
    return x[tuple(None if _is_one(n) else slice(None) for n in shape)]


def _reshape_value(x, shape):
    """Reshape a value of a kernel. Each element computes where it comes from."""
    to, place, at = list(map(_core._axis, shape)), 0, []
    for n, i in zip(shape, to):
        place = place * n + i
    for n in reversed(x.shape):
        at.append(place % n if len(at) < x.ndim - 1 else place)
        place = place // n
    return _core._over(-1, x[tuple(reversed(at))], *to)


def reshape(x, *shape):
    """Return the elements in another shape. One length may be -1."""
    shape, old = _list(shape), x.shape
    if not all(map(is_known, shape + old)):
        return _reshape_open(x, shape)
    size = math.prod(old)
    if -1 in shape:
        i = shape.index(-1)
        known = math.prod(shape[:i] + shape[i + 1 :])
        shape = (*shape[:i], size // known if known > 0 else 0, *shape[i + 1 :])
    if math.prod(shape) != size or min(shape, default=1) < 1:
        raise ValueError(f"an array of {size} elements has no shape {shape}")
    if shape == old:
        return x
    return _reshape_value(x, shape) if in_kernel() else x._reshape(shape)


def permute(x, *order):
    """Return the axes in another order."""
    order = [find_axis(x, i) for i in _list(order)]
    if sorted(order) != list(range(x.ndim)):
        raise ValueError("permute() needs each axis once")
    shape = [x.shape[i] for i in order]
    return _core._view(x, shape, tuple(map(order.index, range(x.ndim))))


def broadcast_to(x, shape):
    """Repeat axes of length 1."""
    return _core._view(x, shape)


def transpose(x, *axes):
    """Return the axes in another order, or in the opposite one."""
    return permute(x, *(axes or reversed(range(x.ndim))))


def flatten(x):
    """Return the elements in one axis."""
    return reshape(x, -1)


def squeeze(x, *axes):
    """Return the array without some axes of length 1, or without all of them."""
    axes = {find_axis(x, i) for i in _list(axes)}
    if not all(_is_one(x.shape[i]) for i in axes):
        raise ValueError("only axes of length 1 can go away")
    axes = axes or {i for i, n in enumerate(x.shape) if _is_one(n)}
    return x[tuple(0 if i in axes else slice(None) for i in range(x.ndim))]


def expand_dims(x, axis):
    """Return the array with a new axis of length 1 at a position."""
    if not -x.ndim - 1 <= axis <= x.ndim:
        raise ValueError(f"an array with {x.ndim} axes gets no axis {axis}")
    return x[(slice(None),) * (axis % (x.ndim + 1)) + (None,)]


def _view_memory(x, dtype=None, shape=None, offset=0):
    """Return the bytes as another type or shape, without a copy. Without a shape, the
    last axis gets the length that has as many bits."""
    kind = x.dtype if dtype is None else _dtype(dtype)
    if shape is None:
        bits = (x.shape[-1] if x.ndim else 1) * x.dtype.bits
        if bits % kind.bits:
            raise ValueError(f"the last axis has {bits} bits, which are no whole {kind}")
        shape = (*x.shape[:-1], bits // kind.bits)
    return x._view(offset, kind.code, shape)


# Elements


def widen(x):
    """Return integers below 32 bits with this width."""
    if x.dtype.is_float or x.dtype.bits >= 32:
        return x
    return x.astype("i32" if x.dtype.is_signed or x.dtype.bits == 1 else "u32")


def code_of(op):
    """Return the number of an operation. Raise ``ValueError`` if there is none."""
    if op not in CODES:
        raise ValueError(f"{op!r} is none of {', '.join(map(repr, CODES))}")
    return CODES[op]


def reduce(op, x, axis=None, keepdims=False):
    """Combine the elements along axes, or a value over axes of a kernel."""
    code = code_of(op)
    if code < 2:
        x = widen(x)
    if axis is None:
        axis = range(x.ndim)
    elif not isinstance(axis, (tuple, list)):
        axis = (axis,)
    if axis and isinstance(axis[0], Array):
        return _core._over(code, x, *axis)
    axis = {find_axis(x, i) for i in axis}
    key = tuple(None if i in axis else slice(None) for i in range(x.ndim))
    if axis:
        x = _core._apply(_REDUCE, code, sum(1 << i for i in axis), x)
    return x[key] if axis and keepdims else x


def where(condition, x, y):
    """Return elements of ``x`` where the condition is true, and of ``y`` elsewhere."""
    condition = _core._value(condition)
    if condition.dtype.name != "u1":
        raise TypeError("a condition has the type u1; use a comparison")
    return _core._apply(_SELECT, 0, 0, condition, *_core._operands(x, y))


def _reals(*args):
    """Return the arguments as floats of one type."""
    args = _core._operands(*args)
    return args if args[0].dtype.is_float else [x.astype("f32") for x in args]


def fma(a, b, c):
    """Return a * b + c, rounded once."""
    return _core._apply(_FMA, 0, 0, *_reals(a, b, c))


def clip(x, low=None, high=None):
    """Return ``x``, but at least ``low`` and at most ``high``. NaN stays."""
    if low is not None:
        x = _core.max(x, low)
    return x if high is None else _core.min(x, high)


def sign(x):
    """Return 1, 0 or -1 with the type of ``x``. It is 0 for NaN."""
    return where(x > 0, 1, where(x < 0, -1, astype(x, x.dtype) * 0))


def _place(p, n, edge):
    """Return the position ``p`` moved into an axis of the length ``n``."""
    if edge == "wrap":
        return p % n
    if edge == "reflect":
        p = n - 1 - _core.abs(n - 1 - _core.abs(p))
    return _core.min(_core.max(p, 0), n - 1)


def at(x, *places, edge="clamp"):
    """Return the element at some positions, also if they are out of bounds. Then the
    edge says what to read: "clamp" the closest element, "wrap" from the other side,
    "reflect" as in a mirror, or a number, which is the result itself."""
    is_number = isinstance(edge, (int, float, Array))
    if not is_number and edge not in ("clamp", "wrap", "reflect"):
        raise ValueError(f'the edge is "clamp", "wrap", "reflect" or a number, not {edge!r}')
    if len(places) > x.ndim:
        raise IndexError(f"{len(places)} positions for an array with {x.ndim} axes")
    key, inside = [], True
    for p, n in zip(places, x.shape):
        if isinstance(p, Array):
            p = p if p.dtype.name == "index" else astype(p, "i64")
            if is_number:
                inside = (p >= 0) & (p < n) & inside
            p = _place(p, n, edge)
        key.append(p)
    out = x[tuple(key)]
    return out if inside is True else where(inside, out, edge)


def _power(x, y):
    """Return x**y, with products or a root for a few numbers."""
    size = abs(y) if isinstance(y, (int, float)) else math.inf
    real = x.dtype.is_float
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
    """Return the matrix product, with the rules of NumPy for one and many axes."""
    x, y = map(widen, _core._operands(x, y))
    n, m = x.ndim, y.ndim
    if not n or not m or not is_same(x.shape[-1], y.shape[max(m - 2, 0)]):
        raise ValueError("the inner axes of a matrix product have different lengths")
    if m > 1:
        y = permute(y, *range(m - 2), m - 1, m - 2)
        x = x[..., None, :] if n > 1 else x
        y = y[..., None, :, :] if n > 1 else y
    return reduce("add", x * y, -1)


# Python


def _readlist(data):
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
    if all(isinstance(x, bool) for x in flat):
        kind = "?"
    elif any(isinstance(x, float) for x in flat):
        kind = "f"
    elif max(flat) >= 1 << 63:
        kind = "Q"
    else:
        kind = "i" if -(1 << 31) <= min(flat) and max(flat) < 1 << 31 else "q"
    memory = memoryview(array("b" if kind == "?" else kind, flat)).cast("B")
    return memory.cast(kind, shape)


def _only(x):
    """Return the only element as a number."""
    if math.prod(x.shape) != 1:
        raise ValueError("only an array with one element is a number")
    return x._reshape(()).tolist()


def _bool(x):
    """Return the only element as a bool, or say what to use in a kernel."""
    if in_kernel():
        raise TypeError(
            "Python cannot decide with a value that only the kernel knows; use "
            "yo.where, yo.when or yo.loop(when=...)"
        )
    return bool(_only(x))


def _repr(x):
    """Return the elements as text, if there are not too many."""
    if in_kernel():
        return f"<value of a kernel, {x.dtype}, {x.ndim} axes>"
    if x.size > 1000:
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
    """Return the length of the first axis."""
    if not x.ndim:
        raise TypeError("an array without axes has no length")
    return x.shape[0]


extend(
    Array,
    {
        "dtype": property(lambda x: _from_code(x._type), doc="The type of the elements."),
        "ndim": property(lambda x: len(x.shape), doc="The number of axes."),
        "size": property(lambda x: math.prod(x.shape), doc="The number of elements."),
        "T": property(transpose, doc="The array with its axes in the opposite order."),
        "astype": astype,
        "bitcast": bitcast,
        "reshape": reshape,
        "permute": permute,
        "transpose": transpose,
        "broadcast_to": broadcast_to,
        "flatten": flatten,
        "squeeze": squeeze,
        "expand_dims": expand_dims,
        "view": _view_memory,
        "at": at,
        "clip": clip,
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
        "__pow__": _power,
        "__rpow__": lambda x, y: _core.power(*_reals(y, x)),
        "__matmul__": _product,
        "__rmatmul__": lambda x, y: _product(y, x),
        # NumPy leaves operators with one of its arrays to this type.
        "__array_ufunc__": None,
        "__class_getitem__": classmethod(GenericAlias),
    },
)


# Compiled kernels

# What a saved kernel begins with.
_MAGIC = b"YOTHON03"


def _load(device, data):
    """Return the kernel that ``Compiled.save`` wrote."""
    if not data.startswith(_MAGIC):
        raise ValueError("these bytes are no saved kernel")
    return _core._load(device, *marshal.loads(data[len(_MAGIC) :]))


def _get_args(compiled):
    """Return the type and the shape of each buffer that a launch gets, and whether the
    kernel writes to it. A dynamic length is None."""
    return [
        (
            _from_code(code),
            tuple(n if n > 0 else None for n in memoryview(dims).cast("q")),
            out,
        )
        for code, dims, out in compiled._args
    ]


extend(
    Compiled,
    {
        "args": property(_get_args),
        "save": lambda self: _MAGIC + marshal.dumps(self._save()),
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
    if not isinstance(x, Array):
        x = device._copy(x)
    elif x.device is not device:
        x = device._copy(x).astype(x.dtype)
    return x if dtype is None else x.astype(dtype)


def _like(shape, dtype, other=None):
    """Return a shape and a type, which an array instead of the shape can give."""
    if isinstance(shape, Array):
        return shape.shape, shape.dtype if dtype is None else dtype
    return shape, other if dtype is None else dtype


def _empty(device, shape, dtype=None):
    """Return memory with any contents."""
    shape, dtype = _like(shape, dtype, "f32")
    return device._empty(_dtype(dtype).code, shape)


def full(device, shape, value, dtype=None):
    """Return an array of one number."""
    if not isinstance(value, (int, float)):
        raise TypeError(f"{value!r} is not a number")
    shape, dtype = _like(shape, dtype)
    x = _core._value(value) if dtype is None else _dtype(dtype)(value)
    return broadcast_to(device._adopt(x), shape)


def _arange(device, start, stop=None, step=1, dtype=None):
    """Return the numbers from ``start`` up to ``stop``, which is not included."""
    if stop is None:
        start, stop = 0, start
    if dtype is None:
        reals = isinstance(start + stop + step, float)
        small = max(abs(start), abs(stop)) < 1 << 31
        dtype = "f32" if reals else "i32" if small else "i64"
    n = math.ceil((stop - start) / step)
    if n < 1:
        raise ValueError("an array has at least one element")
    kind = _dtype(dtype)
    if not kind.is_float:
        # The steps between may not fit into the type.
        whole = "f64" if isinstance(start + step, float) else "i64" if n > 1 << 30 else "i32"
        kind = _dtype(whole if max(abs(start), abs(stop)) < 1 << 31 else "i64")
    return (device._adopt(_core._apply(_COUNT, 0, n)).astype(kind) * step + start).astype(dtype)


def _filled(shape, value, dtype):
    """Return the arguments of full() for zeros and ones, which are f32."""
    shape, dtype = _like(shape, dtype, "f32")
    return shape, value, dtype


def _linspace(device, start, stop, count, dtype="f32"):
    """Return ``count`` numbers with equal distances from ``start`` to ``stop``."""
    step = (stop - start) / (count - 1) if count > 1 else 0
    return _arange(device, 0, count, 1, dtype) * step + start


def _eye(device, n, dtype="f32"):
    """Return a matrix with ones on its diagonal, and zeros elsewhere."""
    i = _arange(device, n)
    return astype(i[:, None] == i, dtype)


def _wrap(device, data, shape=None, dtype=None):
    """Use memory without a copy: a buffer such as an array of NumPy, or an address with
    a shape and a type. It has to be aligned to 64 bytes. A kernel that writes to the
    array writes to this memory."""
    if isinstance(data, int):
        return device._wrapptr(data, _dtype(dtype).code, shape)
    return device._wrapdata(data)


extend(
    Device,
    {
        "is_gpu": property(lambda self: self.info["is_gpu"], doc="Whether it is a GPU."),
        "array": _array,
        "empty": _empty,
        "full": full,
        "zeros": lambda self, shape, dtype=None: full(self, *_filled(shape, 0, dtype)),
        "ones": lambda self, shape, dtype=None: full(self, *_filled(shape, 1, dtype)),
        "arange": _arange,
        "linspace": _linspace,
        "eye": _eye,
        "wrap": _wrap,
        "load": _load,
        "supports": lambda self, dtype: self._supports(_dtype(dtype).code),
        "__repr__": lambda self: f"<device {self.name}: {self.info['name']}>",
    },
)
