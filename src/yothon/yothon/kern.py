"""Kernels and functions: what their bodies use, and how these become kernels."""

import functools
import inspect
from contextlib import contextmanager
from types import CellType, FunctionType, GenericAlias
from typing import TypeVar

from yothon import _core
from yothon._core import Array, in_kernel
from yothon.arr import DType, code_of, dtype, is_known, is_same

# The parameter of var() hides this name.
_dtype = dtype

# What bodies use


def _need_kernel(name):
    """Raise ``RuntimeError`` if no kernel is open."""
    if not in_kernel():
        raise RuntimeError(f"{name}() only works in a kernel or a function")


# The axes that the running body has made.
_made = []


def axis(length):
    """Return an axis: all positions below a length, or those of an array with one axis."""
    if isinstance(length, Array) and length.ndim:
        (length,) = length.shape
    return axes(length)[0]


def axes(*lengths):
    """Return an axis for each length, and for each axis of an array."""
    out = []
    for n in lengths:
        out += n.shape if isinstance(n, Array) and n.ndim else (n,)
    out = tuple(map(_core._axis, out))
    _made.extend(out)
    return out


def var(shape, dtype=None):
    """Return memory for one launch. A value instead of the shape gives its type and
    its shape, and the first elements."""
    if not isinstance(shape, Array) or shape._len:
        return _core._var(_dtype(dtype or "f32").code, shape)
    out = _core._var(_dtype(dtype or shape.dtype).code, shape.shape)
    out[...] = shape if dtype is None else shape.astype(dtype)
    return out


def bind(x, *axes):
    """Return the tensor with the element ``x`` for each position of the axes, or of all
    axes that it depends on, in the order in which these were made."""
    return _core._over(-1, x, *axes)


def constant(data):
    """Return numbers, lists or a buffer as a value of the kernel."""
    _need_kernel("constant")
    return _core._value(data)


def update(op, place, value, where=None):
    """Combine elements of memory with values, also if positions repeat."""
    _core._update(code_of(op), place, value, where)


def store(place, value, where=None):
    """Store to an element of memory such as ``y[i]``, only where a condition is true."""
    _core._update(-1, place, value, where)


# For each open loop, the condition that ends it.
_ends = []


def loop(count=None, when=None):
    """Repeat the body of a ``for`` statement in the kernel, as often as the count
    says and while a condition is true."""
    _need_kernel("loop")
    if count is None and when is None:
        raise TypeError("a loop needs a count, a condition or both")

    def run(count):
        """Run the body once in Python."""
        # A number that only the launch knows is a condition at the end of the body.
        last = isinstance(count, Array) and not count._len and count
        if last is not False:
            _core._if(last > 0)
            count = None
        i = _core._loop(count, when)
        _ends.append(None if last is False else i + 1 >= last)
        try:
            yield i
            end = _ends[-1]
            _core._endloop(None if end is None else ~end)
        finally:
            _ends.pop()
        if last is not False:
            _core._endif()

    return run(count)


def until(condition):
    """End the innermost loop after this iteration if a condition is true."""
    _need_kernel("until")
    if not _ends:
        raise RuntimeError("until() only works in the body of a loop")
    old = _ends[-1]
    _ends[-1] = condition if old is None else old | condition


@contextmanager
def when(condition):
    """Run a block of the kernel only if a condition is true."""
    _core._if(condition)
    yield
    _core._endif()


@contextmanager
def other():
    """Run a block if the condition of the ``when()`` before it is false."""
    _core._else()
    yield
    _core._endif()


# Parameters


class _Parameter:
    """A parameter, and what its annotation says about the type and the lengths."""

    def __init__(self, parameter):
        """Read a parameter of ``inspect``."""
        note = parameter.annotation
        self.name = parameter.name
        self.type = self.dims = None
        self.is_number = isinstance(note, (DType, TypeVar))
        if self.is_number:
            self.type = note
        elif isinstance(note, GenericAlias) and note.__origin__ is Array:
            self.type, *dims = note.__args__
            if not isinstance(self.type, TypeVar):
                self.type = dtype(self.type)
            if ... not in dims:
                self.dims = dims
            elif len(dims) > 1:
                raise TypeError("... stands for all axes, so it is alone")

    def get_facts(self):
        """Return what the core needs to find a compiled form: whether this is a number,
        whether its type is a parameter, and a bit for each dynamic length."""
        dynamic = sum(1 << i for i, n in enumerate(self.dims or ()) if type(n) is str)
        return self.is_number, isinstance(self.type, TypeVar), dynamic


class _Match:
    """What the type parameters and the names of lengths stand for in a call."""

    def __init__(self, get_size):
        """Use a function that gets what a name stands for, or None, and a length, and
        returns the length to use."""
        self.get_size = get_size
        self.types = {}
        self.sizes = {}

    def bind(self, parameter, value):
        """Let a type parameter stand for a type or a length, or check that it does."""
        old = self.types.setdefault(parameter, value)
        if old is not value and (DType in (type(old), type(value)) or not is_same(old, value)):
            raise TypeError(f"{parameter} stands for both {old} and {value}")
        limits = parameter.__bound__ or parameter.__constraints__
        if isinstance(value, DType) and limits:
            if value not in (limits if isinstance(limits, tuple) else (limits,)):
                raise TypeError(f"{parameter} cannot be {value}")

    def array(self, p, dtype, shape):
        """Check an array, and return its shape with the dynamic lengths."""
        if isinstance(p.type, TypeVar):
            self.bind(p.type, dtype)
        elif p.type not in (None, dtype) and not p.is_number:
            raise TypeError(f"'{p.name}' has the type {p.type}, not {dtype}")
        if p.dims is None:
            return shape
        if len(p.dims) != len(shape):
            raise TypeError(f"'{p.name}' has {len(p.dims)} axes, not {len(shape)}")
        out = []
        for want, n in zip(p.dims, shape):
            if type(want) is str:
                n = self.sizes[want] = self.get_size(self.sizes.get(want), n)
            elif isinstance(want, TypeVar):
                self.bind(want, n)
            elif not is_known(n) or want != n:
                raise ValueError(f"'{p.name}' has an axis with the length {want}, not {n}")
            out.append(n)
        return tuple(out)

    def number(self, p, x):
        """Return the type of a number."""
        if not isinstance(p.type, TypeVar):
            return p.type
        if p.type not in self.types:
            self.bind(p.type, _core._value(x).dtype)
        return self.types[p.type]

    def specialize(self, body):
        """Return a function whose type parameters have their values."""
        if not self.types or not isinstance(body, FunctionType):
            return body

        def replace(x):
            """Return the value of a type parameter, and anything else as it is."""
            return self.types.get(x, x) if isinstance(x, TypeVar) else x

        def copy(cell):
            """Return a cell with the value of the type parameter in it."""
            try:
                new = replace(cell.cell_contents)
            except ValueError:
                return cell
            return cell if new is cell.cell_contents else CellType(new)

        names = body.__globals__
        if any(replace(x) is not x for x in names.values()):
            names = {name: replace(x) for name, x in names.items()}
        cells = tuple(map(copy, body.__closure__ or ()))
        return FunctionType(body.__code__, names, body.__name__, None, cells)


def _new_size(old, n):
    """Return a new dynamic length for each name."""
    return old if old is not None else _core._length()


def _same_size(old, n):
    """Check that a name always stands for the same length."""
    if old is not None and not is_same(old, n):
        raise ValueError(f"a length is both {old} and {n}")
    return n


# Functions


class Function(_core._Function):
    """What ``kernel`` returns. There is one form for each combination of types, shapes
    and constants."""

    def __init__(self, body):
        """Wrap a function of Python, which runs at the first call."""
        functools.update_wrapper(self, body)
        self._signature = None

    def __repr__(self):
        """Return the name."""
        return f"<kernel {self.__name__}>"

    def compile(self, *args, **kwargs):
        """Compile for some arguments, and return this form."""
        return self._find(self._order(args, kwargs))

    def _order(self, args, kwargs):
        """Return the arguments of a call in the order of the parameters."""
        if self._signature is None:
            # The annotations may use names that come after the function.
            signature = inspect.signature(self.__wrapped__, eval_str=True)
            known = list(signature.parameters.values())
            if any(p.kind in (p.KEYWORD_ONLY, p.VAR_KEYWORD) for p in known):
                raise TypeError(f"{self.__name__}: only *args may come last")
            self._parameters = list(map(_Parameter, known))
            facts = tuple(p.get_facts() for p in self._parameters)
            has_out = "out" in signature.parameters
            self._setparams(bool(known and known[-1].kind == 2), has_out, facts)
            self._signature = signature
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return bound.args

    def _call(self, *args, **kwargs):
        """Run for arguments in any order. The core calls this."""
        out = None
        if "out" in kwargs and "out" not in inspect.signature(self.__wrapped__).parameters:
            out = kwargs.pop("out")
        args = self._order(args, kwargs)
        if not in_kernel():
            if not args:
                raise TypeError(f"{self.__name__}() needs an array")
            return self(*args) if out is None else self(*args, out=out)
        match = _Match(_same_size)
        for p, x in self._pair(args):
            if isinstance(x, Array):
                match.array(p, x.dtype, x.shape)
        values = [
            match.number(p, x)(x)
            if p.is_number and not isinstance(x, Array)
            else x
            for p, x in self._pair(args)
        ]
        # The axes that the body makes become those of its results, as in a launch.
        global _made
        outside, _made = _made, []
        try:
            result = match.specialize(self.__wrapped__)(*values)
            is_one = not isinstance(result, tuple)
            result = tuple(
                _core._bindown(x, _made) if isinstance(x, Array) else x
                for x in ((result,) if is_one else result)
            )
        finally:
            _made = outside
        if out is None:
            return result[0] if is_one else result
        for place, x in zip((out,) if is_one else out, result, strict=True):
            place[...] = x
        return out

    def _pair(self, args):
        """Return each argument with its parameter."""
        last = len(self._parameters) - 1
        return [(self._parameters[min(i, last)], x) for i, x in enumerate(args)]

    def _build(self, *args):
        """Return the compiled form for some arguments. The core calls this."""
        devices = [x.device for x in args if isinstance(x, Array) and x.device]
        if not devices:
            raise TypeError(f"{self.__name__}() needs an array of a device")
        device = devices[0]
        for other in devices[1:]:
            _core._samedevice(device, other)
        shapes = [x.shape if isinstance(x, Array) else None for x in args]
        types = [x.dtype if isinstance(x, Array) else None for x in args]

        # An array that the body uses, or results after variables, need another try,
        # as arguments come first.
        captures, results = [], []
        for _ in range(100):
            _core._begin(device, self.__name__, captures)
            try:
                return self._trace(args, types, shapes, results)
            except _core._Retry as retry:
                captures += retry.args
            finally:
                _core._end()
        raise RuntimeError(f"{self.__name__}() uses other arrays each time that it runs")

    def _trace(self, args, types, shapes, results):
        """Run the body once, and compile what it added to the open kernel."""
        match = _Match(_new_size)
        pairs = self._pair(args)
        values, slots, numbers = list(args), [None] * len(args), []
        for i, (p, x) in enumerate(pairs):
            if shapes[i] is not None:
                shape = match.array(p, types[i], shapes[i])
                values[i] = _core._argument(types[i].code, shape)
                slots[i] = 0
            elif p.is_number:
                numbers.append(i)
        if numbers:
            bits = _core._argument(dtype("i64").code, len(numbers))
            for n, i in enumerate(numbers):
                p, x = pairs[i]
                if not isinstance(x, (int, float)):
                    raise TypeError(f"'{p.name}' is a number, not {type(x).__name__}")
                kind = match.number(p, x)
                slots[i] = kind.code
                values[i] = kind(bits[n].bitcast("f64") if kind.is_float else bits[n])
        places = [_core._argument(*facts) for facts in results]

        _made.clear()
        out = match.specialize(self.__wrapped__)(*values)
        is_one = not isinstance(out, tuple)
        out = [bind(_core._value(x)) for x in ((out,) if is_one else out) if x is not None]
        if not places:
            results += [(x.dtype.code, x.shape) for x in out]
            places = [_core._argument(*facts) for facts in results]
        for place, x in zip(places, out):
            place[...] = x
        slots = tuple(x for x in slots if x is not None)
        return _core._compile(slots, len(places), is_one)


def kernel(body):
    """Turn a function into a kernel, which stores into its arguments, returns new
    arrays, or both. A single result is computed when it is needed, like those of
    operators, so that kernels become a part of each other."""
    return Function(body)
