"""Fast kernels in Python.

``yothon.device`` opens a device, which holds arrays and runs kernels. ``yothon.lang`` is the
language that kernels are written in. ``yothon.tune`` finds the constants with which a
kernel runs fastest.

An ``Array`` also computes on its own, with operators and methods as in NumPy. See its
documentation for how that becomes kernels.
"""

from yothon import lang
from yothon._yo import (
    Array,
    Device,
    Error,
    Tuned,
    concatenate,
    device,
    split,
    stack,
    tune,
    where,
)
from yothon.func import max, min

__all__ = [
    "Array",
    "Device",
    "Error",
    "Tuned",
    "concatenate",
    "device",
    "lang",
    "max",
    "min",
    "split",
    "stack",
    "tune",
    "where",
]
__version__ = "0.1.0"
