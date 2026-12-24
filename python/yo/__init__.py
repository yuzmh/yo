"""Kernels in Python for CPUs and Vulkan devices.

``yo.device`` opens a device, which holds arrays and runs kernels. ``yo.lang`` is the
language that kernels are written in. ``yo.tune`` finds the constants with which a
kernel runs fastest.

An ``Array`` also computes on its own, with operators and methods as in NumPy. See its
documentation for how that becomes kernels.
"""

from yo import lang
from yo._yo import Array, Device, Error, Tuned, device, tune
from yo.func import concatenate, split, stack, where

__all__ = [
    "Array",
    "Device",
    "Error",
    "Tuned",
    "concatenate",
    "device",
    "lang",
    "split",
    "stack",
    "tune",
    "where",
]
__version__ = "0.1.0"
