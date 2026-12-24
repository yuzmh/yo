"""Kernels in Python for CPUs and Vulkan devices.

``yo.device`` opens a device, which holds arrays and runs kernels. ``yo.lang`` is the
language that kernels are written in. ``yo.tune`` finds the constants with which a
kernel runs fastest.
"""

from yo import lang
from yo._yo import Array, Device, Error, device
from yo.tune import Tuned, tune

__all__ = ["Array", "Device", "Error", "Tuned", "device", "lang", "tune"]
__version__ = "0.1.0"
