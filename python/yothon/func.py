"""Functions of several arrays. Those of one array are its methods."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from yothon._yo import Array, _concatenate, _pick, _stack


def where(condition: Array, a: Any, b: Any) -> Array:
    """Returns the elements of ``a`` where the condition is true, else those of ``b``."""
    return condition.where(a, b)


def min(x: Array, y: Any) -> Array:
    """Returns the lesser of the elements of two arrays, or of an array and a number."""
    return _pick(x, y, True)


def max(x: Array, y: Any) -> Array:
    """Returns the greater of the elements of two arrays, or of an array and a number."""
    return _pick(x, y, False)


def concatenate(arrays: Sequence[Array], axis: int = 0) -> Array:
    """Puts arrays one after another along an axis."""
    return _concatenate(arrays, axis)


def stack(arrays: Sequence[Array], axis: int = 0) -> Array:
    """Puts arrays of one shape together along a new axis."""
    return _stack(arrays, axis)


def split(array: Array, parts: int | Sequence[int], axis: int = 0) -> list[Array]:
    """Cuts an array along an axis, into equal parts or before the given positions.

    The parts share the memory of the array.
    """
    if not -array.ndim <= axis < array.ndim:
        raise ValueError(f"there is no axis {axis} among {array.ndim}")
    axis %= array.ndim
    extent = array.shape[axis]

    if isinstance(parts, int):
        if parts < 1 or extent % parts:
            raise ValueError(f"{extent} elements have no {parts} equal parts")
        parts = range(extent // parts, extent, extent // parts) if extent else [0] * (parts - 1)

    before = (slice(None),) * axis
    ends = [0, *parts, extent]

    return [array[(*before, slice(a, b))] for a, b in zip(ends, ends[1:])]
