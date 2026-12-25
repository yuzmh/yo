"""Functions of several arrays. Those of one array are its methods."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from yothon._yo import Array, _concatenate, _pick, _split, _stack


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
    return _split(array, parts if isinstance(parts, int) else list(parts), axis)
