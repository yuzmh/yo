"""Functions of arrays whose names are those of the language, too."""

from __future__ import annotations

from typing import TYPE_CHECKING

from yothon._yo import Array, _pick

if TYPE_CHECKING:
    from yothon._yo import _Other


def min(x: Array, y: _Other) -> Array:
    """Returns the lesser of the elements of two arrays, or of an array and a number."""
    return _pick(x, y, True)


def max(x: Array, y: _Other) -> Array:
    """Returns the greater of the elements of two arrays, or of an array and a number."""
    return _pick(x, y, False)
