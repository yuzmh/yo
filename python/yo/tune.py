"""Search for the constants with which a kernel runs fastest."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

from yo._yo import Array, Kernel

#: The time that one measurement takes at least, as clocks and launches vary.
_LEAST = 2e-3


class Tuned(NamedTuple):
    """The result of :func:`tune`."""

    #: The fastest constants by name.
    constants: dict[str, Any]
    #: The time of one launch with them.
    seconds: float
    #: All constants that were tried with their times, the fastest first.
    trials: list[tuple[dict[str, Any], float]]


def tune(
    kernel: Kernel,
    grid: int | tuple[int, ...] | Callable[..., int | tuple[int, ...]],
    args: Sequence[Any],
    *,
    repeat: int = 5,
    **constants: Iterable[Any],
) -> Tuned:
    """Launches a kernel with each combination of constants, and returns the fastest.

    ``constants`` has the choices for each name. ``grid`` may be a function of them, as
    larger groups mostly need fewer of them. Each combination runs ``repeat`` times
    after a first launch that compiles it, and its least time counts. The kernel
    writes its results as always.

        best = yo.tune(add, lambda B: n // B, (a, b, y), B=[64, 128, 256])
        add[n // best.constants["B"]](a, b, y, **best.constants)
    """
    if repeat < 1:
        raise ValueError("repeat is at least 1")
    device = next((a.device for a in args if isinstance(a, Array)), None)
    if device is None:
        raise TypeError("a launch needs an array, which tells the device")

    trials = []
    for choice in itertools.product(*constants.values()):
        named = dict(zip(constants, choice))
        launch = kernel[grid(**named) if callable(grid) else grid]

        def run(count: int) -> float:
            start = time.perf_counter()
            for _ in range(count):
                launch(*args, **named)
            device.sync()

            return time.perf_counter() - start

        run(1)
        # Enough launches to be measured well.
        count = 1
        while (seconds := run(count)) < _LEAST:
            count *= max(2, min(100, int(_LEAST / max(seconds, 1e-7))))

        best = min(seconds, *(run(count) for _ in range(repeat - 1))) / count
        trials.append((named, best))

    if not trials:
        raise ValueError("there are no constants to try")
    trials.sort(key=lambda trial: trial[1])

    return Tuned(*trials[0], trials)
