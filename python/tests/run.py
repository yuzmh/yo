"""Runs the tests without pytest: `python python/tests/run.py [--jobs N] [word ...]`.

With words, only tests whose names contain one of them run. With several jobs, each test
has a process of its own, so that one that crashes does not hide the others.
"""

import argparse
import importlib
import pathlib
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor


def collect(words: list[str]) -> dict[str, Callable[[], None]]:
    """Returns the tests by their full names."""
    here = pathlib.Path(__file__).parent
    sys.path.insert(0, str(here))
    out = {}

    for file in sorted(here.glob("test_*.py")):
        module = importlib.import_module(file.stem)

        for name, test in vars(module).items():
            full = f"{file.stem}.{name}"
            if not name.startswith("test_") or not callable(test):
                continue
            if not words or any(word in full for word in words):
                out[full] = test

    return out


def run(name: str, test: Callable[[], None]) -> bool:
    """Runs a test here, and returns whether it passed."""
    start = time.perf_counter()

    try:
        test()
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        print(f"FAIL {name}", flush=True)
        traceback.print_exc()

        return False

    print(f"ok   {name} ({time.perf_counter() - start:.2f} s)", flush=True)

    return True


def spawn(name: str) -> bool:
    """Runs a test in a process of its own, and returns whether it passed."""
    done = subprocess.run(
        [sys.executable, "-X", "faulthandler", __file__, "--one", name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    text = done.stdout.rstrip()
    if done.returncode and f"FAIL {name}" not in text:
        text = f"FAIL {name}: exit code {done.returncode}\n{text}"
    print(text, flush=True)

    return not done.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--one", help="the full name of a single test")
    parser.add_argument("words", nargs="*")
    args = parser.parse_args()

    if args.one:
        module, name = args.one.split(".")
        sys.path.insert(0, str(pathlib.Path(__file__).parent))
        test = getattr(importlib.import_module(module), name)

        return not run(args.one, test)

    tests = collect(args.words)
    if args.jobs > 1:
        with ThreadPoolExecutor(args.jobs) as pool:
            passed = list(pool.map(spawn, tests))
    else:
        passed = [run(name, test) for name, test in tests.items()]

    failed = [name for name, ok in zip(tests, passed) if not ok]
    print(f"\n{len(tests) - len(failed)} passed, {len(failed)} failed")
    for name in failed:
        print(f"  {name}")

    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
