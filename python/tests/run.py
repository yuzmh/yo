"""Runs the tests without pytest: `python python/tests/run.py [--jobs N] [word ...]`.

With words, only tests whose names contain one of them run. With several jobs, processes
share the tests. One that crashes ends its process, and a new one takes the next test.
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
from queue import SimpleQueue


#: Begins the line that follows the output of a test.
DONE = "\0done "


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


def serve() -> None:
    """Runs the tests whose names come through the standard input, and tells how each went."""
    tests = collect([])

    for line in sys.stdin:
        name = line.strip()
        passed = run(name, tests[name])
        print(f"{DONE}{passed}", flush=True)


def spawn() -> subprocess.Popen:
    """Starts a process that serves."""
    return subprocess.Popen(
        [sys.executable, "-X", "faulthandler", __file__, "--serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )


def ask(workers: SimpleQueue, name: str) -> bool:
    """Has a test run in a free process, and returns whether it passed."""
    worker = workers.get() or spawn()
    worker.stdin.write(name + "\n")
    worker.stdin.flush()
    text = []

    for line in worker.stdout:
        if line.startswith(DONE):
            workers.put(worker)
            print("".join(text).rstrip(), flush=True)

            return line == f"{DONE}True\n"
        text.append(line)

    # The process has ended.
    workers.put(None)
    print(f"FAIL {name}: exit code {worker.wait()}\n{''.join(text).rstrip()}", flush=True)

    return False


def share(names: list[str], jobs: int) -> list[bool]:
    """Runs tests in several processes, and returns which passed."""
    workers = SimpleQueue()
    for _ in range(jobs):
        workers.put(None)

    with ThreadPoolExecutor(jobs) as pool:
        passed = list(pool.map(lambda name: ask(workers, name), names))

    while not workers.empty():
        if worker := workers.get():
            worker.stdin.close()
            worker.wait()

    return passed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--serve", action="store_true", help="run the tests that the input names")
    parser.add_argument("words", nargs="*")
    args = parser.parse_args()

    if args.serve:
        serve()
        return 0

    tests = collect(args.words)
    if args.jobs > 1:
        passed = share(list(tests), args.jobs)
    else:
        passed = [run(name, test) for name, test in tests.items()]

    failed = [name for name, ok in zip(tests, passed) if not ok]
    print(f"\n{len(tests) - len(failed)} passed, {len(failed)} failed")
    for name in failed:
        print(f"  {name}")

    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
