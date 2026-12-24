"""Runs the tests without pytest: `python python/tests/run.py [word ...]`.

With words, only tests whose names contain one of them run.
"""

import importlib
import pathlib
import sys
import time
import traceback


def main() -> int:
    here = pathlib.Path(__file__).parent
    sys.path.insert(0, str(here))
    words = sys.argv[1:]
    passed, failed = 0, []

    for file in sorted(here.glob("test_*.py")):
        module = importlib.import_module(file.stem)
        tests = {k: v for k, v in vars(module).items() if k.startswith("test_") and callable(v)}

        for name, test in tests.items():
            full = f"{file.stem}.{name}"
            if words and not any(word in full for word in words):
                continue

            start = time.perf_counter()
            try:
                test()
            except BaseException as e:
                if isinstance(e, KeyboardInterrupt):
                    raise
                failed.append(full)
                print(f"FAIL {full}")
                traceback.print_exc()
            else:
                passed += 1
                print(f"ok   {full} ({time.perf_counter() - start:.2f} s)")

    print(f"\n{passed} passed, {len(failed)} failed")
    for name in failed:
        print(f"  {name}")

    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
