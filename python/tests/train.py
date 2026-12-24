"""Shows the compiler typical kernels, for `maturin build --pgo`.

These are the examples of the documentation. Maturin runs this in an environment without
NumPy, so the pages that need it are left out.
"""

import sys

from test_docs import pages, run


def main() -> int:
    errors = []

    for name, program, _ in pages():
        if program and not any("numpy" in block for block in program):
            error = run(name, program)
            errors += [error] if error else []

    print("\n".join(errors))

    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
