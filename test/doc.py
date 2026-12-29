"""Run the examples of the documentation.

python test/doc.py DEVICE PAGE

The blocks in Python of a page are one program. Each block in C or C++ is one of its own:
a whole program, functions that only have to compile, or a part of main() with an open
context c. A block after "<!-- skip -->" is left out. The variables CC, CXX and YO_LIB
name the compilers and the folder of the library.
"""

import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = re.compile(r"(<!-- skip -->\n+)?^```(\w+)\n(.*?)^```", re.S | re.M)

# A name at the start of a line, a list of parameters, and a brace: a function.
FUNCTION = re.compile(r"^\w+ \([^;]*?\)\n\{", re.M)

HEAD = """#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <yo.h>
"""

MAIN = """
int
main (void)
{
yo_ctx_t *c = yo_open ("%s");

if (!c)
    return puts (yo_lasterr ()), 1;

{
%s
}

yo_close (c);

return 0;
}
"""


def wrap(code, device):
    """Return a whole program for a block, and whether it can run."""
    if "\nmain (" in code:
        return code.replace('yo_open ("cpu")', f'yo_open ("{device}")'), True
    if FUNCTION.search(code):
        return HEAD + code, False
    return HEAD + MAIN % (device, code), True


def build(code, language, folder, runs):
    """Compile a program, and return how to run it."""
    is_c = language == "c"
    compiler = shlex.split(os.environ.get("CC" if is_c else "CXX", "cc" if is_c else "c++"))
    source, program = folder / f"a.{'c' if is_c else 'cc'}", folder / "a"
    lib = os.environ.get("YO_LIB", str(ROOT / "build"))
    source.write_text(code)
    command = [*compiler, "-std=c17" if is_c else "-std=c++17", "-Wall", "-Wextra", "-Werror"]
    command += ["-Wno-unused", f"-I{ROOT}/include", str(source), "-o", str(program)]
    command += [f"-L{lib}", "-lyo", "-lm", "-lpthread", f"-Wl,-rpath,{lib}"] if runs else ["-c"]
    subprocess.run(command, check=True)
    return [str(program)]


def main(device, page):
    """Run all examples of a page."""
    python, others = [], []
    for skip, language, code in BLOCK.findall(Path(page).read_text()):
        if skip:
            continue
        if language == "python":
            python.append(code)
        elif language in ("c", "cpp"):
            others.append((language, *wrap(code, device)))
    if python:
        code = "\n".join(python).replace('yo.device("cpu"', f'yo.device("{device}"', 1)
        subprocess.run([sys.executable, "-c", code], check=True)
    with tempfile.TemporaryDirectory() as name:
        for language, code, runs in others:
            program = build(code, language, Path(name), runs)
            if runs:
                subprocess.run(program, check=True, timeout=120)
    print(f"{page}: {len(python)} blocks in Python, {len(others)} in C")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except subprocess.CalledProcessError as error:
        sys.exit(f"{sys.argv[2]}: {error}"[:300])
