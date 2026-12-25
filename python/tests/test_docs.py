"""The Python blocks of the documentation run.

The blocks of one page form one program, in their order, which runs as a file of its
own: Yo reads the source of kernels, so `exec` would not do. A block that cannot run is
marked by an HTML comment before it, `<!-- skip: reason -->`.
"""

import pathlib
import re
import subprocess
import sys
import tempfile

DOCS = pathlib.Path(__file__).parents[2] / "docs"

#: A fenced block of Python, with the comment before it if it has one.
BLOCK = re.compile(
    r"(?:<!-- skip: (?P<skip>[^>]*?) -->\n+)?^(?P<indent> *)```python\n(?P<code>.*?)^(?P=indent)```$",
    re.M | re.S,
)


def pages():
    """Returns each page with its program and the blocks that are skipped."""
    for path in sorted(DOCS.rglob("*.md")):
        text = path.read_text()
        blocks = list(BLOCK.finditer(text))
        if not blocks:
            continue

        program, skipped = [], []
        for m in blocks:
            code = dedent(m.group("code"), len(m.group("indent")))
            if m.group("skip"):
                skipped.append(m.group("skip"))
            else:
                program.append(code)

        yield path.relative_to(DOCS), program, skipped


def dedent(code, width):
    """Removes the indentation of a block that sits in a list or a tab."""
    if width == 0:
        return code

    return "".join(line[width:] for line in code.splitlines(keepends=True))


def parses(program):
    """Returns whether this version of Python has the syntax of a page.

    Type parameters are new in Python 3.12. Errors for newer versions show in the run.
    """
    if sys.version_info >= (3, 12):
        return True

    try:
        compile("\n\n".join(program), "page", "exec")
    except SyntaxError:
        return False

    return True


def run(name, program):
    """Runs the blocks of one page as a file, and returns the error text if any."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "page.py"
        path.write_text("\n\n".join(program) + "\n")

        done = subprocess.run(
            [sys.executable, str(path)],
            cwd=folder,
            capture_output=True,
            text=True,
            timeout=600,
        )

    if done.returncode:
        return f"{name} ended with {done.returncode}:\n{done.stderr}"

    return None


def test_docs():
    """Every page's Python blocks run without an error."""
    failed, ran, skipped = [], 0, 0

    for name, program, skip in pages():
        skipped += len(skip)
        if not program:
            continue

        if not parses(program):
            skipped += len(program)
            continue

        ran += len(program)
        error = run(name, program)
        if error:
            failed.append(error)

    print(f"{ran} blocks ran, {skipped} skipped")
    assert not failed, "\n".join(failed)
