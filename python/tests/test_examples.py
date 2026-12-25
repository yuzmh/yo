"""The examples run."""

import pathlib
import re
import subprocess
import sys
import tempfile

from test_docs import parses

EXAMPLES = pathlib.Path(__file__).parents[1] / "examples"


def output(name):
    done = subprocess.run(
        [sys.executable, EXAMPLES / name], check=True, capture_output=True, text=True
    )

    return done.stdout


def test_examples():
    assert "kernel add" in output("add.py")
    assert "[2.0, 4.0, 6.0, 8.0]" in output("matmul.py")
    assert "True Stats(" in output("blur.py")
    assert "[168]" in output("primes.py")
    assert "[(0, 0), (0, 8), (8, 0)]" in output("kmeans.py")


def test_readme():
    """The blocks of Python in the README form one program."""
    text = (EXAMPLES.parents[1] / "README.md").read_text()
    blocks = re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)
    assert blocks

    # Python 3.11 lacks the syntax of type parameters.
    blocks = [block for block in blocks if parses([block])]

    # Kernels with loops need a file, as Yo reads their source.
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "readme.py"
        path.write_text("\n".join(blocks))

        output(path)
