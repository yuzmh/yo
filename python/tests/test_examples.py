"""The examples run."""

import pathlib
import subprocess
import sys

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
