#!/bin/sh
# Tests the wheel of `dist` in a container with only Python.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)

python3 -m venv /tmp/test
. /tmp/test/bin/activate
pip install -q numpy "$root"/dist/*.whl

export PYTHONDONTWRITEBYTECODE=1
YO_DEVICE=ref python "$root/python/tests/run.py" --jobs "$(nproc)"
YO_DEVICE=cpu python "$root/python/tests/run.py" --jobs "$(nproc)"
