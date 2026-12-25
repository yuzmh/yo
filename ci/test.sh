#!/bin/sh
# Tests the wheel of `dist` in a container with only Python, which may be emulated.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)

# Debian has NumPy for processors that PyPI may lack.
if ! command -v python3 > /dev/null; then
    apt-get -qq update
    apt-get -qq install -y --no-install-recommends python3-numpy python3-venv > /dev/null
fi

python3 -m venv --system-site-packages /tmp/test
. /tmp/test/bin/activate
python -c 'import numpy' 2> /dev/null || pip install -q numpy
pip install -q "$root"/dist/*.whl

export PYTHONDONTWRITEBYTECODE=1
YO_DEVICE=ref python "$root/python/tests/run.py" --jobs "$(nproc)"
YO_DEVICE=cpu python "$root/python/tests/run.py" --jobs "$(nproc)"
