#!/bin/sh
# Builds in the container of a platform:
#
#     ci/linux.sh llvm|wheel <target> <tag>
#
# LLVM goes to `target/llvm`, and wheels to `dist`. The images are those of manylinux
# and musllinux.
set -eu

step=$1 target=$2 tag=$3
root=$(cd "$(dirname "$0")/.." && pwd)
export LLVM_SYS_231_PREFIX="$root/target/llvm"

/opt/python/cp312-cp312/bin/python -m venv /tmp/tools
. /tmp/tools/bin/activate
pip install -q cmake ninja 'maturin[patchelf]>=1.16,<2'

if [ "$step" = llvm ]; then
    exec python "$root/ci/llvm.py" "$LLVM_SYS_231_PREFIX"
fi

curl -fsSL --retry 5 https://sh.rustup.rs | sh -s -- -y -q --profile minimal \
    --default-toolchain nightly --component rust-src --component llvm-tools --target "$target"
. "$HOME/.cargo/env"

exec python "$root/ci/wheel.py" "$target" --tag "$tag"
