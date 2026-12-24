#!/bin/sh
# Builds in the container of a platform:
#
#     ci/linux.sh llvm|wheel <target> <tag>
#
# LLVM goes to `target/llvm`, and wheels to `dist`. The images of manylinux and musllinux
# build for themselves, and Ubuntu builds for processors that have no fast machines.
set -eu

step=$1 target=$2 tag=$3
root=$(cd "$(dirname "$0")/.." && pwd)
export LLVM_SYS_231_PREFIX="$root/target/llvm"

case $target in
    riscv64gc-*) cross=riscv64 gnu=riscv64-linux-gnu ;;
    powerpc64le-*) cross=ppc64le gnu=powerpc64le-linux-gnu ;;
    *) cross='' gnu='' ;;
esac

if [ -n "$cross" ]; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get -qq update
    apt-get -qq install -y --no-install-recommends \
        ca-certificates curl g++ "g++-$(echo $gnu | tr _ -)" git python3-venv qemu-user > /dev/null
    python=python3
else
    python=/opt/python/cp312-cp312/bin/python
fi

$python -m venv /tmp/tools
. /tmp/tools/bin/activate
pip install -q cmake ninja 'maturin[patchelf]>=1.16,<2'

if [ "$step" = llvm ]; then
    exec python "$root/ci/llvm.py" "$LLVM_SYS_231_PREFIX" ${cross:+--cross "$cross"}
fi

curl -fsSL --retry 5 https://sh.rustup.rs | sh -s -- -y -q --profile minimal \
    --default-toolchain nightly --component rust-src --component llvm-tools --target "$target"
. "$HOME/.cargo/env"

if [ -n "$cross" ]; then
    name=$(echo "$target" | tr a-z- A-Z_)
    export "CARGO_TARGET_${name}_LINKER=$gnu-gcc"
fi

exec python "$root/ci/wheel.py" "$target" --tag "$tag" ${cross:+--no-pgo}
