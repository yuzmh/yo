"""Builds the LLVM that wheels contain: static libraries for one processor.

    python ci/llvm.py <prefix> [--cross riscv64]

Packages of LLVM have all targets, need other libraries, and exist for few platforms.
This one has what Yo uses. It needs CMake, Ninja and a C++ compiler. With `--cross`, the
compiler of that processor and QEMU, which runs its `llvm-config`.
"""

import argparse
import hashlib
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

VERSION = "23.1.7"
SHA256 = "dad1251bcc0b96000c6dc68097b571b7de9794cb77c30c0adbd35d297de6923c"
URL = (
    "https://github.com/llvm/llvm-project/releases/download/"
    f"llvmorg-{VERSION}/llvm-project-{VERSION}.src.tar.xz"
)

#: The parts of the source that the build reads.
PARTS = ("llvm", "cmake", "third-party", "libc")

#: Each processor, as LLVM names its target.
TARGETS = {
    "x86_64": "X86",
    "amd64": "X86",
    "aarch64": "AArch64",
    "arm64": "AArch64",
    "riscv64": "RISCV",
    "ppc64le": "PowerPC",
}

#: The names that compilers and Rust give to a processor, where they differ.
GNU = {"ppc64le": "powerpc64le"}

OFF = (
    "LLVM_BUILD_UTILS",
    "LLVM_ENABLE_ASSERTIONS",
    "LLVM_ENABLE_BINDINGS",
    "LLVM_ENABLE_LIBEDIT",
    "LLVM_ENABLE_LIBXML2",
    "LLVM_ENABLE_ZLIB",
    "LLVM_ENABLE_ZSTD",
    "LLVM_INCLUDE_BENCHMARKS",
    "LLVM_INCLUDE_DOCS",
    "LLVM_INCLUDE_EXAMPLES",
    "LLVM_INCLUDE_TESTS",
)


def fetch(folder: pathlib.Path) -> pathlib.Path:
    """Downloads the source, checks it, and unpacks what the build reads."""
    archive = folder / "llvm.tar.xz"
    print(f"fetching {URL}", flush=True)
    urllib.request.urlretrieve(URL, archive)

    with archive.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != SHA256:
        sys.exit(f"the source of LLVM has the wrong hash: {found}")

    def wanted(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo | None:
        parts = member.name.split("/")
        needless = len(parts) > 2 and (parts[1] not in PARTS or parts[2] in ("test", "docs"))

        return None if needless else tarfile.data_filter(member, path)

    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter=wanted)
    archive.unlink()

    return folder / f"llvm-project-{VERSION}.src" / "llvm"


def options(prefix: pathlib.Path, cross: str | None) -> dict[str, str]:
    """Returns the settings of CMake."""
    machine = cross or platform.machine().lower()

    out = dict.fromkeys(OFF, "OFF") | {
        "CMAKE_BUILD_TYPE": "Release",
        "CMAKE_INSTALL_PREFIX": prefix.as_posix(),
        "LLVM_TARGETS_TO_BUILD": TARGETS[machine],
        "LLVM_DISTRIBUTION_COMPONENTS": "llvm-config;llvm-headers;llvm-libraries",
    }

    if sys.platform == "win32":
        # Python does not bring the library of C++, so wheels contain it.
        out["CMAKE_MSVC_RUNTIME_LIBRARY"] = "MultiThreaded"

    if cross:
        gnu = GNU.get(cross, cross)
        out |= {
            "CMAKE_SYSTEM_NAME": "Linux",
            "CMAKE_SYSTEM_PROCESSOR": cross,
            "CMAKE_C_COMPILER": f"{gnu}-linux-gnu-gcc",
            "CMAKE_CXX_COMPILER": f"{gnu}-linux-gnu-g++",
            "LLVM_HOST_TRIPLE": f"{gnu}-unknown-linux-gnu",
        }

    return out


def emulate(prefix: pathlib.Path, cross: str) -> None:
    """Lets the build machine run the `llvm-config` of another processor."""
    config = prefix / "bin" / "llvm-config"
    real = config.with_name("llvm-config.real")
    config.rename(real)

    config.write_text(
        f'#!/bin/sh\nexec qemu-{cross} -L /usr/{GNU.get(cross, cross)}-linux-gnu "{real}" "$@"\n'
    )
    config.chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prefix", type=pathlib.Path)
    parser.add_argument("--cross", choices=["ppc64le", "riscv64"])
    args = parser.parse_args()
    prefix = args.prefix.resolve()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        source = fetch(pathlib.Path(folder))
        build = pathlib.Path(folder) / "build"
        settings = [f"-D{k}={v}" for k, v in options(prefix, args.cross).items()]
        jobs = os.environ.get("JOBS", str(os.cpu_count()))

        subprocess.run(["cmake", "-G", "Ninja", "-S", source, "-B", build, *settings], check=True)
        shutil.rmtree(prefix, ignore_errors=True)
        subprocess.run(["ninja", "-C", build, "-j", jobs, "install-distribution"], check=True)

    if args.cross:
        emulate(prefix, args.cross)


if __name__ == "__main__":
    main()
