"""Builds the wheel of one platform, with everything that makes it fast.

    LLVM_SYS_231_PREFIX=<prefix> python ci/wheel.py <target> [--tag <tag>] [--no-pgo]

The standard library of Rust is compiled too, so that it is optimized together with Yo.
The module is built twice: the first one records what the examples of the documentation
do, and the second is optimized for that. A machine that cannot run the target leaves
that out with `--no-pgo`.

It needs nightly Rust with `rust-src` and `llvm-tools`, and maturin.
"""

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import venv

ROOT = pathlib.Path(__file__).resolve().parents[1]


def rust(target: str) -> list[str]:
    """Returns the flags that a platform needs."""
    if target.endswith("-msvc"):
        # Python does not bring the library of C++, so the module contains it.
        return ["-Ctarget-feature=+crt-static"]

    if target.endswith("-musl"):
        return ["-Ctarget-feature=-crt-static"]

    return []


def build(target: str, tag: str | None, flags: list[str], out: pathlib.Path) -> pathlib.Path:
    """Builds a wheel into an empty folder."""
    shutil.rmtree(out, ignore_errors=True)
    command = ["maturin", "build", "--locked", "--profile", "python", "--target", target]
    command += ["--out", str(out), "-Z", "build-std=std,panic_unwind"]
    if tag:
        command += ["--compatibility", tag]

    env = os.environ | {
        "RUSTUP_TOOLCHAIN": "nightly",
        "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(rust(target) + flags),
    }
    subprocess.run(command, cwd=ROOT, env=env, check=True)

    return next(out.glob("*.whl"))


def profdata() -> pathlib.Path:
    """Returns the tool of the toolchain, as profiles depend on the version of LLVM."""
    ask = ["rustc", "+nightly", "--print", "target-libdir"]
    lib = subprocess.run(ask, capture_output=True, text=True, check=True).stdout.strip()
    name = "llvm-profdata" + (".exe" if sys.platform == "win32" else "")

    return pathlib.Path(lib).with_name("bin") / name


def train(wheel: pathlib.Path, folder: pathlib.Path) -> pathlib.Path:
    """Runs the examples of the documentation, and returns the profile."""
    venv.create(folder / "venv", with_pip=True)
    python = folder / "venv" / ("Scripts" if sys.platform == "win32" else "bin") / "python"
    subprocess.run([python, "-m", "pip", "install", "-q", wheel], check=True)

    raw = folder / "raw"
    env = os.environ | {"LLVM_PROFILE_FILE": str(raw / "%m_%p.profraw")}
    subprocess.run([python, ROOT / "python" / "tests" / "train.py"], env=env, check=True)

    out = folder / "yo.profdata"
    subprocess.run([profdata(), "merge", "-o", out, raw], check=True)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="the target as Rust names it")
    parser.add_argument("--tag", help="the oldest system that the wheel is for")
    parser.add_argument("--no-pgo", action="store_true")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        folder, flags = pathlib.Path(name), []

        if not args.no_pgo:
            first = build(args.target, None, [f"-Cprofile-generate={folder / 'raw'}"], folder / "first")
            flags = [f"-Cprofile-use={train(first, folder)}"]

        print(build(args.target, args.tag, flags, ROOT / "dist"))


if __name__ == "__main__":
    main()
