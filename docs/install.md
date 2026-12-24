# Install

Each [release](https://github.com/yuzmh/yo/releases) has wheels for Linux, macOS and
Windows. They contain LLVM, and need only Python 3.11 or newer. Download the one of your
platform, and install it:

```sh
pip install yothon-0.1.0-<platform>.whl
```

The rest of this page is about building Yo from its source.

## Requirements

| Needed for            | What                                                                 |
|-----------------------|----------------------------------------------------------------------|
| building              | Rust 1.95 or newer, with Cargo                                        |
| CPU kernels           | LLVM 23 with its headers and `llvm-config`                             |
| the Python package    | Python 3.11 or newer, and `maturin` 1.9 or newer                      |
| arrays and NumPy      | `numpy`, optional: arrays can be made from lists without it           |

Cargo fetches [LLVR](https://github.com/yuzmh/llvr), the interface to LLVM, by itself.

`.cargo/config.toml` sets `LLVM_SYS_231_PREFIX` to `/usr`. If the first `llvm-config`
in `PATH` belongs to another LLVM version, export the prefix of LLVM 23 before you
build. An exported variable takes precedence over the file.

## Build the Python package

Create a virtual environment, install the build tool and NumPy, and build the
extension into it:

```sh
python -m venv .venv
. .venv/bin/activate
pip install "maturin[patchelf]" numpy
maturin develop
```

`maturin develop` builds the package `yothon` of the folder `python/` in place, quickly and
with little optimization. The compiled module is `yothon._yo`. For benchmarks, build it with
everything that makes it fast:

```sh
maturin develop --profile python
```

The profile `python` is `release`, but a panic of the Rust code becomes a Python exception
and does not end the process. So `--release` is refused here.

To build a wheel that you can install elsewhere, run:

```sh
maturin build --pgo
pip install target/wheels/yothon-0.1.0-*.whl
```

With `--pgo`, maturin builds the module twice. The first one runs the examples of this
documentation, and the second is optimized for what they did, which makes the optimizer of
Yo about 15% faster. This needs `llvm-profdata` in `PATH`; leave `--pgo` out if you do not
have it.

Check the installation with a kernel on the reference device. It is slow, but it
reports most mistakes:

```python
import yothon as yo

dev = yo.device("ref")
print(dev.name, dev.kind)
assert dev.ones(4).tolist() == [1.0, 1.0, 1.0, 1.0]
```

## Use the crates from Rust

The Rust crates are in `crates/`. Their names begin with `yo-`, and the crate `yo`
is the one to start with. From another Cargo project, depend on them by their repository:

```toml
[dependencies]
yo = { git = "https://github.com/yuzmh/yo" }
yo-yl = { git = "https://github.com/yuzmh/yo" }
```

Cargo takes profiles only from your own project. These are the settings that Yo uses for
programs in Rust, where a panic ends the process:

```toml
[profile.release]
codegen-units = 1
lto = "fat"
panic = "abort"
```

They speed up the compiler of Yo and launches. The code of kernels comes from LLVM, and
depends on the [level](python/devices.md#levels) alone.

Kernels are built with `yo-yl`, which holds the builder and the types of Yolang.
The build of `yo` needs LLVM 23 as above.

Run the tests of the workspace from its root:

```sh
cargo test --workspace
```


## Caches

Yo keeps compiled CPU code on disk. They go to
`$XDG_CACHE_HOME/yo`, or to `$HOME/.cache/yo` if `XDG_CACHE_HOME` is not set to an
absolute path. On Windows without these variables it is `%LOCALAPPDATA%/yo`. See [How it works](how/backends.md#caches) for what is kept.
