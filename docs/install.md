# Install

## Requirements

| Needed for            | What                                                                 |
|-----------------------|----------------------------------------------------------------------|
| building              | Rust 1.95 or newer, with Cargo                                        |
| CPU kernels           | LLVM 23 with its headers and `llvm-config`                             |
| the Python package    | Python 3.11 or newer, and `maturin` 1.9 or newer                      |
| arrays and NumPy      | `numpy`, optional: arrays can be made from lists without it           |
| LLVR                  | the sibling crate, in a folder next to this repository as `../llvr`   |

LLVR provides the LLVM bindings. The crates `yo-llvm` and `yo-cpu` depend on it by
the path `../llvr/src/llvr`, so the two folders have to sit side by side.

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

`maturin develop` builds the package in place, with the debug profile. The package
`yo` in `python/` is the one that is imported, and the compiled module is
`yo._yo`. For a fast build, which you want for benchmarks, run `maturin develop --release`.

To build a wheel that you can install elsewhere, run:

```sh
maturin build --release
pip install target/wheels/yo-0.1.0-*.whl
```

Check the installation with a kernel on the reference device. It is slow, but it
reports most mistakes:

```python
import yo

dev = yo.device("ref")
print(dev.name, dev.kind)
assert dev.ones(4).tolist() == [1.0, 1.0, 1.0, 1.0]
```

## Use the crates from Rust

The Rust crates are in `crates/`. Their names begin with `yo-`, and the crate `yo`
is the one to start with. From another Cargo project, depend on them by path:

```toml
[dependencies]
yo = { path = "../yo/crates/yo" }
yo-yl = { path = "../yo/crates/yl" }
```

Kernels are built with `yo-yl`, which holds the builder and the types of Yolang.
The build of `yo` pulls in LLVM and LLVR, so the sibling folder is needed here too.

Run the tests of the workspace from its root:

```sh
cargo test --workspace
```


## Caches

Yo keeps compiled CPU code on disk. They go to
`$XDG_CACHE_HOME/yo`, or to `$HOME/.cache/yo` if `XDG_CACHE_HOME` is not set to an
absolute path. See [How it works](how/backends.md#caches) for what is kept.
