# Install

There is no release yet, so Yo is built from its source.

## Requirements

| Needed for         | What                                                        |
| ------------------ | ----------------------------------------------------------- |
| building           | Rust 1.95 or newer, with Cargo                              |
| CPU kernels        | LLVM 23 with its headers and `llvm-config`                  |
| kernels on GPUs    | an AMD card and ROCm 6.4 or newer, on Linux; optional       |
| the Python package | Python 3.11 or newer, and `maturin` 1.9 or newer            |
| arrays and NumPy   | `numpy`, optional: arrays can be made from lists without it |

Cargo fetches [LLVR](https://github.com/yuzmh/llvr), the interface to LLVM, by itself.

`.cargo/config.toml` sets `LLVM_SYS_231_PREFIX` to `/usr`. If the first `llvm-config`
in `PATH` belongs to another LLVM version, export the prefix of LLVM 23 before you
build. An exported variable takes precedence over the file.

## Build the Python package

Get the source, create a virtual environment with the build tool and NumPy, and build the
package into it:

```sh
git clone https://github.com/yuzmh/yo
cd yo
python -m venv .venv
. .venv/bin/activate
pip install "maturin[patchelf]" numpy
maturin develop
```

This builds quickly and with little optimization, which makes compiling kernels slow. To use
Yo rather than to work on it, build it with everything that makes it fast:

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
documentation, and the second is optimized for what they did. This needs `llvm-profdata` in
`PATH`; leave `--pgo` out if you do not have it.

Check the installation:

```python
import yothon as yo

dev = yo.device("cpu")
print(dev.description)
assert (dev.ones(4) + 1).tolist() == [2.0, 2.0, 2.0, 2.0]
```

The [quick start](start.md) goes on from here.

## GPUs

The device `rocm` needs a card of AMD on Linux and the runtime of ROCm, which is the library
`libamdhip64` and those that come with it. Yo looks for it in `$ROCM_PATH`, in `/opt/rocm`, and
where the system has its libraries. The user needs access to `/dev/kfd`, often through the group
`render`. LLVM needs the target `AMDGPU`, which the packages of Linux distributions have.

```sh
python -c 'import yothon as yo; print(yo.device("rocm").description)'
```

Nothing of ROCm is needed to build Yo. Without it, `yo.device("rocm")` raises an error that says
what is missing, and all else works.

## Platforms

Wheels are built and tested for these platforms, but not published yet:

| System       | Processors                    |
| ------------ | ----------------------------- |
| Linux, glibc | x86-64 and ARM64 (glibc 2.28) |
| Linux, musl  | x86-64 and ARM64 (musl 1.2)   |
| Windows      | x86-64 and ARM64              |

There are no wheels for macOS.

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

Yo keeps compiled kernels and results of tuning in `$XDG_CACHE_HOME/yo` or `$HOME/.cache/yo`,
and in `%LOCALAPPDATA%/yo` on Windows. The folder can be deleted at any time. See
[Caches](how/pipeline.md#caches) for what is in it.
