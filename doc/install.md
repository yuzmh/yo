# Install

YoPi is built from its source. The Makefile is made for Linux.

## Requirements

| Needed for      | What                                                                             |
| --------------- | -------------------------------------------------------------------------------- |
| building        | LLVM 23 and MLIR 23 with their headers, `llvm-config` and `mlir-tblgen`          |
| building        | GNU Make, and GCC or Clang with C17 and C++17                                    |
| kernels on GPUs | a GPU of AMD, and the libraries `libamdhip64` 6 or 7 and `libamd_comgr` 3 of ROCm |

LLVM needs the targets of your processor and `AMDGPU`, also if you have no GPU. The packages of
most Linux distributions have them.

Nothing of ROCm is needed to build YoPi. It is looked up when a program opens the first GPU: first
in `$ROCM_PATH`, then where the system has its libraries, and then in `/opt/rocm`. Without it,
`yo_open("rocm")` fails and `yo_error()` says what is missing.

## Build

```sh
git clone https://github.com/yuzmh/yopi
cd yopi
make -j
```

The results are in `_build/lib`: the shared library `libyopi.so`, the static library `libyopi.a`,
and `yopi.pc` for pkg-config.

These settings go behind `make`:

| Setting        | Default      | Meaning                                                   |
| -------------- | ------------ | --------------------------------------------------------- |
| `TOOL=clang`   | `gcc`        | the compiler, `gcc` or `clang`                            |
| `MODE=quick`   | `release`    | no optimization, to build faster                          |
| `MODE=debug`   | `release`    | checks of memory and undefined behavior                   |
| `LLVM=/path`   | `/usr`       | the folder of LLVM 23, which contains `bin/llvm-config`   |
| `OUT=/path`    | `_build`     | the folder for all results                                |
| `PREFIX=/path` | `/usr/local` | where `make install` puts the files; set it for `make` too |

`make help` lists the most useful commands.

### Which compiler

Compile YoPi with the same compiler family as your `libMLIR.so`. Libraries of MLIR from GCC and
from Clang do not agree on the identity of some types. A wrong pair builds without an error, but
kernels then fail while they are compiled, with a message about the trait `SymbolTable`.

This tells which compiler made the library:

```sh
readelf -p .comment "$(llvm-config --libdir)/libMLIR.so"
```

If the output names `GCC`, use `make TOOL=gcc`, which is the default. If it names only `clang`, use
`make TOOL=clang`. A line about the linker, such as `Linker: LLD`, does not matter. If you change
`TOOL`, run `make clean` first.

This is only about YoPi itself. Your own programs use its C interface, and any compiler for C17 is
good for them.

## Install

```sh
sudo make install
```

This copies the headers to `/usr/local/include/yopi`, and the libraries and `yopi.pc` to
`/usr/local/lib`. `make uninstall` removes them. For another place, give `PREFIX` to both commands:

```sh
make clean
make -j PREFIX=$HOME/.local
make install PREFIX=$HOME/.local
```

If a program does not find `libyopi.so` after that, run `sudo ldconfig`, or add the folder to
`LD_LIBRARY_PATH`.

## Compile a program

pkg-config knows the flags:

```sh
cc program.c $(pkg-config --cflags --libs yopi) -o program
```

If it does not find `yopi`, add the folder of `yopi.pc` to its path:

```sh
export PKG_CONFIG_PATH=/usr/local/lib/pkgconfig
```

You can also use the library without installing it:

```sh
cc -Iinclude program.c -L_build/lib -lyopi -Wl,-rpath,$PWD/_build/lib -o program
```

The headers also work from C++. The macros that take lists of values, such as `YO_SHAPE` and
`yo_at`, are made of compound literals, which are a part of C. In C++, use the functions behind
them, such as `yo_atn`.

The [quick start](start.md) goes on from here.
