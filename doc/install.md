# Install

Install a wheel to use Yo from Python on Linux. Build Yo from its source for C, for other systems,
or to change it.

## Wheels

Each [release](https://github.com/yuzmh/yo/releases) has wheels for Python 3.13 and 3.14, on x86-64
and ARM64. They work on Linux with glibc 2.39 or newer, as in Ubuntu 24.04, and contain what Yo uses
of LLVM and MLIR, for that processor and for GPUs of AMD:

```sh
pip install ./yothon-0.3.0-cp313-cp313-manylinux_2_39_x86_64.whl
```

Only a GPU needs more: the [runtime of ROCm](#gpus).

A wheel can also be built from the source, with the requirements below:

```sh
pip wheel . --no-deps
```

## Requirements

| Needed for        | What                                                                               |
| ----------------- | ---------------------------------------------------------------------------------- |
| building          | CMake 3.25, Ninja, and LLVM 23 with MLIR: headers, shared libraries, `mlir-tblgen` |
| building          | GCC or Clang with C17 and C++20: the one that built MLIR                           |
| the Python module | Python 3.13 or newer with its headers, Highway and OpenMP                          |
| kernels on GPUs   | an AMD card, and ROCm with `amdhip64` 6 or 7 and `amd_comgr` 3; optional           |
| arrays from NumPy | `numpy`, optional: arrays can be made from lists without it                        |

| System         | Packages                                                                                                                  |
| -------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Arch Linux     | `cmake ninja gcc lld llvm highway`, and `mlir` from the AUR                                                               |
| Debian, Ubuntu | from apt.llvm.org: `ninja-build clang-23 lld-23 llvm-23-dev libmlir-23-dev mlir-23-tools libomp-23-dev`, and `libhwy-dev` |
| macOS          | `brew install cmake ninja llvm highway libomp`                                                                            |
| FreeBSD        | LLVM 23 with its option for MLIR, and `cmake`                                                                             |

Linux is tested, on the processor and on GPUs. The code has what the other systems need, but this is
not tested. Windows is not supported.

## Build the Python module

```sh
git clone https://github.com/yuzmh/yo
cd yo
cmake --preset release
cmake --build build
export PYTHONPATH=$PWD/build/python
```

Check the installation:

```python
import yothon as yo

dev = yo.device("cpu")
print(dev)
assert (dev.ones(4) + 1).tolist() == [2.0, 2.0, 2.0, 2.0]
```

The [quick start](start.md) goes on from here. To have the module and the library in the system:

```sh
sudo cmake --install build
```

## GPUs

The device `rocm` needs a card of AMD on Linux and the runtime of ROCm. Yo looks for it when a
program opens the first GPU: in `$ROCM_PATH`, in `/opt/rocm`, and where the system has its
libraries. The user needs access to `/dev/kfd`, often through the group `render`.

```sh
python -c 'import yothon as yo; print(yo.device("rocm"))'
```

Nothing of ROCm is needed to build Yo. Without it, `yo.device("rocm")` raises an error that says
what is missing, and all else works.

## Settings of the build

| Setting                        | Default   | Meaning                                                  |
| ------------------------------ | --------- | -------------------------------------------------------- |
| `--preset debug`, `quick`      | `release` | checks of memory and undefined behavior, or a fast build |
| `-DLLVM_DIR=/path`             |           | the folder with `LLVMConfig.cmake` of LLVM 23            |
| `-DCMAKE_CXX_COMPILER=clang++` |           | another compiler                                         |
| `-DYO_NATIVE=ON`               | `OFF`     | build Yo only for processors like this one               |
| `-DYO_STATIC_LLVM=ON`          | `OFF`     | put what Yo uses of LLVM and MLIR into it                |
| `-DYO_PYTHON=OFF`              | `ON`      | do not build the module for Python                       |
| `-DYO_DEVICES="cpu;rocm:0"`    | `cpu`     | the devices of the tests and measurements                |
| `-DCMAKE_INSTALL_PREFIX=/path` |           | where to install                                         |

`YO_STATIC_LLVM` needs the static libraries of LLVM and MLIR, which the packages for Ubuntu have. If
those of one are missing, as for LLVM on Arch Linux, its shared library is used.

MLIR finds some types by names that the compiler writes, and those of GCC and Clang differ. So only
the compiler that built MLIR makes a library that works, and CMake checks this.

`cmake --workflow --preset release` configures, builds and tests in one command, and
`ctest --preset release` only runs the tests. Other targets are `bench`, `format`, `check-format`,
`lint` and `doc`.

## Use Yo from C

What is installed for C and C++:

| File                                  | Use                               |
| ------------------------------------- | --------------------------------- |
| `include/yo.h`                        | the header                        |
| `lib/libyo.so`, `lib/libyo.a`         | the shared and the static library |
| `lib/cmake/yo`, `lib/pkgconfig/yo.pc` | what CMake and pkg-config need    |

A program needs a compiler for C99 or later, or for C++. Any GCC or Clang will do, and the headers
of LLVM and MLIR are not needed, but their libraries have to be there when the program runs. With
pkg-config:

```sh
cc program.c $(pkg-config --cflags --libs yo) -o program
```

With CMake:

```cmake
cmake_minimum_required(VERSION 3.25)
project(Example LANGUAGES C)

find_package(Yo 0.3 REQUIRED)
add_executable(program program.c)
target_link_libraries(program PRIVATE Yo::Yo)
```

`Yo::YoStatic` puts Yo into the program. LLVM and MLIR are still shared libraries. Yo is partly
written in C++, so such a project needs `LANGUAGES C CXX`.

If Yo was installed with `-DCMAKE_INSTALL_PREFIX=/path`, tell the tools where it is:

```sh
cmake -B build -DCMAKE_PREFIX_PATH=/path          # CMake
export PKG_CONFIG_PATH=/path/lib/pkgconfig        # pkg-config
export LD_LIBRARY_PATH=/path/lib                  # to run a program
```

The [C guide](c/index.md) goes on from here.

## Caches

Yo keeps compiled kernels in `$HOME/.yo`. The folder can be deleted at any time. See [The
cache](how/pipeline.md#caches).
