# Install

## Requirements

| For             | What                                                                                      |
| --------------- | ----------------------------------------------------------------------------------------- |
| building        | CMake 3.25, and LLVM 23 with MLIR: headers, shared libraries and `mlir-tblgen`            |
| building        | GCC or Clang with C++20: the one that built MLIR                                          |
| Python          | Python 3.13 with its headers, Highway and OpenMP; NumPy only for the tests                |
| kernels on GPUs | a GPU of AMD, and the libraries `amdhip64` 6 or 7 and `amd_comgr` 3 of ROCm               |

Nothing of ROCm is needed to build Yo. It is looked up when a program opens the first GPU: first in
`$ROCM_PATH`, then where the system has its libraries, and then in `/opt/rocm`. Without it,
`YoContextCreate("rocm")` fails, and `YoGetLastError()` says what is missing.

| System              | Packages                                                                              |
| ------------------- | ------------------------------------------------------------------------------------- |
| Arch Linux          | `cmake gcc lld llvm mlir`, and `highway` for Python                                   |
| Debian, Ubuntu      | from apt.llvm.org: `clang-23 lld-23 llvm-23-dev libmlir-23-dev mlir-23-tools`; for    |
|                     | Python also `libhwy-dev libomp-23-dev`                                                |
| macOS               | `brew install cmake llvm`, and `highway libomp` for Python                            |
| FreeBSD             | LLVM 23 with its option for MLIR, and `cmake`                                         |

Linux is tested on the processor and on GPUs. For the other systems, the code has what they need,
but fewer people have tried it. Windows is not supported.

## Build

```sh
cmake --preset release
cmake --build build
ctest --test-dir build -j4
sudo cmake --install build
```

| Setting                        | Default   | Meaning                                                   |
| ------------------------------ | --------- | --------------------------------------------------------- |
| `--preset debug`, `quick`      | `release` | checks of memory and undefined behavior, or a fast build  |
| `-DLLVM_DIR=/path`             |           | the folder with `LLVMConfig.cmake` of LLVM 23             |
| `-DCMAKE_CXX_COMPILER=clang++` |           | another compiler                                          |
| `-DYO_NATIVE=ON`               | `OFF`     | build Yo only for processors like this one                |
| `-DYO_PYTHON=OFF`              | `ON`      | do not build the module `yothon` for Python               |
| `-DYO_DEVICES="cpu;rocm:0"`    | `cpu`     | the devices of the tests and measurements                 |
| `-DCMAKE_INSTALL_PREFIX=/path` |           | where to install                                          |

Other targets are `bench`, `format`, `check-format`, `lint` and `doc`.

MLIR finds some types by names that the compiler writes, and those of GCC and Clang differ. So only
the compiler that built MLIR makes a library that works, and CMake checks this.

What is installed:

| File                                          | Use                                                        |
| --------------------------------------------- | ---------------------------------------------------------- |
| `include/yo-c/Core.h`, `include/yo/Yo.h`      | the headers for C and for C++                              |
| `lib/libyo.so`, `lib/libyo.a`                 | the shared and the static library                          |
| `lib/cmake/yo`, `lib/pkgconfig/yo.pc`         | what CMake and pkg-config need                             |
| `lib/python3.N/site-packages/yothon`          | the module for [Python](python.md)                         |

The names of the libraries differ on macOS, and some systems use `lib64`.

## Use it in your project

A program for C needs C99, and one for C++ needs C++20. Programs may have any compiler for C, and
for C++ one that is compatible with that of Yo. They do not need the headers of LLVM and MLIR, but
the libraries have to be there when they run.

### C with pkg-config

```sh
cc program.c $(pkg-config --cflags --libs yo) -o program
```

### C with CMake

```cmake
cmake_minimum_required(VERSION 3.25)
project(Example LANGUAGES C)

find_package(Yo 0.2 REQUIRED)
add_executable(program program.c)
target_link_libraries(program PRIVATE Yo::Yo)
```

### C++

The library is the same. With pkg-config:

```sh
c++ -std=c++20 program.cpp $(pkg-config --cflags --libs yo) -o program
```

With CMake, only the language is another one, since `Yo::Yo` asks for C++20 itself:

```cmake
project(Example LANGUAGES CXX)
```

### The static library

`Yo::YoStatic` puts Yo into the program. LLVM and MLIR are still shared libraries. Yo is written in
C++, so a project for C has to turn both languages on:

```cmake
project(Example LANGUAGES C CXX)

find_package(Yo 0.2 REQUIRED)
add_executable(program program.c)
target_link_libraries(program PRIVATE Yo::YoStatic)
```

### If Yo is in another folder

If Yo was installed with `-DCMAKE_INSTALL_PREFIX=/path`, tell the tools where it is:

```sh
cmake -B build -DCMAKE_PREFIX_PATH=/path          # CMake
export PKG_CONFIG_PATH=/path/lib/pkgconfig        # pkg-config
export LD_LIBRARY_PATH=/path/lib                  # to run a program on Linux
```

Programs that were built with CMake find the library in their build folder without the last line.

### Check that it works

The program on the [first page](index.md) prints `12 24 36 48`. The [environment
variables](compiler.md#environment-variables) help to look inside.
