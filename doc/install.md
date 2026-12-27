# Install

## Requirements

| For             | What                                                                                      |
| --------------- | ----------------------------------------------------------------------------------------- |
| building        | CMake 3.25, and LLVM 23 with MLIR: headers, shared libraries and `mlir-tblgen`            |
| building        | GCC or Clang with C++17: the one that built MLIR                                          |
| kernels on GPUs | a GPU of AMD, and the libraries `amdhip64` 6 or 7 and `amd_comgr` 3 of ROCm               |

Nothing of ROCm is needed to build Yo. It is looked up when a program opens the first GPU: first in
`$ROCM_PATH`, then where the system has its libraries, and then in `/opt/rocm`. Without it,
`Context::create("rocm")` fails, and `getLastError()` says what is missing.

| System              | Packages                                                                              |
| ------------------- | ------------------------------------------------------------------------------------- |
| Arch Linux          | `cmake gcc lld llvm mlir`                                                             |
| Debian, Ubuntu      | from apt.llvm.org: `clang-23 lld-23 llvm-23-dev libmlir-23-dev mlir-23-tools`         |
| macOS               | `brew install cmake llvm`                                                             |
| FreeBSD             | LLVM 23 with its option for MLIR, and `cmake`                                         |
| Windows             | MSYS2, in the environment CLANG64: `clang cmake lld llvm llvm-tools mlir ninja`       |

Linux is tested on the processor and on GPUs. For the other systems, the code has what they need,
but fewer people have tried it. The tests that start processes, and the measurements, do not run on
Windows.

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
| `-DYO_DEVICES="cpu;rocm:0"`    | `cpu`     | the devices of the tests and measurements                 |
| `-DCMAKE_INSTALL_PREFIX=/path` |           | where to install                                          |

Other targets are `bench`, `format`, `check-format`, `lint` and `doc`.

MLIR finds some types by names that the compiler writes, and those of GCC and Clang differ. So only
the compiler that built MLIR makes a library that works, and CMake checks this. Programs that use
Yo may have any compiler for C, and for C++ one that is compatible with that of Yo.

## Use it

With CMake:

```cmake
find_package(Yo REQUIRED)
target_link_libraries(program PRIVATE Yo::Yo) # Or Yo::YoStatic.
```

With pkg-config:

```sh
c++ -std=c++17 program.cpp $(pkg-config --cflags --libs yo) -o program
```
