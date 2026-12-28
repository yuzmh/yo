# Contributing

Bugs, ideas and changes are welcome. For a large change, open an issue first.

## Build and test

[Install](doc/install.md) lists what is needed. This configures, builds and tests everything:

```sh
cmake --workflow --preset release
```

| Command                                          | What it does                                        |
| ------------------------------------------------ | --------------------------------------------------- |
| `cmake --build build`                            | builds what changed                                 |
| `ctest --preset release -R matrix`               | runs the tests whose names contain `matrix`         |
| `cmake --preset release -DYO_DEVICES="cpu;rocm:0"` | adds the tests on the first GPU                   |
| `cmake --workflow --preset debug`                | the same with checks of memory                      |
| `cmake --build build -t format`                  | formats the code                                    |
| `cmake --build build -t lint`                    | looks for mistakes with clang-tidy                  |
| `cmake --build build -t bench`                   | measures the speed of kernels                       |
| `cmake --build build -t doc`                     | builds the documentation                            |

## Where things are

| Folder       | What it has                                                                    |
| ------------ | ------------------------------------------------------------------------------ |
| `include/`   | the interface in C                                                             |
| `src/yo/`    | the library; [How it works](doc/how/pipeline.md#source) describes its files    |
| `src/yothon/` | the module for Python                                                         |
| `test/`      | the tests in C and Python, and the one that runs the examples of `doc/`        |
| `bench/`     | the measurements                                                               |

## Rules

- What can be C is C. Only what needs MLIR or LLVM is C++.
- Every function has a comment that says what it does. Comments in its body say why.
- New behavior has a test, and a place in `doc/`. The examples there run as tests.
- A claim about speed needs a measurement, with the old and the new version in turns.
- What a device cannot do is an error, and not a slow replacement.
