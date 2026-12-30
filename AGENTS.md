# Working on Yo

Yo compiles compute kernels through MLIR and LLVM and runs them on processors (`cpu`), GPUs of AMD
(`rocm`) and GPUs of NVIDIA (`cuda`). `include/yo.h` is its interface in C. `yothon` is a thin
module for Python on top of it.

@CONTRIBUTING.md has the commands, the folders and the rules for every change.
[How it works](doc/how/pipeline.md) explains the stages of the compiler and what each source file
does; read it before you change a pass. This file only adds what these two leave out.

## Checking a change

- Run one test with `ctest --preset release -R 'cpu\.matrix'`. The names are `cpu.matrix` for
  `test/matrix.cc`, `cpu.Python.rows` for `rows()` in `test/python/check.py`, and
  `cpu.doc/python/types.md` for the examples of a page. Tests on a GPU begin with `rocm:0`.
- After a change in `src/yo`, run all tests, on a GPU too if there is one. One pass serves many
  kernels, so mistakes often show up far from the change.
- Before a commit, run `cmake --build build -t check-format` and build without warnings. The CI
  fails on both.
- Run `cmake --preset release` after you add a function to `check.py`, a case to `patterns.cc`, or
  the first example to a page. CMake reads these names only when it configures.
- The tests `cpu.driver.*` compile for GPUs of NVIDIA against a fake driver. They cannot show that
  results or speed are right, so say so if no real GPU ran the change.
- Do not raise the number of parallel compile jobs. A file with the headers of MLIR takes more than
  1 GB, and CMake already chooses how many fit into memory.

## Looking into a kernel

- `YO_CACHE=0 YO_DUMP=step,asm` prints a kernel after these stages. Without `YO_CACHE=0`, a kernel
  that is on the disk is not compiled again, and nothing is printed.
- `YO_TIME=1` prints the time of each step of a launch.
- Set `YO_CACHE=0` as well when you compare the speed of two builds.

## Decisions

- Speed comes from general passes. A rule that recognizes one benchmark, or a kernel written by hand
  for one operation, does not belong here; `sort` and `cumsum` are compiled like all other kernels.
- An optimization stays only while a measurement shows that it pays. Delete one that does not.
- Use what MLIR and LLVM already have before you write a pass.
- `yothon` stays small and close to the interface in C. Layers, gradients and ready-made kernels
  belong in other libraries.
- The interface is not stable before 1.0. Rename or remove things directly: change all callers, the
  tests and `doc/`, and leave no alias or old path behind.
- Fix the cause of a problem where it arises, not its symptom in a later stage.

## Writing

- Names are lowercase, short and clear. Public functions are `yo_` and one short word, such as
  `yo_bufread`; those of a kernel begin with `yo_k`. File names have no underscores or dashes.
- A struct and its typedef are apart: `struct loop { ... };`, then `typedef struct loop loop_t;`.
- Separate the steps inside a function with blank lines.
- Code, comments and documentation are in plain English. Lines of Markdown and Python have at most
  100 characters.
- Changes that users notice go to `CHANGELOG.md`, under "Not released" at the top.

## Releases

Pushing a tag such as `v0.6.0` publishes a release at once. Do this only when you are asked to
publish.
