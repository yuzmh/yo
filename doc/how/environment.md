# Environment variables

| Variable       | Values                              | Effect                                                                              |
| -------------- | ----------------------------------- | ----------------------------------------------------------------------------------- |
| `YOPI_HOME`    | a folder                            | where compiled kernels are kept, instead of `$HOME/.yopi`                           |
| `YOPI_CACHE`   | `0`                                 | do not keep kernels on disk                                                         |
| `YOPI_LOG`     | `1`                                 | print to stderr whether each kernel was found on disk                               |
| `YOPI_THREADS` | a number from 1 to 256              | the number of threads on the processor, instead of one for each core                |
| `YOPI_DUMP`    | names of stages, or `all`           | print the kernel to stderr after these stages of the compiler                       |
| `YOPI_VERIFY`  | `1`                                 | check the kernel after each pass of MLIR, to find mistakes of the compiler          |
| `ROCM_PATH`    | a folder                            | where to look for the libraries of ROCm first                                       |

See [The cache](cache.md) for the first three.

`YOPI_LOG` and `YOPI_VERIFY` are on for each value but `0` and the empty one. `YOPI_THREADS` is
read when the first step runs on several threads, and does not change after that.

## Look at a kernel

The stages of `YOPI_DUMP` are, in this order:

| Stage    | What is printed                                                             |
| -------- | --------------------------------------------------------------------------- |
| `yo`     | the kernel as it was built, in the dialect of YoPi                          |
| `linalg` | loops on tensors, after computations were joined                            |
| `step`   | the steps, with their loops cut to size                                     |
| `loop`   | loops on memory, with vectors                                               |
| `llvm`   | the dialect of LLVM in MLIR                                                 |
| `ir`     | the text form of LLVM, after its optimizer                                  |
| `asm`    | the assembly of the processor or GPU                                        |

Several names can be given with a comma in between. A kernel that comes from the cache is not
compiled, and prints nothing. So turn the cache off as well:

```sh
YOPI_CACHE=0 YOPI_DUMP=yo,asm ./first
```

[The compiler](compiler.md) explains the stages.
