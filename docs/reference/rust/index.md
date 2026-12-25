# Rust reference

This reference says which types and functions each crate has, and how they belong together. It
does not repeat every signature. The full reference is generated from the source, with its
documentation comments:

```sh
cargo doc --workspace --no-deps --open
```

Run it in the root of the repository. The `--no-deps` option leaves out the crates of the
dependencies, such as LLVR, so that the build is short.

The crates, in the order in which they depend on each other:

| Crate               | Page                | Main types and functions                                                  |
| ------------------- | ------------------- | ------------------------------------------------------------------------- |
| `yo-yl`             | [yl](yl.md)         | `Func`, `Builder`, `Op`, `Ty`, `Scalar`, `verify`, `Machine`              |
| `yo-lang`           | [lang](lang.md)     | `Trace`, `Value`, `Pointer`, `DType`, `Param`, `Generic`, `Fault`         |
| `yo-rule`, `yo-mac` | [rule](rule.md)     | `rules!`, `Rule`, `Matcher`, `Host`                                       |
| `yo-ana`            | [ana](ana.md)       | `Fact`, `Facts`, `refine`, `strides`, `alias`, `live`                     |
| `yo-opt`            | [opt](opt.md)       | `optimize`, `Report`, `simp`, `distribute`, `version`, `pack`, `CATALOGS` |
| `yo-device`         | [device](device.md) | `Device`, `Caps`, `Level`, `Kind`, `Code`, `Mem`, `Error`                 |
| `yo-llvm`           | [llvm](llvm.md)     | `translate`, `ENTRY`, `scratch`, `Cache`                                  |
| `yo-cpu`            | [cpu](cpu.md)       | `Cpu`                                                                     |
| `yo-rocm`           | [rocm](rocm.md)     | `Rocm`                                                                    |
| `yo`                | [yo](yo.md)         | `open`, `Device`, `Array`, `Kernel`, `Program`, `Tensor`, `Tuner`         |
| `yo-py`             | [py](py.md)         | the module `yothon._yo`                                                   |

The guide to these crates is in the [Rust guide](../../rust/index.md).
