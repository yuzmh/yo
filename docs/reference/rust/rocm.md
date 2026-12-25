# yo-rocm

The device for GPUs of AMD, on Linux.

- `Rocm` implements `Device`. `Rocm::open(index, level)` opens a card by its number with the cache of the
  user, and `Rocm::with_cache(index, dir, level)` takes the cache folder, or no cache with `None`. Both fail
  with a message if there is no ROCm or no such card.
- Kernels are compiled by `yo-llvm` and LLVM, and linked by `amd_comgr`. The cache keeps them in
  `yo/rocm` under the cache folder.
- HIP is opened while the program runs. The crate needs nothing of ROCm to be built.

The tests in `crates/rocm/tests/device.rs` and the benchmark `launch` use the first card, and only if
`YO_ROCM=1` is set:

```sh
YO_ROCM=1 cargo test -p yo-rocm
YO_ROCM=1 cargo bench -p yo-rocm
```

See [Backends](../../how/backends.md).
