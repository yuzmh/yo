# Limits

## The interface

- **Shapes are static.** The type and the shape of each argument, and the length of each axis and
  loop, are fixed when the kernel is built. For another size, build another kernel.
- **At most 8 dimensions**, and no dimension of length 0.
- **No scans.** There is no operation for running sums or for other results that depend on the
  element before.
- **No loops over single elements.** [`yo_for`](guide/loops.md) launches its work again in each
  iteration. This is meant for passes over whole tensors. There is no loop whose length depends on
  data, and no early exit.
- **No conditions around stores.** `yo_select` chooses between two values, and both are computed.
- **Positions are not checked** when the kernel runs. YoPi only finds mistakes in positions whose
  range it knows when the kernel is built. All others that are out of bounds read or write other
  memory.
- **Some results are not defined**, such as a division of integers by zero. See
  [Operations](guide/types.md#operations).
- **No sharing of written buffers.** A buffer that a kernel stores into cannot be another argument
  of the same launch.

## Devices

- The devices are the processor, and GPUs of AMD. There is no backend for other GPUs.
- **One device per context.** Work is not divided over several devices, and buffers cannot be used
  in another context.
- One thread at a time uses a context.
- On GPUs, `yo_exp`, `yo_log`, `yo_sin`, `yo_cos` and `yo_tanh` do not work with `YO_F64`.

## Compilation

- Kernels are compiled while the program runs. The first launch of a new kernel takes much longer
  than the next ones, unless the kernel is in [the cache](how/cache.md).
- Definitions and kernels cannot be freed one by one. They live as long as their context.
- The compiler that built YoPi has to [fit the library of MLIR](install.md#which-compiler).
