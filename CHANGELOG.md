# Changes

## Not released

**Added**

- The device `cuda`, for GPUs of NVIDIA from Pascal on. It needs the driver, but not the CUDA
  toolkit. All tests pass on a Tesla T4.

**Faster**

- `cumsum`, `cumprod` and `scan` read each block of 16 elements once and write their results in
  place. Along columns, they take a tenth of the time on a GPU of AMD, and a sixth on processors.
- On GPUs, steps that read the same large rows run as one, so that the memory is read once. This
  helps `std`, `argmax`, softmax and normalization of arrays that do not fit into the caches.
- Products on GPUs read four numbers at once, and those on GPUs of NVIDIA have larger tiles. Batches
  of products take up to 40 % less time on a GPU of AMD.
- A result in another shape, or a part of one, needs no copy.
- Small products on GPUs no longer copy their operands first, which takes up to half of the time.
- Sums over all pairs of the rows of two arrays take 30 % less time on processors.

**Removed**

- `yo.softmax`. The [README](README.md) has a kernel for it in two lines.

**Fixed**

- Lists become `f64` without a detour through `f32` where this is the wanted type, as in
  `dev.array([0.1], "f64")` and `x + [0.1]`. They lost digits before.

**Changed**

- The libraries are optimized as a whole when they are linked, with GCC and with Clang. This makes
  them up to 9 % smaller. `-DYO_LTO=OFF` turns it off.
- `dev.info` and `yo_device` tell the last cache of GPUs of AMD.
- Updates on a GPU of AMD take up to 18 % less time.
- Processors compute with `bf16` in place, in half the time, and the rest of a division of `f64`
  too.
- Wheels need glibc 2.35 in place of 2.39, so they also work on Ubuntu 22.04.

## 0.5.0

**Changed**

- The decorator is `@yo.jit` in place of `@yo.kernel`.
- In C, `yo_error` is `yo_lasterr`.
- Arrays of two devices in one operation, kernel or copy always raise the same `ValueError`, which
  names both devices. Some of these were `TypeError` or `yo.Error`.

**Added**

- `YO_TIME=1` prints how long each step of a kernel takes.
- `yo.softmax`, `yo.norm`, `yo.bincount`, `yo.take_along_axis` and `dev.random`.

**Faster**

- On processors, `erf`, `erfc`, `cbrt`, `expm1`, `log1p`, `asin`, `acos`, `atan`, `atan2`, `sinh`,
  `asinh` and the rest of a division of `f32` compute whole vectors in place.
- On GPUs, sums over several short axes are cut into pieces, and those with one more number for each
  result read whole rows. This helps `softmax`, `argmax`, `std` and `mean` over some axes.
- `sort` and `argsort` find the place of an element with one word of bits for each block. They are 2
  to 3 times as fast on all devices.
- A kernel reads and stores a tensor in another shape without computing positions. Sums and products
  after a `reshape` are up to 20 times as fast on processors.
- A tensor that is only copied to another shape is computed in its last place. A scan writes its
  result once.
- On processors, large arrays no longer all begin at the same place of a page, where loads had to
  wait for stores. Scans take a third of the time, and steps with large results no longer slow down
  by up to 8 times.
- `sort` and `argsort` of integers only do the rounds that their range needs. Those of small or close
  numbers are up to 3 times as fast.
- A loop that runs as often as a value says no longer copies the memory that it begins with.
- `x[None]`, `x[:]`, `squeeze` and all other views that move nothing share the memory of an array
  that is computed. They copied it.
- Equal steps of a kernel are compiled once. A `sort` compiles in a fifth less time on processors.

## 0.4.1

**Changed**

- In C, what belongs to a kernel begins with `yo_k`, and its type is `yo_kern_t` in place of
  `yo_fn_t`: `yo_kargs`, `yo_kctx`, `yo_kfree`, `yo_kload`, `yo_kname`, `yo_ksave`, `yo_ksteps` and
  `yo_ktmp` had `yo_fn` before, and `yo_ktext` was `yo_fndump`.

**New**

- `c.asm` of a compiled form, and `yo_kasm` in C: the machine code as assembly.

**Faster**

- On a GPU, a sum, `max` or `any` over several axes is as fast as over one. Before, only a part of
  the card worked, and `x.sum()` of a tensor took up to 500 times as long.
- A sum over all pairs of rows, such as `(a @ b.T).sum()`, is a product and a sum of its results.
  This is about 10 times as fast on a processor, and much more on a GPU.
- GPUs count bits in words too. This takes 25 times less time for many pairs of rows, and no memory
  for results in between, which were 32 times as large as the result.
- `any` and `all` on a processor take 10 times less.
- Distances between all pairs of rows on a processor, such as `((a[:, None] - b) ** 2).sum(-1)`,
  take about half the time. Their blocks leave registers for the differences.
- Scans on a processor take up to half the time.

- `dev.array(data, dtype)` converts at once. The elements were converted again in each kernel.
- An array that waits gets memory when a second kernel needs it, and is not computed each time.

## 0.4.0

**Changed**

- `yo.func` is gone. `yo.kernel` does both: write `@yo.kernel` in place of `@yo.func`.
- A call of a kernel that only returns one array waits until this is needed, and joins what needs
  it, as operators do. Several small kernels are as fast as one that does all.
- A compiled form that returns one array waits too.

**Gone**

- `x.permute(...)`: write `x.transpose(...)`. `x.flatten()`: `x.reshape(-1)`. `x.expand_dims(1)`:
  `x[:, None]`. `x.slice(first, count)`: `x.view(shape=..., offset=...)`.
- The static library `libyo.a` with `Yo::YoStatic`, the settings `YO_NATIVE` and `--preset quick`,
  and what was for FreeBSD. Yo only runs on Linux.
- Loading rows of a matrix early, which made no kernel faster.

**New**

- `out=` in a call is an array for the result.
- In C, `yo_call` also takes a kernel that only stores into its last argument.

**Faster**

- A long formula that reads its values more than once is one step, and not one for each value.

**Building**

- The build compiles fewer sources at once if the computer has little memory, and each test may only
  take 3 GB.

## 0.3.1

- `sort`, `argsort` and the scans of arrays are kernels on all devices. The code for processors is
  gone, and with it the need for Highway and OpenMP. Large sorts on a processor take longer.
- Processors share stores to computed positions among all threads.

**Corrections**

- Two variables without contents that a loop changes no longer get the same memory.
- `~` changes all bits of integers with more than 64 bits.

## 0.3.0

The first version with one interface in C, `yo.h`, and the module `yothon` for Python on top of it.

Interfaces may still change before 1.0, but large changes are not planned. Each one will be listed
here, with what to write instead.

**Python**

- `@yo.kernel` and `@yo.func` turn functions into kernels, with type parameters, dynamic lengths,
  loops and conditions.
- Arrays compute on their own, with the operators and methods of NumPy. Each formula becomes one
  kernel.
- `yo.axes(x)` takes the lengths of an array, and a `@yo.func` returns values that depend on axes.
- `x.at(i - 1, edge="wrap")` reads next to an array, and `yo.until(...)` ends a loop.
- Wheels for Linux contain the parts of LLVM and MLIR that Yo uses, and nothing else of them.

**C**

- One library, and one header with about 230 names.
- Values are numbers, not pointers. A mistake is kept until the kernel is compiled.
- `yo_floordiv` and `yo_mod` round down, `yo_bufview` shows a buffer as another type, `yo_axesof`
  tells which axes a value depends on, and `yo_while` can end with a second condition.

**Corrections**

- `sin`, `cos` and `tan` are right for angles of any size on a GPU. They were wrong from about 7
  million on.
- `yo_loop` and `yo_while` take a dynamic length as their count.
- A reduction over a dynamic axis may use positions alone, without loading an element.
- `yo_f80` on a GPU is an error, also if it is only stored. This stopped the process before.
- The difference of two dynamic lengths is a mistake, and not a very large length.

**Devices**

- `cpu`: x86-64 and ARM64. `rocm`: GPUs of AMD on Linux.
