# Devices and arrays

A device is opened by name. The names are `ref`, the interpreter, `cpu`, and `rocm` or `rocm:1`
for a GPU of AMD. The level says how much work goes into the code; see
[Devices and levels](../python/devices.md).

```rust
use yo::{Level, open};

let device = open("cpu", Level::Max)?;
println!("{} {:?}", device.name(), device.caps().kind);
# Ok::<_, yo::Error>(())
```

`open` returns the same device for the same name and level, and the `Device` value is a
handle: clones lead to the same device. A device stays open while a clone, an array or a
kernel of it exists.

## Arrays

`device.array(elem, len)` reserves an array of `len` elements of the type `elem`, with undefined
contents. The elements of an array are in one row, and slices share the memory:

```rust
use yo::{Level, open};
use yo_yl::Scalar;

let device = open("ref", Level::Balanced)?;
let x = device.array(Scalar::F32, 8)?;
x.fill(1.0f32.to_bits() as u64)?;

let part = x.slice(2, 4)?;
assert_eq!(part.len(), 4);
assert!(part.overlaps(&x));

let mut out = [0u8; 32];
x.read(&mut out)?;
# Ok::<_, yo::Error>(())
```

- `fill(bits)` gives every element the value with the given bits. For `f32`, use the bits of
  the float, as above.
- `write(bytes)` copies bytes into the array, and `read(out)` copies them out. Reading waits
  for the launches so far.
- `slice(start, len)` gives a part that shares the memory. Elements of less than a byte must
  start at a multiple of 32 bits.
- `overlaps(other)` tells whether both share a byte.
- `elem()`, `len()`, `bytes()` and `addr()` give the type, the number of elements, the size in
  bytes and the address that kernels see.

An array stays allocated while any clone or slice of it exists.

## Launches

`Kernel::launch(grid, args)` runs a kernel for each point of a grid of up to three axes. Each
argument is an `Arg`: `Arg::Array(&array)` for a pointer, or `Arg::Bits(bits)` for a number,
whose bits are widened with zeros. The launch checks the arguments against what the kernel promises about each
parameter, before anything runs: the number and the types of the arguments, the device,
the alignment, the ranges, and whether memory overlaps where the kernel does not allow it.

A grid without points does nothing else.

## Errors

Every operation returns `yo::Result`, whose error is `yo::Error`. It holds a message, which
names the kernel or the parameter that is wrong, as the Python errors do.

## Compiled kernels are cached

`device.compile(&func)` optimizes and compiles a kernel, and returns an `Arc<Kernel>`. A kernel
that was compiled before is returned from the cache of the device, so compiling in a loop
costs little after the first time. `device.clear()` forgets all compiled kernels.

`device.sync()` waits for all launches, as Python's `sync` does.
