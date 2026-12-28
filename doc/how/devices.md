# Processors and GPUs

A step of a kernel is a nest of loops, divided into _units_ of work. On a processor, threads run the
units. On a GPU, each work item runs one. This page tells how the compiler cuts the loops for both.

## Processors

The stage `tile.cc` chooses between these shapes of loops:

- **Products** compute a block of results that fills the registers. Its size depends on their number
  and width. Loops for the rest follow the whole blocks.
- **Sums** along a few rows of a matrix run at once, so that what they all read is loaded once.
- **Transpositions** go through squares as large as a vector.
- **Single bits** next to larger elements are taken a word at a time.
- **All others** run element by element, and LLVM makes vectors of them.

Other stages help with memory and arithmetic:

- **Rows that are far apart** are loaded before they are needed, as processors only find the next
  line of the same row by themselves.
- **Pairs.** Processors of the x86 family have an instruction that multiplies integers of 16 bits
  and adds two products to a sum of 32 bits. Sums of products of integers with at most 16 bits use
  it.
- **Large results** are written past the caches, if the step does not read them again. This saves
  loading the old contents.

Products with [dynamic lengths](pipeline.md#dynamic-lengths), and large ones whose last blocks are
not whole, have no loops for the rest. At the ends, they compute a whole block in memory of its own,
and keep the part that is needed. While the step runs, it decides whether to copy the operands.

### Threads

There is one thread for each physical core, and all contexts of a process share them.

- Each thread begins with the same units in each launch, whose memory is still in its caches. When
  it has none left, it helps the others.
- A step that is too short to wake other threads for runs on the calling thread alone. This is the
  case below 2 microseconds, and up to 10 if there are not several such steps in a row.
- After a step, threads wait actively for up to 100 microseconds, and then sleep.
- If a thread of the program launches while another one uses the threads, it runs its steps alone.

## GPUs

A GPU runs 32 or 64 work items together as a _wave_, which computes and loads in step. A _group_ has
256 work items. The number of a work item is its unit.

- **Products** give each item a block of up to 128 results, which stay in its registers. Larger
  blocks load the operands less often. Short products get smaller blocks, so that all compute units
  have work.
- **The last block moves back** if it would not be whole. It computes some results of its neighbor
  again, which is faster than loops for the rest. Steps that add to their result cannot do this.
- **What a wave shares.** Neighboring items have neighboring units, so they often need the same
  address or element. The compiler tells LLVM which numbers a wave has in common, and these are
  computed or loaded once.
- **Cheap results are computed again**, and not stored, as the memory of a GPU is slower than its
  arithmetic.
- **Updates of few elements**, like those of a histogram, go to a copy in memory of the group first.
  Then the group adds this copy to the result. This only happens for many updates.
- **Small elements.** Items may write different parts of one byte. These writes are atomic
  operations on the byte.

A launch puts the steps into the queue of the context, and returns. HIP runs the kernels, and
`amd_comgr` links them. Yo opens these libraries when they are first needed, so it works without
ROCm on a computer that has none.

## The same results

A kernel has the same results on all devices, apart from the rounding of floats:

- The order of a reduction is open, so a sum of floats may round in another way.
- A product and a sum may be joined to one operation that rounds once.
- Functions like `exp` that Yo computes in place have errors below 5 units in the last place. On a
  processor, the others come from the C library.

[Devices and buffers](../c/devices.md) tells how a program opens and uses a device, and which types
each one has.
