# Processors and GPUs

A step of a kernel is a nest of loops, divided into _units_ of work. On a processor, threads run the
units. On a GPU, each work item runs one. This page tells how the compiler cuts the loops for both.

```c
/* The largest product of this kernel is cut for the caches of a processor, or
   into blocks for the work items of a GPU.  */
yo_kern_t *f = yo_kernel (c, "product");
yo_val_t a = yo_arg (f, yo_f32, 256, 512), b = yo_arg (f, yo_f32, 512, 128);
yo_val_t r = yo_arg (f, yo_f32, 256, 128);
yo_val_t i = yo_axis (f, 256), j = yo_axis (f, 128), k = yo_axis (f, 512);
yo_val_t ab = yo_mul (f, yo_load (f, a, i, k), yo_load (f, b, k, j));

yo_store (f, r, yo_sum (f, ab, k), i, j);

if (yo_compile (f))
    puts (yo_lasterr ());

assert (yo_ksteps (f) >= 1);
```

`YO_DUMP=step` shows the units of each step; see [Look inside](pipeline.md#look-inside).

## Processors

### Shapes of loops

The stage `tile.cc` chooses between these shapes of loops:

- **Products** compute a block of results that fills the registers: up to two vectors wide and up to
  eight rows high. Its size depends on the number and the width of the registers. Loops for the rest
  follow the whole blocks. The sum is cut into pieces whose shared data stays in the first cache,
  and a unit has as many rows as fit into half of the second one.
- **Sums** along a few rows of a matrix run at once, four at a time, so that what they all read is
  loaded once.
- **Transpositions** go through squares of 8 by 8 elements. If the rows do not stay in the first
  cache, squares of whole cache lines come first.
- **Single bits** next to larger elements are taken a word at a time.
- **All others** run element by element, and LLVM makes vectors of them.

Other stages help with memory and arithmetic:

- **Rows that are far apart**, by 1 KiB or more, are loaded before they are needed, as processors
  only find the next line of the same row by themselves.
- **Pairs.** Processors of the x86 family have an instruction that multiplies integers of 16 bits
  and adds two products to a sum of 32 bits. Sums of products of integers with at most 16 bits use
  it.
- **Large results** are written past the caches, if the step does not read them again. This saves
  loading the old contents. It happens on x86 if all memory of the step takes at least twice the
  last cache, and the result half of it.

Products with [dynamic lengths](pipeline.md#dynamic-lengths), and large ones whose last blocks are
not whole, have no loops for the rest. At the ends, they compute a whole block in memory of its own,
and keep the part that is needed. While the step runs, it decides whether to copy the operands.

### Units

The compiler estimates the time of a step from its operations, and cuts one of the outer loops:

- It takes the first loop with at least 32 iterations, or else the longest one, so that units write
  memory of their own.
- There are at most 96 units, and each one has at least about 500 nanoseconds of work. So a short
  step has one unit.
- Two units never write to the same byte, and units along a row begin at a cache line.

Updates are different, as several of them can change one element:

- If the first position is an axis, each unit has rows of its own.
- If there are at least 65536 updates, and eight for each element and thread, each thread works on a
  copy of the memory, and the copies are combined at the end. This is not done for memory above 256
  KiB, elements below 8 bits, dynamic lengths, and for stores without an operation.
- All others run on one thread.

### Threads

There is one thread for each physical core, and all contexts of a process share them.

- A step is given to at most as many threads as the context has. The thread that launches is one of
  them.
- Each thread begins with the same units in each launch, whose memory is still in its caches. When
  it has none left, it waits for about a microsecond, and then helps the others from their last unit
  on. So a thread that the system interrupts gets less work.
- A step that is too short to wake other threads for runs on the calling thread alone. This is the
  case below 2 microseconds, and up to 10 if there are not several such steps in a row: four others
  before it, with at most 50 microseconds between them.
- After a step, threads wait actively for up to 100 microseconds, and then sleep.
- If a thread of the program launches while another one uses the threads, it runs its steps alone.
- Copies from 1 MiB on and long fills use the threads too, in pieces of 256 KiB.

The caller waits until all units are done, and not for the threads. So one that still sleeps does
not hold up a launch. [Threads](../c/threads.md) has the rules for a program.

### Memory

Buffers begin at a multiple of 64 bytes, a cache line. Those of 1 MiB or more begin at a multiple of
2 MiB, and Yo asks the system for large pages for them.

## GPUs

A GPU runs 32 or 64 work items together as a _wave_, which computes and loads in step. A _group_ has
256 work items. The number of a work item is its unit.

### Items and groups

- All loops without an order are distributed, so a step has as many units as results, or as blocks
  of results. A launch asks for one work item for each unit, in groups of 256. The items of the last
  group that have no unit end at once.
- Inside a group, the units are a rectangle of blocks, and each wave is a part of a row. So the
  items of a wave read from the same cache lines.
- A step has less than 2^32 units, or else the launch fails with
  `a step has 5000000000 units, which are too many for the GPU`.
- A sum with fewer results than the GPU can use is [cut into
  pieces](pipeline.md#2-loops-without-an-order) before.

### Shapes of loops

- **Products** give each item a block of up to 128 results, which stay in its registers. Larger
  blocks load the operands less often. Short products get smaller blocks, so that all compute units
  have work: 512 items for each, or twice as many for the largest blocks. With dynamic lengths, a
  block has at most 32 results.
- **Transpositions** give each item a block of 4 by 8 elements.
- **The last block moves back** if it would not be whole. It computes some results of its neighbor
  again, which is faster than loops for the rest. Steps that add to their result cannot do this.
- **What a wave shares.** Neighboring items have neighboring units, so they often need the same
  address or element. The compiler tells LLVM which numbers a wave has in common, and these are
  computed or loaded once.
- **Cheap results are computed again**, and not stored, as the memory of a GPU is slower than its
  arithmetic.
- **Updates of few elements**, like those of a histogram, go to a copy in memory of the group first.
  Then the group adds this copy to the result. This only happens for many updates of elements with
  32 or 64 bits, and for at most 16 KiB of them. All other updates are atomic operations on the
  memory of the GPU.
- **Small elements.** Items may write different parts of one byte. These writes are atomic
  operations on the byte.

### The queue

A launch puts the steps into the queue of the context, and returns. HIP runs the kernels, and
`amd_comgr` links them. For a GPU of NVIDIA, both is work of its driver, which also compiles the PTX
of LLVM for the chip. Yo opens these libraries when they are first needed, so it works on a computer
without them.

- The queue is one stream of the driver, which runs its work in order. Each step waits for the one
  before.
- Copies between the program and the GPU go through memory that the system cannot move: 8 MiB for
  each direction, in four pieces. While the GPU copies one, the program fills another. So
  `yo_bufwrite` returns as soon as the last bytes are in this memory.
- A condition of a kernel is a copy of one byte to the program, which waits for all work before it.

## The same results

A kernel has the same results on all devices, apart from the rounding of floats:

- The order of a reduction is open, so a sum of floats may round in another way.
- A product and a sum may be joined to one operation that rounds once.
- Functions like `exp` that Yo computes in place have errors below 5 units in the last place. On a
  processor, the others come from the C library.
- What is [undefined](../c/errors.md#what-is-not-found) can differ between devices, and from one
  launch to the next.

Integers are the same in each launch. For floats, Yo does not promise the same bits each time: the
updates of a GPU, for example, come in any order.

[Devices](../c/devices.md) tells how a program opens and uses a device, and which types each one
has.
