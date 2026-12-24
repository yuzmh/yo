# Threads, shared memory and barriers

The kernels so far work on tiles: the group computes all of its elements together,
and Yo decides how the work is split. For a GPU, and for code that needs to control the
work itself, a kernel can use *threads* instead. Such a kernel is written for one
thread, and the group runs many of them side by side.

This kernel moves the value of each thread to the thread before it, within its group.
The steps are:

1. `yl.group(threads=T)` says that each group has `T` threads. It comes before
   anything else in the kernel.
2. `yl.thread_id()` is the number of this thread within its group.
3. `yl.shared(yl.i32, T)` allocates memory that all threads of the group share. Its
   contents are undefined at first.
4. Each thread writes its element, and `yl.barrier()` waits until all threads have
   written. Only after a barrier may a thread read what another one wrote.
5. Each thread reads the element of the next thread.

`yl.thread_range(axis)` is the number of this thread among all threads of the grid:
`group_id(axis) * threads + thread_id()`. The launch below runs two groups of `T` threads,
so `x` has `2 * T` elements.

## Which devices have threads

The number of threads that a device allows is `dev.max_threads`. The reference device
and the CPU have 1, so a kernel with more threads fails there:

```python
dev = yo.device("cpu")
assert dev.max_threads == 1
```

On a Vulkan device a group can have up to `max_threads` threads, which depends on the
GPU. The kernel is the same. Only the value of `T` changes. Launching `rotate` with a
`T` above `max_threads` raises `yo.Error`, which says how many threads the device
runs, as in "at most 1 threads, not 8".

The examples here use `T=1`, which every device has, so that they run anywhere.

```python
import yo
import yo.lang as yl


@yl.kernel
def rotate(x: yl.ptr(yl.i32), y: yl.ptr(yl.i32), T: yl.const):
    yl.group(threads=T)
    t = yl.thread_id()
    box = yl.shared(yl.i32, T)
    box[t] = x[yl.thread_range()]
    yl.barrier()
    y[yl.thread_range()] = box[(t + 1) % T]


dev = yo.device("cpu")
x = dev.array([10, 11], yl.i32)
y = dev.empty(2, yl.i32)
rotate[2](x, y, T=1)
assert y.tolist() == [10, 11]
```

## Kernels with threads use scalars

In a kernel with threads, values are scalars and vectors of one thread, not tiles. A
kernel that has `yl.group(threads=...)` cannot use tiles at all. Index the arrays with
`yl.thread_range()` to give each thread its own element.

## Barriers

`yl.barrier()` waits until all threads of the group have arrived. It also makes the
writes that the threads did before it visible to each other. Put a barrier between a
write to shared memory and any read of it by another thread. Each thread must reach
the same barrier. A barrier that only some threads reach is undefined, and it can hang
the GPU.

## Shared and private memory

- `yl.shared(dtype, count)` is memory for the whole group. Every thread sees the same
  elements.
- `yl.private(dtype, count)` is memory for one thread. Each thread has its own elements.

Both are indexed like an array, and both start with undefined contents. Shared memory is
limited, and the limit is a property of the device, which the Python device does not
report. Keep the count small.

## Subgroups

A subgroup is a part of the group, of a fixed number of threads, that runs together on
the hardware. `yl.group(threads=64, subgroup=32)` declares subgroups of 32 threads, and
then the functions below work within each subgroup:

| Function                 | Result for each thread                                        |
|--------------------------|---------------------------------------------------------------|
| `yl.sub_id()`            | the number of this subgroup within the group                  |
| `yl.sub_reduce(x, op)`   | the combination of `x` over all threads of the subgroup       |
| `yl.sub_scan(x, op)`     | the combination of `x` over this thread and the threads before it |

`op` is as in [Reductions and scans](reductions.md), and `"add"` by default. A scan
includes its own thread. A subgroup needs a device with that subgroup size, and the
software driver lavapipe has subgroups of 8 threads only.

<!-- skip: needs a GPU with 64 threads per group and subgroups of 32 -->
```python
@yl.kernel
def sums(y: yl.ptr(yl.i32)):
    yl.group(threads=64, subgroup=32)
    t = yl.thread_id()
    y[t] = yl.sub_reduce(1)
    y[64 + t] = yl.sub_scan(1) + yl.sub_id() * 32
```

## When to use threads

Use tiles unless you need one of these:

- explicit shared memory with a known layout, for example for a tile of a matrix that
  several threads read more than once;
- barriers and atomic operations between the threads of a group;
- subgroup operations, which the hardware does in one step.

The kernels that use threads have to be checked on a GPU. A wrong barrier or a wrong
index in shared memory is hard to find on the reference device, because it runs one
thread at a time.
