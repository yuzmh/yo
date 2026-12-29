# Devices

A _context_ is an open device with all that was made for it: buffers, kernels and compiled code.
This program takes a GPU if there is one, and else the processor:

```c
#include <assert.h>
#include <stdio.h>
#include <yo.h>

int
main (void)
{
    float x[4] = { 1, 2, 3, 4 };
    yo_ctx_t *c = yo_count ("rocm") ? yo_open ("rocm") : NULL;

    if (!c)
        c = yo_open ("cpu");

    if (!c)
        return puts (yo_lasterr ()), 1;

    yo_kern_t *f = yo_kernel (c, "twice");
    yo_val_t a = yo_arg (f, yo_f32, 4);

    yo_store (f, a, yo_add (f, a, a));

    yo_buf_t *b = yo_bufnew (c, yo_f32, 4);

    if (yo_bufwrite (b, 0, x, sizeof x) || yo_launch (f, b)
        || yo_bufread (b, 0, x, sizeof x))
        return puts (yo_lasterr ()), 1;

    assert (x[0] == 2 && x[3] == 8);
    yo_close (c);

    return 0;
}
```

## Open a device

| Name       | Device                                |
| ---------- | ------------------------------------- |
| `"cpu"`    | the processor                         |
| `"rocm"`   | the first GPU of AMD                  |
| `"rocm:N"` | GPU number `N` of AMD, counted from 0 |
| `"cuda"`   | the first GPU of NVIDIA               |
| `"cuda:N"` | GPU number `N` of NVIDIA              |

`yo_count ("rocm")` is the number of GPUs of AMD. It is 0 if ROCm or its driver is missing, and
`yo_open ("rocm")` tells why. `"cuda"` does the same with the driver of NVIDIA. `yo_count ("cpu")`
is 1, and other names give 0.

`yo_openx (name, threads, flags)` opens a device with settings, and `yo_open (name)` is
`yo_openx (name, 0, 0)`:

- `threads` is the most threads that a kernel uses on a processor, with the thread that launches it
  as one of them. 0 means one for each physical core. More than that are never used. A GPU ignores
  this.
- `flags` is 0 or `yo_nocache`, which leaves the [cache on disk](#compiled-kernels) alone.

```c
yo_ctx_t *two = yo_openx ("cpu", 2, yo_nocache);

assert (two && yo_device (two)->cores <= 2);
yo_close (two);
```

- The result is `NULL` after an error, such as `there is no device "gpu"; use "cpu", "rocm:0" or
  "cuda:0"`.
- A process can open a device several times. Contexts share nothing but the threads.
- The environment variable `YO_THREADS` replaces the number of cores for the whole process. Set it
  before the program starts. More in [Threads](threads.md).

`yo_close (c)` waits for all launches, and frees the context with its buffers, kernels and
functions. All pointers to them are invalid then. It cannot fail, so call `yo_sync` before if errors
of the last launches matter. `NULL` is fine.

## What is known about a device

`yo_device (c)` returns a `yo_info_t`, for as long as the context is open. Sizes are in bytes, and 0
if they are not known.

| Field    | Processor                                | GPU                                       |
| -------- | ---------------------------------------- | ----------------------------------------- |
| `name`   | the name that compilers use, as `znver3` | the product, as `AMD Radeon RX 6600`      |
| `chip`   | the same                                 | the architecture, as `gfx1032` or `sm_90` |
| `isgpu`  | 0                                        | 1                                         |
| `cores`  | the threads that run a kernel            | the compute units                         |
| `vector` | the bits of a vector                     | 32 bits for each work item of a wave      |
| `l1`     | the first cache of data of a core        | 0                                         |
| `l2`     | the second cache                         | the second cache                          |
| `l3`     | the last cache                           | 0                                         |
| `memory` | the memory of the computer               | the memory of the GPU                     |

The structure belongs to the context. For a processor, `cores` is what `threads` and `YO_THREADS`
leave.

## Supported types

All devices store, load and choose elements of all types, apart from `yo_f80`, which kernels for a
GPU cannot use at all. They only compute with those that they have instructions for:

| Type                             | Processor          | GPU of AMD                                  |
| -------------------------------- | ------------------ | ------------------------------------------- |
| integers of 1 to 128 bits        | yes                | yes                                         |
| `yo_f16`, `yo_bf16`, `yo_f32`    | yes                | yes                                         |
| `yo_f64`                         | yes                | yes, but not functions like `exp` and `sin` |
| `yo_f80`                         | x86                | no                                          |
| `yo_f128`                        | few, such as IBM Z | no                                          |
| `yo_f8e5m2`, `yo_f8e4m3fn`       | no                 | casts, on `gfx95` chips                     |
| `yo_f8e5m2fnuz`, `yo_f8e4m3fnuz` | no                 | casts, on `gfx94` chips                     |
| the other small floats           | no                 | no                                          |

- A kernel that computes with another type fails to compile, with
  `this device has no instructions for 'f128'` or `only casts compute with 'f8E5M2'; cast it`.
  `yo_supports (c, type)` tells this before. It is 0 for a wrong type.
- The functions that a GPU does not have for `yo_f64` are `exp`, `exp2`, `expm1`, `log`, `log2`,
  `log10`, `log1p`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`,
  `acosh`, `atanh`, `erf`, `erfc`, `cbrt`, `pow` and `atan2`.
- A processor without instructions for `yo_bf16` computes with `yo_f32` and rounds.
- A GPU of NVIDIA has the types of one of AMD, but no casts of small floats.
- `yo_bitcast` gives the bits of a small float as an integer, on all devices.

```c
yo_type_t type = yo_supports (c, yo_f80) ? yo_f80 : yo_f64;
char name[16];

assert (yo_typeby (yo_typename (type, name)) == type);
```

## Compiled kernels

A kernel is compiled once, and then found again:

- **In the context.** Equal kernels share their code. Two kernels are equal if they were built by
  the same calls. Their names do not matter.
- **On disk.** Compiled kernels stay in `$HOME/.yo` for later processes. A file is only used for the
  same kernel, device, number of threads and version of Yo.
- **As bytes.** `yo_ksave` gives a compiled kernel to a function of the program, and `yo_kload`
  makes a kernel of these bytes.

[Caches](../how/pipeline.md#caches) has the limits of the folder, and how to move it or to turn it
off.

### Save a kernel

`yo_ksave (f, write, user)` calls `write` with one piece of bytes after another, and with `user`.
`write` returns 0 to go on. Any other number ends the call with the error
`the kernel could not be written`. The number and size of the pieces are open. The kernel is
compiled first if that is still to do.

`yo_kload (c, bytes, size)` copies the bytes, so they can go away. They need no alignment. A loaded
kernel needs no compilation, and has the arguments of the one that was saved, but no name, no values
and no text. It cannot be changed or called, and it can be saved again.

```c
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <yo.h>

/* Where the bytes go.  */
struct store
{
    char bytes[1 << 16];
    size_t size;
};

typedef struct store store_t;

static int
append (void *user, const void *bytes, size_t size)
{
    store_t *s = user;

    if (size > sizeof s->bytes - s->size)
        return 1;

    memcpy (s->bytes + s->size, bytes, size);
    s->size += size;

    return 0;
}

int
main (void)
{
    static store_t s;
    int32_t x[4] = { 1, 2, 3, 4 };
    yo_ctx_t *c = yo_open ("cpu");

    if (!c)
        return puts (yo_lasterr ()), 1;

    yo_kern_t *f = yo_kernel (c, "square");
    yo_val_t a = yo_arg (f, yo_i32, 4);

    yo_store (f, a, yo_mul (f, a, a));

    if (yo_ksave (f, append, &s))
        return puts (yo_lasterr ()), 1;

    /* The s.size bytes can go to a file here, and come back later.  */
    yo_kern_t *g = yo_kload (c, s.bytes, s.size);
    yo_buf_t *b = yo_bufnew (c, yo_i32, 4);

    if (!g || yo_bufwrite (b, 0, x, sizeof x) || yo_launch (g, b)
        || yo_bufread (b, 0, x, sizeof x))
        return puts (yo_lasterr ()), 1;

    assert (x[0] == 1 && x[1] == 4 && x[2] == 9 && x[3] == 16);
    yo_close (c);

    return 0;
}
```

`yo_kload` returns `NULL` for bytes that it cannot use:

| Text                                               | Reason                                                                      |
| -------------------------------------------------- | --------------------------------------------------------------------------- |
| this is not a kernel that this version of Yo saved | other bytes, or another build of the library                                |
| the saved kernel is damaged                        | the size or the check sum is wrong                                          |
| the kernel was saved for another kind of device    | another name or other features of the processor, or another chip of the GPU |

The number of threads may differ. Keep the code that builds the kernel, for when loading fails.

!!! danger

    The bytes contain machine code, which runs with all rights of the program. Yo finds damaged
    bytes, but not those that somebody changed on purpose. Only load kernels from places that nobody
    else can write to.

## Together with HIP

Other libraries can work on the same GPU, in one order with Yo and without waiting in between:

- `yo_queue (c)` is the `hipStream_t` or `CUstream` that all work of the context goes through. What
  is added to it runs after all launches so far, and before all later ones. It belongs to the
  context.
- `yo_bufptr (b)` is the address of a buffer on the device.
- `yo_bufwrap` makes a buffer of an address that others have reserved.

<!-- skip -->

```c
#include <assert.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <yo.h>

int
main (void)
{
    int32_t data[1000];
    void *memory;
    yo_ctx_t *c = yo_open ("rocm");

    if (!c)
        return puts (yo_lasterr ()), 1;

    yo_kern_t *f = yo_kernel (c, "increment");
    yo_val_t x = yo_arg (f, yo_i32, 1000);

    yo_store (f, x, yo_add (f, x, yo_num (f, x, 1)));

    if (hipMalloc (&memory, sizeof data) != hipSuccess)
        return puts ("no memory"), 1;

    yo_buf_t *b = yo_bufwrap (c, memory, yo_i32, 1000);
    hipStream_t queue = yo_queue (c);

    /* HIP writes, and Yo adds 1 after that.  */
    if (hipMemsetD32Async (memory, 41, 1000, queue) != hipSuccess
        || yo_launch (f, b) || yo_bufread (b, 0, data, sizeof data))
        return puts ("failed"), 1;

    assert (data[0] == 42 && data[999] == 42);
    yo_close (c);
    hipFree (memory);

    return 0;
}
```

Work in other streams knows nothing about this order: use the events of HIP for it, or `yo_sync`.
With several GPUs, call `hipSetDevice` for the one of the context before you call HIP. Yo leaves the
current device of the thread as it was. For a processor, the queue is `NULL`.
