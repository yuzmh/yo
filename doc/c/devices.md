# Devices and buffers

A _context_ is an open device with all that was made for it: buffers, kernels and compiled code. A
_buffer_ is memory of the device with a type and a shape. This program takes a GPU if there is one,
and else the processor:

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
        return puts (yo_error ()), 1;

    yo_fn_t *f = yo_kernel (c, "twice");
    yo_val_t a = yo_arg (f, yo_f32, 4);

    yo_store (f, a, yo_add (f, a, a));

    yo_buf_t *b = yo_bufnew (c, yo_f32, 4);

    if (yo_bufwrite (b, 0, x, sizeof x) || yo_launch (f, b)
        || yo_bufread (b, 0, x, sizeof x))
        return puts (yo_error ()), 1;

    assert (x[0] == 2 && x[3] == 8);
    yo_close (c);

    return 0;
}
```

## Open a device

| Name       | Device                                                      |
| ---------- | ----------------------------------------------------------- |
| `"cpu"`    | the processor                                               |
| `"rocm"`   | the first GPU of AMD                                        |
| `"rocm:N"` | GPU number `N` of AMD, counted from 0                       |

`yo_count ("rocm")` is the number of GPUs. It is 0 if ROCm or its driver is missing.

`yo_openx (name, threads, flags)` opens a device with settings:

- `threads` is the most threads that a kernel uses on a processor, with the thread that launches it
  as one of them. 0 means one for each physical core. More than that are never used.
- `flags` is 0 or `yo_nocache`, which leaves the [cache on disk](#compiled-kernels) alone.

```c
yo_ctx_t *two = yo_openx ("cpu", 2, yo_nocache);

assert (two && yo_device (two)->cores <= 2);
yo_close (two);
```

The environment variable `YO_THREADS` replaces the number of cores for the whole process. Set it
before the program starts.

## What is known about a device

`yo_device (c)` returns a `yo_info_t`, for as long as the context is open. Sizes are in bytes, and 0
if they are not known.

| Field    | Processor                                | GPU                                       |
| -------- | ---------------------------------------- | ----------------------------------------- |
| `name`   | the name that compilers use, as `znver3` | the product, as `AMD Radeon RX 6600`      |
| `chip`   | the same                                 | the name that compilers use, as `gfx1032` |
| `isgpu`  | 0                                        | 1                                         |
| `cores`  | the threads that run a kernel            | the compute units                         |
| `vector` | the bits of a vector                     | 32 bits for each work item of a wave      |
| `l1`     | the first cache of data of a core        | 0                                         |
| `l2`     | the second cache                         | the second cache                          |
| `l3`     | the last cache                           | 0                                         |
| `memory` | the memory of the computer               | the memory of the GPU                     |

## Supported types

All devices store, load and choose elements of all types. They only compute with those that they
have instructions for:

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

- A kernel that computes with another type fails to compile. `yo_supports (c, type)` tells this
  before.
- The functions that a GPU does not have for `yo_f64` are `exp`, `exp2`, `expm1`, `log`, `log2`,
  `log10`, `log1p`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`,
  `acosh`, `atanh`, `erf`, `erfc`, `cbrt`, `pow` and `atan2`.
- A processor without instructions for `yo_bf16` computes with `yo_f32` and rounds.
- `yo_bitcast` gives the bits of a small float as an integer, on all devices.

```c
yo_type_t type = yo_supports (c, yo_f80) ? yo_f80 : yo_f64;
char name[16];

assert (yo_typeby (yo_typename (type, name)) == type);
```

## Buffers

`yo_bufnew (c, type, ...)` makes a buffer with 0 to 8 dimensions. Its contents are undefined, so
write to it before a kernel loads from it. The elements lie in the order of rows without gaps, like
those of an array in C.

These functions move bytes. They take effect in the order of the calls, together with the launches:

| Function                                    | Effect                                                    |
| ------------------------------------------- | --------------------------------------------------------- |
| `yo_bufwrite (b, at, from, size)`           | copies memory of the program into `b`, from byte `at` on  |
| `yo_bufread (b, at, to, size)`              | copies bytes of `b` to memory of the program              |
| `yo_bufcopy (b, at, from, fromat, size)`    | copies from one buffer to another, or within one          |
| `yo_buffill (b, byte)`                      | sets all bytes of `b`                                     |

```c
yo_buf_t *table = yo_bufnew (c, yo_f32, 100, 16);
float row[16] = { 1, 2, 3 }, back[16];
size_t size = sizeof row;

/* Write row 7, copy it to row 8, and read that one.  */
if (yo_buffill (table, 0) || yo_bufwrite (table, 7 * size, row, size)
    || yo_bufcopy (table, 8 * size, table, 7 * size, size)
    || yo_bufread (table, 8 * size, back, size))
    puts (yo_error ());

assert (back[0] == 1 && back[2] == 3 && back[3] == 0);
assert (yo_bufsize (table) == 100 * size && yo_bufdim (table, 0) == 100);
```

A part that reaches out of its buffer is an error, and so are two parts of a copy that overlap.
Nothing is copied then. The memory given to `yo_bufwrite` can be used again as soon as it returns.

An element takes the next power of two of its bits, so 17 bits take 32. Elements of 1, 2 and 4 bits
are _packed_: a byte has several, with the first one in the lowest bits. `yo_typesize (type, count)`
is the number of bytes for `count` elements.

## Memory without copies

On a processor, kernels work with the memory of the process. `yo_bufdata` is the address of a
buffer, to use it like an array:

```c
yo_buf_t *b = yo_bufnew (c, yo_i32, 1000);
int32_t *data = yo_bufdata (b);

if (data)
    for (int i = 0; i < 1000; i++)
        data[i] = i;
```

It is `NULL` for a GPU, as the program cannot use that memory.

`yo_bufwrap` is the other way: a buffer for memory that is already there, such as an array of
another library.

```c
/* The size has to be a multiple of the alignment.  */
float *mine = aligned_alloc (64, 1024 * sizeof *mine);
yo_buf_t *b = yo_bufwrap (c, mine, yo_f32, 1024);

if (!b || yo_buffill (b, 0) || yo_sync (c))
    puts (yo_error ());

yo_buffree (b);
free (mine);
```

- The memory is aligned to 64 bytes, and lives longer than the buffer. Yo does not free it.
- For a GPU, it is an address of the GPU, as `hipMalloc` returns it.
- Wait with `yo_sync` before you free it.

## Slices

A _slice_ is a buffer for some rows of another one, whose memory it shares. `yo_bufsub (b, first,
count)` has the rows `first` to `first + count - 1` of the first dimension. So a kernel for 32 rows
works on any 32 rows of a table:

```c
yo_buf_t *all = yo_bufnew (c, yo_i32, 320, 16);
yo_fn_t *f = yo_kernel (c, "increment");
yo_val_t x = yo_arg (f, yo_i32, 32, 16);

yo_store (f, x, yo_add (f, x, yo_num (f, x, 1)));

int failed = yo_buffill (all, 0);

for (int64_t first = 0; first < 320 && !failed; first += 32)
{
    yo_buf_t *part = yo_bufsub (all, first, 32);

    failed = yo_launch (f, part);
    yo_buffree (part);
}

int32_t last = 0;

if (failed || yo_bufread (all, 319 * 16 * sizeof last, &last, sizeof last))
    puts (yo_error ());

assert (last == 1);
```

- A slice begins at a multiple of 64 bytes. In a table of `yo_f32`, each row does so if rows have a
  multiple of 16 elements.
- A slice has a type and a shape like any buffer. A slice of a slice works too.
- Free slices before their buffer. Freeing one does not free the memory.
- Slices without common rows can be arguments of one launch, also if the kernel stores into them.

## Order and waiting

Launches, copies and fills of a context take effect in the order of the calls. On a processor, all
is done when a function returns. A GPU may still work, and

- `yo_bufread` waits, as it needs the result;
- `yo_sync` waits for all work so far, and fails if some of it failed;
- `yo_idle` returns at once: 1 if all work is done, and 0 if not.

```c
/* Do something else while a GPU works.  */
while (!yo_idle (c))
    other_work ();

if (yo_sync (c))
    puts (yo_error ());
```

## Free memory

`yo_buffree` can be called at any time, as launches that use the buffer still finish. The context
keeps freed memory for later, because new memory takes long to get:

- A processor keeps freed blocks from 1 MiB on, up to 512 MiB together.
- A GPU keeps all freed memory, and gives it back when there is not enough for something new.
- The memory for results between the steps of a kernel is shared by all kernels of the context.

`yo_trim (c)` gives all of this back to the system, and `yo_memused (c)` is the number of bytes that
the context holds.

## Compiled kernels

A kernel is compiled once, and then found again:

- **In the context.** Equal kernels share their code.
- **On disk.** Compiled kernels stay in `$HOME/.yo` for later processes. A file is only used for the
  same kernel, device and version of Yo.
- **As bytes.** `yo_fnsave` gives a compiled kernel to a function of the program, and `yo_fnload`
  makes a kernel of these bytes.

[Caches](../how/pipeline.md#caches) has the limits of the folder, and how to move it or to turn it
off.

### Save a kernel

`yo_fnsave (f, write, user)` calls `write` with one piece of bytes after another. `write` returns 0
to go on. A loaded kernel needs no compilation, and has the arguments of the one that was saved.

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
        return puts (yo_error ()), 1;

    yo_fn_t *f = yo_kernel (c, "square");
    yo_val_t a = yo_arg (f, yo_i32, 4);

    yo_store (f, a, yo_mul (f, a, a));

    if (yo_fnsave (f, append, &s))
        return puts (yo_error ()), 1;

    /* The s.size bytes can go to a file here, and come back later.  */
    yo_fn_t *g = yo_fnload (c, s.bytes, s.size);
    yo_buf_t *b = yo_bufnew (c, yo_i32, 4);

    if (!g || yo_bufwrite (b, 0, x, sizeof x) || yo_launch (g, b)
        || yo_bufread (b, 0, x, sizeof x))
        return puts (yo_error ()), 1;

    assert (x[0] == 1 && x[1] == 4 && x[2] == 9 && x[3] == 16);
    yo_close (c);

    return 0;
}
```

`yo_fnload` fails for bytes of another version of Yo, or of another kind of device: a processor with
another name or other features, or a GPU with another chip. So keep the code that builds the kernel,
for when loading fails.

!!! danger

    The bytes contain machine code, which runs with all rights of the program. Yo finds damaged
    bytes, but not those that somebody changed on purpose. Only load kernels from places that nobody
    else can write to.

## Together with HIP

Other libraries can work on the same GPU, in one order with Yo and without waiting in between:

- `yo_queue (c)` is the `hipStream_t` that all work of the context goes through. What is added to it
  runs after all launches so far, and before all later ones.
- `yo_bufptr (b)` is the address of a buffer on the device.
- `yo_bufwrap` makes a buffer of an address that others have reserved.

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
        return puts (yo_error ()), 1;

    yo_fn_t *f = yo_kernel (c, "increment");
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

## Several contexts and threads

Only one thread at a time may use a context, with its kernels, values and buffers. Several threads
have a context each, or share one with a lock around everything that uses it.

```c
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <yo.h>

/* Replace the number at ARG by ten times itself.  */
static void *
work (void *arg)
{
    int32_t *number = arg;
    yo_ctx_t *c = yo_open ("cpu");

    if (!c)
        return NULL;

    yo_fn_t *f = yo_kernel (c, "ten");
    yo_val_t x = yo_arg (f, yo_i32);

    yo_store (f, x, yo_mul (f, x, yo_num (f, x, 10)));

    yo_buf_t *b = yo_bufnew (c, yo_i32);

    if (yo_bufwrite (b, 0, number, sizeof *number) || yo_launch (f, b)
        || yo_bufread (b, 0, number, sizeof *number))
        puts (yo_error ()); /* The error of this thread.  */

    yo_close (c);

    return NULL;
}

int
main (void)
{
    pthread_t threads[2];
    int32_t numbers[2] = { 1, 2 };

    for (int i = 0; i < 2; i++)
        pthread_create (&threads[i], NULL, work, &numbers[i]);

    for (int i = 0; i < 2; i++)
        pthread_join (threads[i], NULL);

    assert (numbers[0] == 10 && numbers[1] == 20);

    return 0;
}
```

- All contexts of a process share one group of threads for kernels on the processor. While one
  launch uses it, others run on their calling threads alone.
- For several devices, open a context for each, and build the kernel in each. Data goes from one to
  the other through `yo_bufread` and `yo_bufwrite`.
- Keep the number of _processes_ on one GPU small. With eight at once, copies of HIP sometimes never
  arrive, also without Yo.
