# Devices and memory

This page is about everything around a kernel: which device runs it, what is known about the device,
where the data is, and what stays for the next process. The [guide](guide.md) explains kernels, and
the [reference](reference.md) every function.

## Choose a device

| Name       | Device                                |
| ---------- | ------------------------------------- |
| `"cpu"`    | the processor                         |
| `"rocm"`   | the first GPU of AMD                  |
| `"rocm:N"` | GPU number `N` of AMD, counted from 0 |

`yo_count ("rocm")` is the number of GPUs, which is 0 if ROCm or its driver is missing. This program
takes a GPU if there is one:

```c
#include <stdio.h>
#include <yo.h>

int
main (void)
{
    yo_ctx_t *c = yo_count ("rocm") ? yo_open ("rocm") : NULL;

    if (!c)
        c = yo_open ("cpu");

    if (!c)
        return puts (yo_error ()), 1;

    const yo_info_t *d = yo_device (c);

    printf ("%s (%s), %u cores, vectors of %u bits, %zu MiB of memory\n",
            d->name, d->chip, d->cores, d->vector, d->memory >> 20);
    yo_close (c);

    return 0;
}
```

The same kernels run on all devices, with the same results apart from the rounding of floats. Only the
types differ.

## What is known about a device

`yo_device` returns a `yo_info_t`. A number that is not known is 0.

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

All devices store, load and choose elements of all types. They compute only with those that they have
instructions for. `yo_supports` tells which:

| Type                               | Processor          | GPU of AMD                                  |
| ---------------------------------- | ------------------ | ------------------------------------------- |
| integers of 1 to 128 bits          | yes                | yes                                         |
| `yo_f16`, `yo_bf16`, `yo_f32`      | yes                | yes                                         |
| `yo_f64`                           | yes                | yes, but not functions like `exp` and `sin` |
| `yo_f80`                           | x86                | no                                          |
| `yo_f128`                          | few, such as IBM Z | no                                          |
| `yo_f8e5m2`, `yo_f8e4m3fn`         | no                 | casts, on `gfx95` chips                     |
| `yo_f8e5m2fnuz`, `yo_f8e4m3fnuz`   | no                 | casts, on `gfx94` chips                     |
| the other small floats             | no                 | no                                          |

The functions that a GPU does not have for `yo_f64` are `exp`, `exp2`, `expm1`, `log`, `log2`,
`log10`, `log1p`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`,
`acosh`, `atanh`, `erf`, `erfc`, `cbrt`, `pow` and `atan2`.

A processor without instructions for `yo_bf16` computes it with `yo_f32` and rounds.

A kernel that computes with another type fails to compile. To use a small float on a device that
cannot convert it, `yo_bitcast` gives its bits as an integer.

```c
yo_type_t type = yo_supports (c, yo_f80) ? yo_f80 : yo_f64;
```

## Settings and threads

`yo_openx (name, threads, flags)` opens a device with settings. `threads` is the number of threads
that run kernels on a processor, with the thread that launches as one of them. For 0, there is one on
each physical core, and no context gets more than that. The environment variable `YO_THREADS` replaces
the number of cores for the whole process; set it before the program starts. The flag `yo_nocache`
turns the [cache on disk](#compiled-kernels) off for one context.

```c
yo_ctx_t *small = yo_openx ("cpu", 2, yo_nocache);
```

## Copies to and from a device

| Function                     | Copies                                                     |
| ---------------------------- | ---------------------------------------------------------- |
| `yo_bufwrite`, `yo_bufread`  | bytes from and to memory of the program                    |
| `yo_bufcopy`                 | from one buffer of the context to another, or within one   |
| `yo_buffill`                 | one byte to all places, usually 0                          |

All of them take effect in the order of the calls, together with the launches. Offsets and sizes are
in bytes. The memory that was given to a write can be used again as soon as the function returns.

```c
yo_buf_t *table = yo_bufnew (c, yo_f32, 100, 16);
yo_buf_t *backup = yo_bufnew (c, yo_f32, 100, 16);
float row[16] = { 1, 2, 3 };
size_t size = sizeof row;

/* Write row 7, copy it to row 8, read that one, and copy all of it. */
if (yo_buffill (table, 0) || yo_bufwrite (table, 7 * size, row, size)
    || yo_bufcopy (table, 8 * size, table, 7 * size, size)
    || yo_bufread (table, 8 * size, row, size)
    || yo_bufcopy (backup, 0, table, 0, yo_bufsize (table)))
    puts (yo_error ());
```

The two parts of a copy must not overlap. A part that reaches out of its buffer is an error, and
nothing is copied.

## Memory without copies

On a processor, a kernel works with the memory of the process, so no copy is needed.

**Read and write a buffer directly.** `yo_bufdata` is the memory of a buffer:

```c
yo_buf_t *b = yo_bufnew (c, yo_f32, 1000);
float *data = yo_bufdata (b);

if (data)
    for (int i = 0; i < 1000; i++)
        data[i] = i;
```

On a GPU, it is `NULL`, since the program cannot access that memory. Use `yo_bufwrite` and
`yo_bufread` for programs that run on both.

**Use memory of the program as a buffer.** `yo_bufwrap` makes a buffer from memory that is already
there, such as an array of another library or a file in memory. It has to be aligned to 64 bytes, and
has to live longer than the buffer. Yo does not free it:

```c
/* aligned_alloc needs a size that is a multiple of the alignment. */
float *mine = aligned_alloc (64, 1024 * sizeof *mine);
yo_buf_t *wrapped = yo_bufwrap (c, mine, yo_f32, 1024);

/* ... launches that use the buffer ... */

yo_buffree (wrapped);
free (mine);
```

For a GPU, the address has to be one of the GPU, as `hipMalloc` returns it. Wait with `yo_sync`
before you free such memory.

## Slices

`yo_bufsub (b, first, count)` is a buffer for a part of another, without a copy. It has the rows
`first` to `first + count - 1` of the first dimension. So a kernel for 32 rows can work on any 32 rows
of a large table:

```c
yo_buf_t *all = yo_bufnew (c, yo_f32, 320, 16);
yo_fn_t *f = yo_kernel (c, "increment");
yo_val_t x = yo_arg (f, yo_f32, 32, 16);

yo_store (f, x, yo_add (f, x, yo_num (f, x, 1)));

int failed = yo_buffill (all, 0);

for (int64_t first = 0; first < 320 && !failed; first += 32)
{
    yo_buf_t *part = yo_bufsub (all, first, 32);

    failed = yo_launch (f, part);
    yo_buffree (part);
}
```

- The slice has to begin at a multiple of 64 bytes, as kernels rely on this alignment. In a table of
  `yo_f32`, this is each row if the rows have a multiple of 16 elements. Otherwise only some rows can
  begin a slice.
- A slice has a type and a shape like any other buffer, and a slice of a slice works too.
- Free slices before the buffer, or do not use them after it. Freeing a slice does not free memory.
- Two slices without common elements can be arguments of one launch, also if the kernel stores into
  them.

## Order and waiting

Launches, copies and fills of a context take effect in the order of the calls. On a processor, all is
done when a function returns. On a GPU, launches, writes, copies and fills may still run, and:

- `yo_bufread` waits, as it needs the result,
- `yo_sync` waits for all work so far, and fails if some of it failed,
- `yo_idle` tells at once whether all work is done, without waiting.

```c
/* Do something else while a GPU works. */
while (!yo_idle (c))
    other_work ();

if (yo_sync (c))
    puts (yo_error ());
```

## Free memory

`yo_buffree` can be called at any time, as launches that use the buffer still finish. The context does
not give all freed memory back to the system, because new memory takes long to reserve:

- A processor keeps freed blocks from 1 MiB on, up to 512 MiB together.
- A GPU keeps all freed memory. It gives it back when there is not enough for something new.
- The temporary memory of kernels is shared by all kernels of the context, and stays for the next
  launch. `yo_fntmp` tells how much a compiled kernel needs.

`yo_trim` gives all of this back. Call it before other parts of the program need much memory. The next
launches reserve what they need again. `yo_memused` tells how much the context holds.

## Compiled kernels

A kernel is compiled once, and then found again:

1. **In the context.** Equal kernels of one context share their code.
2. **On disk.** Compiled kernels stay in `$HOME/.yo` for later processes. A file is only used for the
   same kernel, device and version of Yo.
3. **As bytes.** `yo_fnsave` gives a kernel to a function of the program, to keep it in a file or
   elsewhere.

The folder on disk is kept below 512 MiB, and can be deleted at any time. Problems with it are not
errors. `YO_HOME` names another folder, and `YO_CACHE=0` turns it off. The [compiler
page](compiler.md#the-cache) has more.

### Save a kernel

A writer is a function that gets the bytes, piece by piece. `yo_fnload` needs no compilation: the
kernel is ready to run, and its arguments are those of the kernel that was saved.

```c
#include <stdio.h>
#include <yo.h>

/* Where the bytes go. */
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
    const char *from = bytes;

    if (size > sizeof s->bytes - s->size)
        return 1;

    for (size_t i = 0; i < size; i++)
        s->bytes[s->size++] = from[i];

    return 0;
}

int
main (void)
{
    static store_t s;
    yo_ctx_t *c = yo_open ("cpu");

    if (!c)
        return puts (yo_error ()), 1;

    yo_fn_t *f = yo_kernel (c, "square");
    yo_val_t x = yo_arg (f, yo_i32, 4);

    yo_store (f, x, yo_mul (f, x, x));

    if (yo_fnsave (f, append, &s))
        return puts (yo_error ()), 1;

    /* The s.size bytes can be written to a file here, and read elsewhere. */
    yo_fn_t *g = yo_fnload (c, s.bytes, s.size);
    int32_t data[4] = { 1, 2, 3, 4 };
    yo_buf_t *b = yo_bufnew (c, yo_i32, 4);

    if (!g || yo_bufwrite (b, 0, data, sizeof data) || yo_launch (g, b)
        || yo_bufread (b, 0, data, sizeof data))
        return puts (yo_error ()), 1;

    printf ("%d %d %d %d\n", data[0], data[1], data[2], data[3]);
    yo_close (c);

    return 0;
}
```

```text
1 4 9 16
```

Saved kernels are not a format to give to others. They only work with the same version of Yo and the
same kind of device: a processor with the same name and features, or a GPU with the same chip. All
else is an error of `yo_fnload`. So keep the code that builds the kernel, and use it when loading
fails.

!!! danger

    The bytes contain machine code, which runs with all rights of the program. Yo finds damaged
    bytes, but not those that somebody changed on purpose. Only load kernels from places that nobody
    else can write to.

## Together with other HIP code

Work of Yo and of other libraries can share the memory and the order of one GPU, without waiting in
between.

- `yo_bufptr` is the address of a buffer for the device. Other libraries can read and write there.
- `yo_bufwrap` makes a buffer from an address of the device that others have reserved.
- `yo_queue` is the `hipStream_t` that all work of the context goes through. What is added to it runs
  after all launches so far, and before all later ones.

```c
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <yo.h>

int
main (void)
{
    yo_ctx_t *c = yo_open ("rocm");

    if (!c)
        return puts (yo_error ()), 1;

    yo_fn_t *f = yo_kernel (c, "increment");
    yo_val_t x = yo_arg (f, yo_i32, 1000);

    yo_store (f, x, yo_add (f, x, yo_num (f, x, 1)));

    /* Memory that HIP has reserved. */
    void *memory;

    if (hipMalloc (&memory, 4000) != hipSuccess)
        return puts ("no memory"), 1;

    yo_buf_t *b = yo_bufwrap (c, memory, yo_i32, 1000);
    hipStream_t queue = yo_queue (c);
    int32_t data[1000];

    /* HIP writes, and Yo adds 1 after that. */
    if (hipMemsetD32Async (memory, 41, 1000, queue) != hipSuccess
        || yo_launch (f, b) || yo_bufread (b, 0, data, sizeof data))
        return puts ("failed"), 1;

    printf ("%d %d\n", data[0], data[999]);
    yo_close (c);
    hipFree (memory);

    return 0;
}
```

```text
42 42
```

Work in other streams does not know about the order of this one. Use the events of HIP, or `yo_sync`.
If there are several GPUs, make the one of the context current with `hipSetDevice` before you call HIP
yourself. Yo leaves the current device of the thread as it was.

On a processor, the queue is `NULL`, and the address is that of `yo_bufdata`.

## Several contexts and threads

Only one thread may use a context at a time. This includes its kernels, values and buffers. There are
two ways to use Yo from several threads:

- **One context for each thread.** They share nothing but the cache on disk, and need no locks.
- **One context with a lock** around everything that uses it.

```c
#include <pthread.h>
#include <stdio.h>
#include <yo.h>

/* Fill 4 numbers with the one that argument points to, times 10. */
static void *
work (void *argument)
{
    int *number = argument;
    int32_t data[4] = { 0 };
    yo_ctx_t *c = yo_open ("cpu");

    if (!c)
        return NULL;

    yo_fn_t *f = yo_kernel (c, "fill");
    yo_val_t x = yo_arg (f, yo_i32, 4);

    yo_store (f, x, yo_int (f, yo_i32, 10 * *number));

    yo_buf_t *b = yo_bufnew (c, yo_i32, 4);

    if (yo_launch (f, b) || yo_bufread (b, 0, data, sizeof data))
        puts (yo_error ()); /* The error of this thread. */

    *number = data[3];
    yo_close (c);

    return NULL;
}

int
main (void)
{
    pthread_t threads[2];
    int numbers[2] = { 1, 2 };

    for (int i = 0; i < 2; i++)
        pthread_create (&threads[i], NULL, work, &numbers[i]);

    for (int i = 0; i < 2; i++)
        pthread_join (threads[i], NULL);

    printf ("%d %d\n", numbers[0], numbers[1]);

    return 0;
}
```

```text
10 20
```

A process has one group of threads for kernels on the processor, which all contexts share. While one
launch uses the group, others run on their calling threads alone.

To use a processor and a GPU together, or several GPUs, open one context for each. Objects of one
context cannot be used in another: build the kernel in each context, and copy the data through memory
of the program with `yo_bufread` and `yo_bufwrite`.

Keep the number of *processes* that use one GPU small. With eight at once, we saw copies that never
arrived, also in a program that only used HIP and not Yo. Tests of Yo on a GPU therefore run one
after another.
