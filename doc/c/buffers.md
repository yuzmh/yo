# Buffers

A _buffer_ is memory of a device with a type and a shape. A launch gets one buffer for each argument
of the kernel. The program copies data to buffers and from them, or works with their memory at once.

```c
yo_buf_t *table = yo_bufnew (c, yo_f32, 100, 16);
float row[16] = { 1, 2, 3 }, back[16] = { 0 };
size_t size = sizeof row;

/* Write row 7, copy it to row 8, and read that one.  */
if (yo_buffill (table, 0) || yo_bufwrite (table, 7 * size, row, size)
    || yo_bufcopy (table, 8 * size, table, 7 * size, size)
    || yo_bufread (table, 8 * size, back, size))
    puts (yo_lasterr ());

assert (back[0] == 1 && back[2] == 3 && back[3] == 0);
assert (yo_bufsize (table) == 100 * size && yo_bufdim (table, 0) == 100);
```

## Make a buffer

`yo_bufnew (c, type, ...)` makes a buffer with 0 to 8 dimensions, each with a length above 0.
`yo_bufnew (c, yo_f32)` has a single element. `yo_bufnewv (c, type, rank, shape)` takes the lengths
as an array. The result is `NULL` after an error:

| Text                                        | Reason                                      |
| ------------------------------------------- | ------------------------------------------- |
| a buffer has 0 to 8 dimensions              | there are more                              |
| a buffer needs a valid type                 | the type is 0, or an integer above 128 bits |
| dimension 1 of a buffer is less than 1      | a length is 0 or negative, or a dynamic one |
| the buffer is too large                     | it would take more than 2^46 bytes          |
| there is no memory for a buffer of 64 bytes | the system or the GPU has none left         |

- The contents are undefined, so write to it before a kernel loads from it.
- The elements lie in the order of rows without gaps, like those of an array in C. The first one is
  at a multiple of 64 bytes.
- An element takes the next power of two of its bits, and small ones share a byte; see [Elements in
  memory](types.md#elements-in-memory). `yo_typesize (type, count)` is the number of bytes for
  `count` elements.
- All [types](types.md) work on all devices, also those that kernels cannot compute with.

## Ask about a buffer

| Function           | Answer                                              |
| ------------------ | --------------------------------------------------- |
| `yo_bufctx (b)`    | the context                                         |
| `yo_buftype (b)`   | the type of the elements                            |
| `yo_bufrank (b)`   | the number of dimensions                            |
| `yo_bufdim (b, i)` | the length of dimension `i`, or -1 if there is none |
| `yo_bufcount (b)`  | the number of elements, 1 without dimensions        |
| `yo_bufsize (b)`   | the size in bytes, rounded up to a whole one        |
| `yo_bufptr (b)`    | the address on the device                           |
| `yo_bufdata (b)`   | the address for the program, or `NULL` for a GPU    |

None of them takes `NULL`, and none of them fails.

## Copies

These functions move bytes. They take effect in the order of the calls, together with the launches:

| Function                                 | Effect                                                   |
| ---------------------------------------- | -------------------------------------------------------- |
| `yo_bufwrite (b, at, from, size)`        | copies memory of the program into `b`, from byte `at` on |
| `yo_bufread (b, at, to, size)`           | copies bytes of `b` to memory of the program             |
| `yo_bufcopy (b, at, from, fromat, size)` | copies from one buffer to another, or within one         |
| `yo_buffill (b, byte)`                   | sets all bytes of `b`                                    |

- They return 0 on success, and -1 on errors. Nothing is copied after a wrong argument.
- Offsets and sizes count bytes, and not elements. They need no alignment. A size of 0 does nothing.
- A part that reaches out of its buffer is an error, such as
  `16 bytes from byte 8 are more than the 16 bytes of the buffer`.
- The two parts of `yo_bufcopy` must not overlap, and both buffers belong to one context. Types and
  shapes do not matter.
- A buffer or a pointer that is `NULL` is an error, also for 0 bytes.
- `yo_bufwrite` has read all of `from` when it returns, so this memory can be used again.
- `yo_buffill (b, 0)` makes zeros of all types but `yo_f8e8m0fnu`, which has none.

## Order and waiting

Launches, copies and fills of a context take effect in the order of the calls. On a processor, all
is done when a function returns. A GPU may still work:

| Function                   | Waits on a GPU                                                      |
| -------------------------- | ------------------------------------------------------------------- |
| `yo_launch`                | no, unless the kernel has a [condition or `yo_while`](loops.md)     |
| `yo_bufwrite`              | for a place in 8 MiB of memory for copies, so mostly for large ones |
| `yo_bufcopy`, `yo_buffill` | no                                                                  |
| `yo_bufread`               | for all work before it, as it needs the result                      |
| `yo_sync`                  | for all work so far, and fails if some of it failed                 |
| `yo_idle`                  | no: it returns 1 if all work is done, and 0 if not                  |
| `yo_buffree`               | no                                                                  |
| `yo_trim`, `yo_close`      | for all work so far                                                 |
| `yo_kfree`                 | for all work so far, if no other kernel has the same code           |

<!-- skip -->

```c
/* Do something else while a GPU works.  */
while (!yo_idle (c))
    other_work ();

if (yo_sync (c))
    puts (yo_lasterr ());
```

If a kernel fails on the GPU, for example by a position out of bounds, the launch itself succeeds.
`yo_bufread` and `yo_sync` report it later. The GPU is lost for the process then in most cases, and
the contents of all buffers are undefined.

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

It is `NULL` for a GPU, as the program cannot use that memory. The address stays the same for as
long as the buffer lives, and is at a multiple of 64 bytes. No launch is running when a function has
returned, so nothing has to be locked.

`yo_bufwrap (c, ptr, type, ...)` is the other way: a buffer for memory that is already there, such
as an array of another library.

```c
/* The size has to be a multiple of the alignment.  */
float *mine = aligned_alloc (64, 1024 * sizeof *mine);
yo_buf_t *b = yo_bufwrap (c, mine, yo_f32, 1024);

if (!b || yo_buffill (b, 0) || yo_sync (c))
    puts (yo_lasterr ());

yo_buffree (b);
free (mine);
```

- The memory is aligned to 64 bytes, or else `yo_bufwrap` returns `NULL` with
  `the memory of a buffer has to be aligned to 64 bytes`. Use `_Alignas (64)` or `aligned_alloc`,
  since `malloc` only promises 16.
- It has at least as many bytes as the type and the shape need. Yo cannot check this.
- It lives longer than the buffer, and Yo does not free it. `yo_buffree` only frees the buffer.
- For a GPU, it is an address of the GPU, as `hipMalloc` returns it, and not one of the program.
- Wait with `yo_sync` before you free the memory. For a processor, this returns at once.
- Two buffers for the same memory are allowed, but not as arguments of one launch that stores into
  one of them.

## Slices

A _slice_ is a buffer for some rows of another one, whose memory it shares.
`yo_bufsub (b, first, count)` has the rows `first` to `first + count - 1` of the first dimension. So
a kernel for 32 rows works on any 32 rows of a table:

```c
yo_buf_t *all = yo_bufnew (c, yo_i32, 320, 16);
yo_kern_t *f = yo_kernel (c, "increment");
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
    puts (yo_lasterr ());

assert (last == 1);
```

- A slice begins at a multiple of 64 bytes, or else this is the error
  `a part has to begin at a multiple of 64 bytes`. In a table of `yo_f32`, each row does so if rows
  have a multiple of 16 elements.
- `count` is at least 1, and all rows are in `b`. `b` has at least one dimension.
- A slice has the type of `b`, and its shape apart from the first length. It works like any buffer,
  and a slice of a slice works too.
- Free slices before their buffer. Freeing one does not free the memory.
- Slices without common rows can be arguments of one launch, also if the kernel stores into them.

Making a slice takes little time and no memory of the device, so it can be done for each launch.

## Views

A _view_ gives the same memory another type or shape. `yo_bufview (b, at, type, ...)` is a buffer
that begins at byte `at` of `b`, with any type and any lengths:

```c
yo_buf_t *b = yo_bufnew (c, yo_f32, 4, 16);
uint32_t bits = 0x3f800000;
float back = 0;

/* The second row as integers, and all elements in one dimension.  */
yo_buf_t *row = yo_bufview (b, 64, yo_u32, 16);
yo_buf_t *flat = yo_bufview (b, 0, yo_f32, 64);

if (!row || !flat || yo_buffill (b, 0)
    || yo_bufwrite (row, 0, &bits, sizeof bits)
    || yo_bufread (flat, 16 * sizeof back, &back, sizeof back))
    puts (yo_lasterr ());

assert (back == 1 && yo_bufptr (flat) == yo_bufptr (b));

yo_buffree (row);
yo_buffree (flat);
yo_buffree (b);
```

- `at` is a multiple of 64 bytes, and need not be the start of a row.
- The view ends inside of `b`, or else `the view reaches out of the 256 bytes`. It may be shorter
  than the rest. So a view beyond the last byte is an error too.
- `yo_bufviewv (b, at, type, rank, shape)` takes the lengths as an array.
- Nothing is converted. A kernel that loads through the view gets the bits as the other type.
- Views of views and of slices work. Free each one before the buffer that it was made of.
- A view shares its memory with `b`, so both cannot be arguments of a launch that stores into one of
  them.

Use a view to change the number of dimensions, to work on many small elements as words, or to put
arrays of several types into one buffer.

## Free memory

`yo_buffree (b)` can be called at any time, also with `NULL`: launches that use the buffer still
finish. Use neither the buffer nor its slices and views after it. The context frees all that is left
in `yo_close`.

The context keeps freed memory for later, because new memory takes long to get:

- A processor keeps freed blocks from 1 MiB on, up to 512 MiB together. The oldest ones go first.
- A GPU keeps all freed memory, and gives it back when there is not enough for something new.
- Large blocks have one of eight sizes from one power of two to the next, so that they fit similar
  buffers. So a buffer can take up to an eighth more than `yo_bufsize`.
- The memory for results between the steps of a kernel is shared by all kernels of the context. It
  is as large as the largest one needs.

`yo_trim (c)` waits, and gives all of this back to the system. Buffers that are in use stay.
`yo_memused (c)` is the number of bytes that the context holds: buffers, what it keeps for later,
the memory for results between steps, and compiled kernels. Memory of `yo_bufwrap` does not count.
