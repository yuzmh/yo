# Buffers and launches

## Buffers

```c
float data[2][3] = {{1, 2, 3}, {4, 5, 6}};
yo_buf *b = yo_newbuf(c, YO_F32, YO_SHAPE(2, 3));
assert(b && yo_size(b) == sizeof data);

assert(!yo_write(b, data));
assert(!yo_read(b, data));
yo_freebuf(b);
```

The elements of a new buffer have no certain value. They are in memory row after row, as in an
array of C, without gaps. The memory is aligned to 64 bytes. Elements smaller than a byte are
[packed](types.md#packed-elements).

`yo_write` and `yo_read` copy the whole buffer, `yo_size(b)` bytes. The memory that `yo_write`
reads can be used again after the call.

`yo_ptr` is the memory of a buffer on the processor, for access without a copy. On a GPU it is
`NULL`.

## Launches

```c
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(4));
yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(4));
yo_store(y, yo_add(x, yo_int(x, 1)));

yo_buf *a = yo_newbuf(c, YO_I32, YO_SHAPE(4));
yo_buf *b = yo_newbuf(c, YO_I32, YO_SHAPE(4));
int32_t v[4] = {1, 2, 3, 4};
assert(a && b && !yo_write(a, v));

assert(!yo_compile(k));
assert(!yo_launch(k, a, b));
assert(!yo_launch(k, b, a));
assert(!yo_wait(c));

assert(!yo_read(a, v) && v[0] == 3 && v[3] == 6);
```

`yo_launch` takes one buffer for each argument, with the same type and shape. A kernel can be
launched as often as you like, with different buffers.

`yo_compile` is not necessary: the first launch compiles the kernel if needed. It is useful to
choose when this happens, and to find mistakes early.

## Order

- Launches, reads and writes of a context take effect in the order of the calls. The second launch
  above sees the result of the first.
- On the processor, a launch has finished when `yo_launch` returns.
- On a GPU, `yo_launch` may return while the kernel still runs. `yo_read` and `yo_wait` wait for
  it, and also report if it failed.
- `yo_freebuf` can be called while a launch still uses the buffer. The launch finishes with the old
  memory.

## No shared buffers

A buffer that the kernel stores into must not be passed for another argument of the same launch.
YoPi checks this, and the launch fails:

```c
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(4));
yo_ten *y = yo_arg(k, YO_I32, YO_SHAPE(4));
yo_store(y, yo_add(x, yo_int(x, 1)));

yo_buf *b = yo_newbuf(c, YO_I32, YO_SHAPE(4));
assert(b && yo_launch(k, b, b) == -1);
```

To work in place, build a kernel with one argument that it reads and writes. A buffer that is only
read may be passed more than once.

## Threads of the processor

A launch on the processor uses one thread for each core that the process may use. The calling
thread is one of them. Short steps, below about 10 microseconds by an estimate of the compiler, run
on the calling thread alone. [`YOPI_THREADS`](../how/environment.md) sets another number.
