# Errors

`yo_error()` is the text of the last error of the calling thread, or `""` if there was none. The
text is valid until the next error. A call that succeeds does not remove the text, so look at the
results of the functions first:

| Functions                                                    | On errors    |
| ------------------------------------------------------------ | ------------ |
| `yo_open`, `yo_newbuf`, `yo_ptr`                             | return `NULL` |
| `yo_compile`, `yo_launch`, `yo_wait`, `yo_write`, `yo_read` | return -1    |
| functions that build values                                  | return `NULL` |
| `yo_store`, `yo_update`, `yo_ret`, `yo_end`                 | return nothing |

## Mistakes in a kernel

Functions that build values accept `NULL` where they take a value. A definition remembers its first
mistake, and `yo_compile` and `yo_launch` fail with it. So one check is enough:

```c
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(4));
yo_ten *i = yo_axis(k, 4);
yo_ten *next = yo_at(x, yo_add(i, yo_int(i, 1)));
yo_store(yo_at(x, i), next);

assert(yo_compile(k) == -1);
puts(yo_error());
```

This prints:

```text
'yo.load' op reaches position 4 of a dimension of length 4
```

A mistake in a definition also appears in the kernel that calls it. A kernel with a mistake cannot
be repaired. Build a new one.

To find the line of the mistake, look at the first function that returns `NULL`, for example with a
debugger or with `assert`.

## What is not an error

YoPi cannot see these mistakes:

- a position that is out of bounds, if it depends on data;
- a division of integers by zero, and the other cases in [Operations](types.md#operations);
- a read of a variable or of a new buffer before the first store.
