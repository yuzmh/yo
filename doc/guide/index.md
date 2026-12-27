# Guide

The interface has six kinds of objects:

| Type       | What it is                                                                |
| ---------- | ------------------------------------------------------------------------- |
| `yo_ctx`   | a context: a device with everything that belongs to it                    |
| `yo_def`   | a definition: a function on symbolic values, without effects              |
| `yo_kern`  | a kernel: a definition that stores into its arguments and can be launched |
| `yo_ten`   | a symbolic value: a tensor, or a scalar that may depend on axes           |
| `yo_buf`   | memory of the device                                                      |
| `yo_dtype` | the type of an element, which is a number and not an object               |

A *symbolic* value has no elements yet. It says how elements will be computed when a kernel runs.

## The code in this guide

Most pieces of code in this guide are the inside of a function. They need these headers, and an
open context `c`:

```c
#include <assert.h>
#include <yopi.h>
```

They use `assert` to say what holds. A real program checks for errors in a way that also works with
`NDEBUG`.

## Contexts

```c
yo_ctx *cpu = yo_open("cpu");
assert(cpu);
yo_close(cpu);
```

`yo_open` takes the name of a device:

| Name       | Device                                       |
| ---------- | -------------------------------------------- |
| `"cpu"`    | the processor, with all its cores            |
| `"rocm"`   | the first GPU of AMD                         |
| `"rocm:N"` | GPU number `N` of AMD, where `rocm:0` is the first |

It returns `NULL` if the device cannot be used.

- A context owns its definitions, kernels, values, buffers and compiled code. `yo_close` waits for
  all launches and frees all of it. Only buffers can be freed earlier.
- Objects of one context cannot be used in another.
- Only one thread may use a context at a time. Several contexts can be used by several threads.
- A context has one device. A program that uses two devices opens two contexts, and copies between
  them with `yo_read` and `yo_write`.

## Pages

1. [Definitions and kernels](kernels.md)
2. [Values and axes](axes.md)
3. [Operations and types](types.md)
4. [Reductions](reductions.md)
5. [Stores and updates](stores.md)
6. [Loops](loops.md)
7. [Buffers and launches](buffers.md)
8. [Errors](errors.md)
