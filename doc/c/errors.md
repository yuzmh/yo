# Errors

An _error_ is a call that could not do its work. The return value tells that it happened, and
`yo_lasterr` tells why, as a text for people. A _mistake_ is an error in the description of a
kernel, which the kernel remembers until it is compiled.

```c
yo_kern_t *f = yo_kernel (c, "bad");
yo_val_t x = yo_arg (f, yo_f32, 4), i = yo_axis (f, 4);
yo_val_t next = yo_add (f, i, yo_num (f, i, 1));

/* The last load reaches position 4.  */
yo_store (f, x, yo_load (f, x, next), i);

const char *text
    = "bad: 'yo.load' op reaches position 4 of a dimension of length 4";

assert (yo_compile (f) == -1 && !strcmp (yo_lasterr (), text));
```

## How functions report errors

| The function returns   | After an error                                                 |
| ---------------------- | -------------------------------------------------------------- |
| an `int`               | -1, and else 0; functions that answer a question are different |
| a pointer              | `NULL`                                                         |
| a `yo_val_t`           | a value with the id 0                                          |
| nothing, as `yo_store` | the kernel remembers the mistake                               |
| an answer              | 0 or -1 for something that does not exist, without a text      |

- `yo_lasterr ()` is the text of the last error of the calling thread, or `""`. Read it right after
  a call has failed: a call that succeeds may keep the old text or clear it.
- The text stays valid until the next error of the thread. Copy it to keep it longer. Texts longer
  than 1023 bytes are cut.
- Yo prints nothing, and never ends the process on its own because of an error.
- The texts are for people, and can change. A program should only look at return values.

## Mistakes in a kernel

A mistake does not have to be checked at each call. It gives a value with the id 0, which all
functions accept, and which leads to no new text. The kernel remembers its first mistake, since
later ones often follow from it. `yo_compile`, `yo_launch` and `yo_ksave` then fail with it, with
the name of the kernel in front.

- `yo_lasterr` also has the text right after the call with the mistake, which helps to find the
  line.
- A mistake cannot be undone. Build the kernel anew.
- A mistake in a function becomes one of each kernel that calls it.
- `v.id` is 0 for a mistake, if a program wants to know at once.

These are the texts, by what the call is about. Parts of the text that differ are shown with an
example.

**Values and types**

| Text                                                     | What to do                                           |
| -------------------------------------------------------- | ---------------------------------------------------- |
| two operands have different types; cast one of them      | Types never change alone: use `yo_cast`.             |
| two tensors have different shapes                        | Use axes to say which elements belong together.      |
| a scalar that depends on axes is used with a tensor; ... | Use `yo_load` for the tensor too.                    |
| a selection needs a bool and two equal types             | Compare with 0 to make a `yo_bool`.                  |
| a fused product needs three floats of one type           | Use `yo_mul` and `yo_add` for integers.              |
| 'yo.sqrt' op operand #0 must be floating-point ...       | Cast integers to a float first.                      |
| 'yo.and' op operand #0 must be integer ...               | Floats and positions have no bits; see `yo_bitcast`. |
| a number with a fraction needs a type of floats          | Also for NaN, and for numbers from 2^63 on.          |
| 0x0 is not a type of elements                            | The number is no `yo_type_t`.                        |
| a cast of bits needs a type of the same width            | Use a [view](buffers.md#views) for other widths.     |
| the bits of a position cannot be used; cast it           | Cast to `yo_i64` first.                              |
| a value is missing                                       | A `yo_val_t` was never set.                          |
| a value belongs to another function                      | Each kernel needs values of its own.                 |
| a function has too many values                           | The limit is 16 million.                             |

**Memory**

| Text                                                           | What to do                                          |
| -------------------------------------------------------------- | --------------------------------------------------- |
| a position needs the type of an index; cast it                 | Use `yo_cast (f, v, yo_index)`.                     |
| the tensor needs 2 positions, not 1                            | Give one for each dimension, or none for all of it. |
| 'yo.load' op reaches position 4 of a dimension of length 4     | Make the axis shorter. This also comes from stores. |
| a value has another type than its memory; cast it              | Use `yo_cast` before the store.                     |
| the value and its memory have different shapes                 | Store by axes.                                      |
| the value depends on an axis that the place does not have; ... | Reduce over the axis, or use `yo_update`.           |
| only the memory of a kernel can be changed                     | Store to an argument or to a variable.              |
| a tensor does not fit into one element; use an element of it   | Load the element first.                             |
| an update does not exist for its type                          | Floats have no `and`, positions have no updates.    |
| arguments have to come before variables                        | Move the call up.                                   |
| arguments have to come before loops and conditions             | Move the call up.                                   |
| variables have to come before the loops that use them          | Move the call up.                                   |
| a dimension is not positive, or the tensor is too large        | A length is below 1, or not one of this kernel.     |

**Axes and reductions**

| Text                                                     | What to do                                 |
| -------------------------------------------------------- | ------------------------------------------ |
| an axis needs a positive length                          | Also for dynamic lengths of other kernels. |
| a reduction needs a scalar; use an element of the tensor | Load an element at the axes.               |
| a reduction does not exist for its type                  | Cast positions to `yo_i64`.                |
| 'yo.reduce' op needs axes, not other positions           | Name the axis, and not `i + 1`.            |
| 'yo.reduce' op has the same axis twice                   | Name each axis once.                       |
| the value depends on an axis that is not bound           | Name all axes in `yo_bind`.                |

**Loops, conditions and functions**

| Text                                                             | What to do                                          |
| ---------------------------------------------------------------- | --------------------------------------------------- |
| a value of a loop or a condition is used after its end           | Store it to a variable.                             |
| a condition needs to be a single bool                            | Compare, or load one element.                       |
| the condition of a block needs to be a single bool               | Reduce it, or use `yo_storeif`.                     |
| the condition of a loop does not depend on the present value ... | Load what the loop changes, after the last store.   |
| a loop or a condition of the kernel has no end                   | Call `yo_endloop` or `yo_endif`.                    |
| there is no loop to end                                          | Close the condition in the loop first.              |
| a loop cannot run -1 times                                       | Also for the difference of two dynamic lengths.     |
| no argument has the dynamic length 0                             | Give it to the shape of an argument.                |
| only a kernel has variables                                      | Functions have no memory, loops or dynamic lengths. |
| a kernel has no result; store into its arguments                 | `yo_return` is for `yo_func`.                       |
| the result depends on an axis; bind the axis first               | Use `yo_bind`, and return the tensor.               |
| argument 0 has the wrong type or shape                           | A function takes exactly its types and shapes.      |

One text is no mistake of the kernel, which still works:
`a function cannot change after its first use`. Build another kernel for the change.

## Errors of the compiler

`yo_compile`, and the first launch, can fail for a kernel without mistakes. The text begins with
`the kernel cannot be compiled:`.

| Text                                          | What to do                                         |
| --------------------------------------------- | -------------------------------------------------- |
| this device has no instructions for 'f128'    | Ask `yo_supports` first, and cast to another type. |
| only casts compute with 'f8E5M2'; cast it     | Compute with `yo_f32`.                             |
| the GPU cannot compute this function with F64 | Compute `exp` and its like with `yo_f32`.          |
| a step needs too much memory of its own       | Report it as a problem of Yo.                      |

`cannot use amd_comgr, the linker of ROCm` means that a part of ROCm is missing.
`cannot use the driver of NVIDIA` means the same for `cuda`. A text that begins
with `internal:` is a problem of Yo itself. Please report it, with the output of `yo_ktext`.

## Launches

A launch checks its buffers before anything runs. After these errors, no buffer has changed, and the
kernel can be launched again.

| Text                                                                         | Reason                              |
| ---------------------------------------------------------------------------- | ----------------------------------- |
| the kernel has 2 arguments, but got 1 buffers                                | the wrong number                    |
| buffer 1 is null                                                             | often a `yo_bufnew` that failed     |
| buffer 1 belongs to another context                                          | buffers cannot be shared            |
| buffer 1 has another type than the argument                                  | a [view](buffers.md#views) can help |
| buffer 1 has another shape than the argument                                 | the same                            |
| buffer 1 does not fit to the others: its dimension of length 4 should have 3 | [dynamic lengths](sizes.md) differ  |
| the kernel reaches position 8 of a dimension of length 3                     | an axis is too long for this buffer |
| the kernel stores into buffer 1, which shares memory with buffer 0           | use one argument for both           |
| there is no memory for 4096 bytes of temporary values                        | the device is full                  |
| only a kernel can be compiled                                                | the kernel is `NULL`, or a function |

Buffers are counted from 0. These texts do not have the name of the kernel.

On a GPU, `HIP cannot launch a kernel: ...` and other texts with `HIP cannot` come from the driver.
What goes wrong while a GPU works is reported by a later call; see [Order and
waiting](buffers.md#order-and-waiting).

## What is not found

Some things are not checked, since the check would cost too much, or is impossible. They are
_undefined_: the results can be anything, other memory may change, or the process stops.

In a kernel:

- a position out of bounds that is only known while the kernel runs;
- a load of a buffer or variable before anything was stored there;
- an integer division by zero, or whose result does not fit into the type;
- a shift by the width of the type or more, or by a negative number;
- a cast of a float to an integer that it does not fit into, or of a NaN;
- which of several values stays if a store reaches an element more than once.

In the program:

- a pointer that was freed, or a `NULL` where this page or the [reference](reference.md) does not
  allow it;
- memory of `yo_bufwrap` that is too short, or freed too early;
- a context that two threads use at the same time;
- a value of another kernel in `yo_typeof`, `yo_rank`, `yo_dim` or `yo_axesof`. The other functions
  find such a value in nearly all cases;
- bytes for `yo_kload` that somebody changed on purpose.

## Where NULL is allowed

| Functions                                                                  | Effect of `NULL`                |
| -------------------------------------------------------------------------- | ------------------------------- |
| `yo_close`, `yo_buffree`, `yo_kfree`                                       | nothing                         |
| `yo_count`, `yo_typeby`                                                    | 0                               |
| the name in `yo_kernel` and `yo_func`                                      | no name                         |
| the kernel in `yo_typeof`, `yo_rank`, `yo_dim`, `yo_axesof`                | 0 or -1                         |
| the kernel in `yo_compile`, `yo_launch`, `yo_ksave`, `yo_ktext`, `yo_kasm` | an error                        |
| the kernel in all functions that add to it                                 | an error, and a value with id 0 |
| the buffer in copies, `yo_buffill`, `yo_bufsub`, `yo_bufview`              | an error                        |
| the name in `yo_open`, the memory in `yo_bufwrap` and in copies            | an error                        |
| a list with the count 0, such as a shape                                   | nothing                         |

All other pointers must not be `NULL`.
