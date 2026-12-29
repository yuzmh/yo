# Threads

Two things have to do with threads: the threads of the program, which call Yo, and those of Yo,
which run kernels on a processor. A program only has to follow one rule: one thread at a time uses a
context and what belongs to it.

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

    yo_kern_t *f = yo_kernel (c, "ten");
    yo_val_t x = yo_arg (f, yo_i32);

    yo_store (f, x, yo_mul (f, x, yo_num (f, x, 10)));

    yo_buf_t *b = yo_bufnew (c, yo_i32);

    if (yo_bufwrite (b, 0, number, sizeof *number) || yo_launch (f, b)
        || yo_bufread (b, 0, number, sizeof *number))
        puts (yo_lasterr ()); /* The error of this thread.  */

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

## The rule

- Buffers, kernels, functions and values belong to their context. So the rule holds for them too:
  two threads may not build two kernels of one context at the same time, or free a buffer while
  another one launches. What happens then is undefined.
- It also holds for functions that only answer a question, such as `yo_memused`.
- A context is not bound to the thread that opened it. Another thread can go on with it.
- Threads have a context each, or share one with a lock around every call that uses it.

Any thread can call these at any time, as they use no context: `yo_open`, `yo_openx`, `yo_count`,
`yo_lasterr`, `yo_version`, `yo_typename`, `yo_typeby`, `yo_typesize` and `yo_isdyn`.

`yo_lasterr` has a text for each thread of the program. An error of one thread cannot be read in
another one.

## The threads of Yo

All contexts of a process share one group of threads. They start when they are first needed, one for
each physical core that the process may use, and stay until the process ends.

- The thread that launches also computes. So a context with `threads` set to 1 in `yo_openx` never
  uses others.
- The limit of `yo_openx` counts for one context. It can only lower the number.
- `YO_THREADS` replaces the number of cores, for the whole process. A number below 1 counts as if it
  was not set, and 256 is the most. Set it before the program starts.
- While one launch uses the group, launches of other threads run on their calling threads alone.
  They do not wait. The results are the same.
- Small steps stay on the calling thread; see [Threads in the compiler](../how/devices.md#threads).
- A step can need some memory on the stack, at most 256 KiB for each of its copies. A thread with a
  very small stack should not launch. The 8 MiB that most systems give are enough.
- The threads are not copied by `fork`. In the child, open a new context. Its kernels run on the
  calling thread alone. A context for a GPU cannot be used in the child.

## Compiling

`yo_compile` uses threads too if a kernel has several steps: at most as many as the context has, or
one for each core for a GPU. Two threads of the program can compile at the same time, in a context
each.

## Several devices

Open a context for each device, and build the kernel in each. Data goes from one to the other
through `yo_bufread` and `yo_bufwrite`; `yo_bufcopy` only takes buffers of one context. One thread
can keep several GPUs busy, since launches on them do not wait.

Keep the number of _processes_ on one GPU small. With eight at once, copies of HIP sometimes never
arrive, also without Yo.
