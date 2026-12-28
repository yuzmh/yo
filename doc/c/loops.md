# Loops and conditions

A _loop_ of a kernel runs its steps several times, one iteration after another. A _condition_
decides whether steps run at all. Both contain whole stores, unlike an [axis](kernels.md#axes),
which stands for elements.

```c
_Alignas (64) float x[5] = { 0, 0, 16, 0, 0 };

/* Let heat flow to the neighbors, two times.  */
yo_fn_t *f = yo_kernel (c, "heat");
yo_val_t heat = yo_arg (f, yo_f32, 5);

yo_loop (f, 2);

yo_val_t i = yo_axis (f, 3);
yo_val_t mid = yo_add (f, i, yo_num (f, i, 1));
yo_val_t right = yo_add (f, i, yo_num (f, i, 2));
yo_val_t sides = yo_add (f, yo_load (f, heat, i), yo_load (f, heat, right));
yo_val_t old = yo_load (f, heat, mid);
yo_val_t next = yo_add (f, yo_mul (f, old, yo_num (f, old, 0.5)),
                        yo_mul (f, sides, yo_num (f, sides, 0.25)));

yo_store (f, heat, next, mid);
yo_endloop (f);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 5)))
    puts (yo_error ());

assert (x[1] == 4 && x[2] == 6 && x[3] == 4 && x[4] == 0);
```

## Loops

`yo_loop (f, n)` begins a loop of `n` iterations, and `yo_endloop (f)` ends the innermost one. All
that is built in between belongs to the loop.

- `yo_loop` returns the number of the iteration, a [position](memory.md#positions) from 0 on.
- Memory carries values from one iteration to the next. A value that was computed in a loop cannot
  be used after it: store it.
- `n` can be 0, or a [dynamic length](sizes.md).
- Arguments and variables have to be added before the loop.

Each iteration launches its steps again. So a loop is for passes over much data, like the steps of a
simulation. For single elements, use an axis, with a reduction in place of a sum that is carried
along.

## Loops of C

A loop of C around the calls runs while the kernel is built, and adds its body several times. It is
right for a few steps that differ from each other:

```c
_Alignas (64) int32_t x[4] = { 1, 2, 3, 4 };

/* x[i] = the sum of x[0] to x[i].  */
yo_fn_t *f = yo_kernel (c, "prefixsum");
yo_val_t a = yo_arg (f, yo_i32, 4);

for (int distance = 1; distance < 4; distance *= 2)
{
    yo_val_t i = yo_axis (f, 4 - distance);
    yo_val_t to = yo_add (f, i, yo_num (f, i, distance));

    yo_store (f, a, yo_add (f, yo_load (f, a, to), yo_load (f, a, i)), to);
}

if (yo_launch (f, yo_bufwrap (c, x, yo_i32, 4)))
    puts (yo_error ());

assert (x[0] == 1 && x[1] == 3 && x[2] == 6 && x[3] == 10);
```

## Loops that end early

`yo_while (f, cond, most)` begins a loop that ends as soon as `cond` is false, and after `most`
iterations at the latest. It returns the number of the iteration, and `yo_endloop` ends it:

```c
_Alignas (64) float x[3] = { 1, 10, 3 };
_Alignas (64) int32_t times[1];

/* Halve all numbers until none is above 1.  */
yo_fn_t *f = yo_kernel (c, "halve");
yo_val_t a = yo_arg (f, yo_f32, 3), n = yo_arg (f, yo_i32);
yo_val_t i = yo_axis (f, 3);
yo_val_t most = yo_maxof (f, yo_load (f, a, i), i);

yo_store (f, n, yo_num (f, n, 0));
yo_while (f, yo_gt (f, most, yo_num (f, most, 1)), 50);
yo_store (f, a, yo_mul (f, a, yo_num (f, a, 0.5)));
yo_store (f, n, yo_add (f, n, yo_num (f, n, 1)));
yo_endloop (f);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 3), yo_bufwrap (c, times, yo_i32)))
    puts (yo_error ());

assert (times[0] == 4 && x[1] == 0.625f);
```

- `cond` is built before the loop, from what is in memory. It is computed again before each
  iteration, from what the memory contains then. A condition that depends on no memory is an error.
- `yo_endwhile (f, cond)` ends a loop of `yo_loop` instead of `yo_endloop`. It tests at the end of
  an iteration, with values of that iteration, and goes on only if `cond` is true:

```c
_Alignas (64) int32_t x[1] = { 100 };

/* Halve a number until it is below 10, but at least once.  */
yo_fn_t *f = yo_kernel (c, "below");
yo_val_t a = yo_arg (f, yo_i32);

yo_loop (f, 32);

yo_val_t half = yo_div (f, a, yo_num (f, a, 2));

yo_store (f, a, half);
yo_endwhile (f, yo_ge (f, half, yo_num (f, half, 10)));

if (yo_launch (f, yo_bufwrap (c, x, yo_i32)))
    puts (yo_error ());

assert (x[0] == 6);
```

## Conditions

The steps between `yo_if (f, cond)` and `yo_endif (f)` only run if `cond` is true. `yo_else (f)`
begins the other case, and may be left out:

```c
_Alignas (64) float x[3] = { 3, 4, 5 };

/* Subtract 1 from all numbers if they have a zero, and else double them.  */
yo_fn_t *f = yo_kernel (c, "either");
yo_val_t a = yo_arg (f, yo_f32, 3);
yo_val_t i = yo_axis (f, 3);
yo_val_t v = yo_load (f, a, i);
yo_val_t zero = yo_anyof (f, yo_eq (f, v, yo_num (f, v, 0)), i);

yo_if (f, zero);
yo_store (f, a, yo_sub (f, a, yo_num (f, a, 1)));
yo_else (f);
yo_store (f, a, yo_add (f, a, a));
yo_endif (f);

if (yo_launch (f, yo_bufwrap (c, x, yo_f32, 3)))
    puts (yo_error ());

assert (x[0] == 6 && x[1] == 8 && x[2] == 10);
```

A value that was computed inside of `yo_if` or `yo_else` cannot be used after it.

The condition of `yo_if`, `yo_while` and `yo_endwhile` is one `yo_bool` that depends on no axis. If
each element has its own condition, use [`yo_select`](values.md#operations) or
[`yo_storeif`](memory.md#conditions).

Steps that do not run cost nothing. But a condition has to be known before the next step can start,
so a launch on a GPU waits for it.
