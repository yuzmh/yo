# Loops

`yo_for(k, n)` begins a loop of the kernel that runs `n` times, one iteration after another.
`yo_end(k)` ends the innermost one. What is added in between belongs to the loop:

```c
/* Compute x to the power of 2^10.  */
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F64, YO_SHAPE(100));

yo_for(k, 10);
yo_store(x, yo_mul(x, x));
yo_end(k);
assert(!yo_compile(k));
```

An iteration sees what the one before has stored. Memory is the only way to bring a value from one
iteration to the next, or out of the loop: a value that is made in a loop cannot be used after its
end.

`yo_for` returns the number of the iteration, starting with 0. It has the type `YO_INDEX`, and is
the same for all indices of all axes:

```c
/* Row t + 1 is row t with a third of each neighbor on the left.  */
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(9, 100));
yo_ten *t = yo_for(k, 8);
yo_ten *i = yo_axis(k, 99);
yo_ten *here = yo_add(i, yo_int(i, 1));

yo_ten *left = yo_at(x, t, i);
yo_ten *old = yo_at(x, t, here);
yo_store(yo_at(x, yo_add(t, yo_int(t, 1)), here),
         yo_add(old, yo_div(left, yo_float(left, 3))));
yo_end(k);
assert(!yo_compile(k));
```

Loops can be nested. The number of iterations is fixed when the kernel is built.

## Axis or loop

|                | `yo_axis`                   | `yo_for`                                |
| -------------- | --------------------------- | --------------------------------------- |
| order          | any, and in parallel        | one after another                       |
| belongs to     | the values that use it      | everything up to `yo_end`               |
| is allowed in  | definitions and kernels     | kernels                                 |

A loop is a part of the commands of the kernel. Each iteration launches its work on the device
again, which takes some time. So an iteration should have much to do, such as a pass over a whole
tensor. Do not write loops over single elements.
