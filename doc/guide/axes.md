# Values and axes

A value is one of these:

- a **tensor**, with a shape. Arguments, variables and constants are tensors.
- a **scalar**, a single number.
- a **scalar that depends on axes**: one number for each of their indices.

`yo_rank` and `yo_dim` give the shape. The rank of a scalar is 0, also if it depends on axes.

## Axes

`yo_axis(k, n)` is a new axis. It stands for all indices from 0 to `n - 1`, and has the type
`YO_INDEX`. Everything that is computed from it depends on it too:

```c
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(8, 4));
yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(8));
yo_ten *i = yo_axis(k, 8);

yo_ten *first = yo_at(x, i, yo_int(i, 0));
yo_ten *last = yo_at(x, i, yo_int(i, 3));
yo_store(yo_at(y, i), yo_add(first, last));
assert(!yo_compile(k));
```

`first` is one number for each of the 8 rows. The indices of an axis are computed in any order and
in parallel. An axis can be used as often as you like, and it is also a number that can be computed
with.

## Elements

`yo_at(a, i, j)` is the element of the tensor `a` at a position. It needs one position for each
dimension. A position is any value of the type `YO_INDEX`: an axis, something computed from axes,
the number of an iteration, or an element of memory after `yo_cast(v, YO_INDEX)`.

```c
/* Reverse x, and then take what the table says.  */
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *table = yo_arg(k, YO_I32, YO_SHAPE(100));
yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *i = yo_axis(k, 100);

yo_ten *where = yo_cast(yo_at(table, i), YO_INDEX);
yo_ten *back = yo_sub(yo_int(i, 99), where);
yo_store(yo_at(y, i), yo_at(x, back));
assert(!yo_compile(k));
```

!!! warning

    Positions have to be inside of the shape. YoPi checks this when the kernel is built, for positions
    whose range it knows then. It never checks while the kernel runs. A position that is
    out of bounds then reads or writes other memory.

## Operations on tensors

Operations also take whole tensors, and work on each element. Both tensors need the same shape. A
scalar can go with a tensor if it does not depend on axes:

```c
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(8, 4));
yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(8, 4));

yo_store(y, yo_add(yo_mul(x, yo_float(x, 2)), y));
assert(!yo_compile(k));
```

There is no other broadcasting. Use axes to say which element belongs to which.

## Tensors from axes

`yo_bind(v, i, j)` is the tensor whose element at `i, j` is `v`. It is the opposite of `yo_at`:

```c
/* The transpose of x.  */
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(8, 4));
yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(4, 8));
yo_ten *i = yo_axis(k, 8), *j = yo_axis(k, 4);

yo_ten *turned = yo_bind(yo_at(x, i, j), j, i);
assert(yo_rank(turned) == 2 && yo_dim(turned, 0) == 4);
yo_store(y, turned);
assert(!yo_compile(k));
```

- The list has to name all axes that the value depends on. It can name more: then the elements
  repeat.
- An axis can be there only once, and other positions than axes are not possible.
- A bound tensor does not have to be in memory. The compiler decides whether it computes an element
  where it is used.
