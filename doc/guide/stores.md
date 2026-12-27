# Stores and updates

Only kernels change memory. The memory is an argument or a variable, and what is written has the
same type.

## Stores

`yo_store(a, v)` takes a whole tensor or an element:

```c
yo_kern *k = yo_newkern(c);
yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(8, 4));
yo_ten *i = yo_axis(k, 8), *j = yo_axis(k, 4);

yo_store(y, yo_float(y, 0));                     /* All elements.  */
yo_store(yo_at(y, yo_int(i, 0), j), yo_float(y, 1)); /* The first row.  */
yo_store(yo_at(y, i, yo_int(j, 0)), yo_float(y, 2)); /* The first column.  */
assert(!yo_compile(k));
```

All axes that the value depends on have to be in the positions. Otherwise there would be many
values for one place; use a [reduction](reductions.md) or `yo_update` for that.

If two indices lead to the same place, one of their values stays, and you cannot know which.

## Order

Stores take effect in the order of the calls. A value that was read before a store keeps the old
elements, and each new `yo_at` sees the new ones:

```c
/* Exchange x and y.  */
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *i = yo_axis(k, 100);
yo_ten *oldx = yo_at(x, i), *oldy = yo_at(y, i);

yo_store(yo_at(x, i), oldy);
yo_store(yo_at(y, i), oldx);
assert(!yo_compile(k));
```

This is also true for a single store that reads its own memory. All elements are read before the
first one is written, as far as the result is concerned:

```c
/* Reverse x in place.  */
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *i = yo_axis(k, 100);

yo_store(yo_at(x, i), yo_at(x, yo_sub(yo_int(i, 99), i)));
assert(!yo_compile(k));
```

The compiler makes copies where they are needed.

The names of whole memory, as `x` here, always mean its present elements.

## Updates

`yo_update(op, a, v)` combines elements with values by one of the operations of a
[reduction](reductions.md). Any number of indices may lead to the same place, and none of them gets
lost:

```c
/* Add each weight to the group that it belongs to.  */
yo_kern *k = yo_newkern(c);
yo_ten *weight = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *group = yo_arg(k, YO_I32, YO_SHAPE(100));
yo_ten *sums = yo_arg(k, YO_F32, YO_SHAPE(10));
yo_ten *i = yo_axis(k, 100);

yo_ten *g = yo_cast(yo_at(group, i), YO_INDEX);
yo_store(sums, yo_float(sums, 0));
yo_update(YO_ADD, yo_at(sums, g), yo_at(weight, i));
assert(!yo_compile(k));
```

The value may depend on axes that are not in the position. The order is not defined.
