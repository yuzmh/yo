# Definitions and kernels

|            | Definition                       | Kernel                            |
| ---------- | -------------------------------- | --------------------------------- |
| begins with | `yo_newdef`                     | `yo_newkern`                      |
| arguments  | values                           | memory                            |
| result     | one value, with `yo_ret`         | none: it stores into its arguments |
| effects    | none                             | stores and updates                |
| is used by | `yo_call`                        | `yo_launch`                       |

All functions that take a `yo_def` take a kernel too.

## Kernels

```c
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(8, 16));
yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(8, 16));

yo_store(y, yo_mul(x, x));
assert(!yo_compile(k));
```

`yo_arg` adds an argument with a type and a shape. `YO_SHAPE(8, 16)` stands for two arguments of C:
the number of dimensions, and a list of them. `YO_SCALAR` is the shape without dimensions, of a
single element. There are at most 8 dimensions (`YO_MAXRANK`).

Arguments come first, before variables and loops.

## Definitions

```c
/* The point between a and b at t.  */
yo_def *mix = yo_newdef(c);
yo_ten *a = yo_arg(mix, YO_F32, YO_SCALAR);
yo_ten *b = yo_arg(mix, YO_F32, YO_SCALAR);
yo_ten *t = yo_arg(mix, YO_F32, YO_SCALAR);
yo_ret(mix, yo_add(a, yo_mul(t, yo_sub(b, a))));

yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *i = yo_axis(k, 100);
yo_ten *xi = yo_at(x, i), *yi = yo_at(y, i);
yo_store(yi, yo_call(mix, xi, yi, yo_float(xi, 0.25)));
assert(!yo_compile(k));
```

A definition with scalar arguments works on elements, as here. Arguments with dimensions take whole
tensors, and the types and shapes have to be the same as in the call.

- A definition has exactly one result. The result cannot depend on an axis: make a tensor of it
  with [`yo_bind`](axes.md#tensors-from-axes) first.
- A definition can call others, but not itself. It has no variables, stores or loops.
- It needs at least one argument to be called.
- A call costs nothing when the kernel runs. The compiler puts the definition into the caller and
  optimizes both together.

## The end of a definition

The first call, compilation or launch closes a definition. Nothing can be added to it after that.

## Variables

`yo_var` adds memory to a kernel that lives for one launch. It is used like an argument:

```c
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *tmp = yo_var(k, YO_F32, YO_SHAPE(100));

yo_store(tmp, yo_exp(x));
yo_store(x, yo_div(tmp, yo_add(tmp, yo_float(tmp, 1))));
assert(!yo_compile(k));
```

Its elements have no certain value before the first store. Most kernels do not need variables, as
every value can be used more than once. They are useful in [loops](loops.md).

## Constants

`yo_const` adds a tensor whose elements are known. The data is copied into the kernel:

```c
static const float weights[3] = {0.25f, 0.5f, 0.25f};

yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(3));
yo_ten *w = yo_const(k, YO_F32, YO_SHAPE(3), weights);

yo_store(x, yo_mul(x, w));
assert(!yo_compile(k));
```

For a single number, `yo_int` and `yo_float` are simpler. They take a value whose type the number
gets.
