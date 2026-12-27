# Reductions

`yo_reduce(op, v, k)` combines the scalar `v` over all indices of the axis `k`:

```c
/* The sums of the rows, and the largest element.  */
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(8, 4));
yo_ten *sums = yo_arg(k, YO_F32, YO_SHAPE(8));
yo_ten *most = yo_arg(k, YO_F32, YO_SCALAR);
yo_ten *i = yo_axis(k, 8), *j = yo_axis(k, 4);
yo_ten *v = yo_at(x, i, j);

yo_store(yo_at(sums, i), yo_reduce(YO_ADD, v, j));
yo_store(most, yo_reduce(YO_MAX, v, i, j));
assert(!yo_compile(k));
```

The result does not depend on the reduced axes any more. It still depends on the others, such as
`i` in the first reduction.

| Operation                   | Types    |
| --------------------------- | -------- |
| `YO_ADD`, `YO_MUL`          | integers and floats |
| `YO_MIN`, `YO_MAX`          | integers and floats; NaN if an element is NaN |
| `YO_AND`, `YO_OR`, `YO_XOR` | integers |

Values of type `YO_INDEX` cannot be reduced. Cast them to an integer type first.

- The value has to be a scalar. For a tensor, take its elements with `yo_at` first.
- The order is not defined. So a sum of floats may differ a little between devices, and between
  numbers of threads.
- The type stays the same. Cast small numbers to a wider type before you add many of them.

## Reductions in expressions

The result is a value like any other, and can be used again:

```c
/* y = x / sqrt (sum of the squares of x)  */
yo_kern *k = yo_newkern(c);
yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *y = yo_arg(k, YO_F32, YO_SHAPE(100));
yo_ten *i = yo_axis(k, 100);
yo_ten *v = yo_at(x, i);

yo_ten *length = yo_sqrt(yo_reduce(YO_ADD, yo_mul(v, v), i));
yo_store(y, yo_div(x, length));
assert(!yo_compile(k));
```

`length` does not depend on `i`, so it can go with the tensor `x`.

There is no operation for running sums (scans).
