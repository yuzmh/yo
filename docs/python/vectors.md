# Vectors and scalars

A kernel that works on tiles lets Yo choose the layout. A kernel can also work on
_vectors_: a fixed number of lanes of one type, which a processor computes side by
side. A _scalar_ is one value. Vectors have 2 to 64 lanes, and a processor computes them best if
that is a power of two. They come from these functions:

- `yl.vec(*xs)` builds one from scalars, and `yl.Vec(yl.f32, 4)(...)` one of a given type;
- `yl.splat(x, lanes)` gives a vector with `x` in every lane;
- `yl.iota(lanes=k)` has the number of each lane;
- `yl.load(ptr, i, lanes=k)` reads `k` consecutive elements.

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def lanes(y: yl.ptr(yl.i64)):
    v = yl.vec(1, 2, 3, 4)
    y[0] = yl.i64(v[2])            # one lane, which is a scalar: 3
    w = yl.splat(7, 4)
    y[1] = yl.i64(w[3])            # 7
    y[2] = yl.i64(v.lanes)         # 4
    y[3] = yl.i64(yl.iota(lanes=4).sum())  # 0 + 1 + 2 + 3 = 6


dev = yo.device("ref")
y = dev.zeros(4, yl.i64)
lanes[1](y)
assert y.tolist() == [3, 7, 4, 6]
```

`v[k]` takes lane `k` as a scalar, where `k` is a constant and negative ones count from the end.
`v.lanes` is the number of lanes, and `x, y = v` unpacks them. A vector
and a scalar of the same type combine lane by lane, as an operation on a tile does.

## Vector loads and stores

`yl.load(ptr, i, lanes=k)` reads the `k` elements from index `i` on, as one vector. A
store of a vector with a scalar index writes it to consecutive elements. Use these
for contiguous data:

```python
@yl.kernel
def copy4(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), n: yl.scalar(yl.i32, min=0, max=4)):
    v = yl.load(x, 0, lanes=4)
    yl.store(y, 0, v * 2.0, where=yl.iota(lanes=4) < n)


dev = yo.device("ref")
x = dev.array([1.0, 2.0, 3.0, 4.0])
y = dev.zeros(4)
copy4[1](x, y, 4)
assert y.tolist() == [2.0, 4.0, 6.0, 8.0]
```

`yl.iota(lanes=4) < n` is a mask that keeps the first `n` lanes.

Arrays whose elements are vectors, such as points or colors, have an annotation of their
own, `yl.ptr(yl.Vec(yl.f32, 4))`. See [Type parameters](generics.md#vectors).

## Moving lanes

Some functions move values between lanes, without a load or a store:

| Function                  | Result                                                                                                        |
| ------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `yl.shuffle(x, lanes, y)` | the lanes with the given constant numbers. Those from the count of lanes on are of `y`, which may be left out |
| `yl.lookup(table, index)` | for each element of `index`, the lane of `table` with that number                                             |
| `yl.compress(x, mask)`    | the lanes where `mask` is true, moved to the front, then zeros                                                |
| `yl.expand(x, mask)`      | the first lanes of `x` moved to the places where `mask` is true, and zeros elsewhere                          |

`yl.lookup` with a constant table gives a small table in registers. Each index must
name a lane that exists; an index that no lane has is undefined.

## Sorting

`yl.sort(*vals)` sorts several values at each place, and returns them in order: the
first result has the least of them there. This is useful for small networks of
comparisons, such as a median of three. A NaN may end up at any place.

```python
@yl.kernel
def smallest(y: yl.ptr(yl.i64)):
    first, second = yl.sort(yl.i32(3), yl.i32(1))
    y[0] = yl.i64(first)
    y[1] = yl.i64(second)


dev = yo.device("ref")
y = dev.zeros(2, yl.i64)
smallest[1](y)
assert y.tolist() == [1, 3]
```

## Scalars

A value without lanes is a scalar. Arithmetic on scalars is the same as on tiles, and
the same type rules apply. A scalar kernel usually uses the group number for its
position, as in [Kernels and launches](kernels.md):

```python
@yl.kernel
def square(x: yl.ptr(yl.i64), y: yl.ptr(yl.i64)):
    i = yl.group_id()
    y[i] = x[i] * x[i]


dev = yo.device("ref")
x = dev.array([3, 4], yl.i64)
y = dev.zeros(2, yl.i64)
square[2](x, y)
assert y.tolist() == [9, 16]
```
