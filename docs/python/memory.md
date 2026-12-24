# Memory access

An array parameter is a `Pointer` in the kernel. It is read and written with indices
that count elements, not bytes:

```python
import yothon as yo
import yothon.lang as yl


@yl.kernel
def copy(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    y[i] = x[i]          # the same as yl.store(y, i, yl.load(x, i))
```

`x[i]` and `yl.load(x, i)` are the same read, and `y[i] = v` and `yl.store(y, i, v)`
are the same write. The forms with `yl.load` and `yl.store` take the options below.
An index can be a scalar, a vector or a tile, and the access has the shape of the index.

Indices are integers. Yo accepts indices of 32 and 64 bits.

## Out of bounds

An index outside of the array is an error of the kernel, unless the access asks for a
boundary check. Without `boundary=True`, Yo does not check it, because checking costs
time in every access. An access out of bounds then reads or writes other memory, and
on a device it can stop the process. The reference device `ref` reports most of these.

With `boundary=True`, a load gives `other` for indices outside of the array, and a
store writes nothing for them:

```python
@yl.kernel
def shift(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
    i = yl.range(B)
    left = yl.load(x, i - 1, boundary=True, other=-1.0)
    yl.store(y, i, left, boundary=True)


dev = yo.device("ref")
x = dev.array([1.0, 2.0, 3.0, 4.0])
y = dev.zeros(4)
shift[1](x, y, B=4)
assert y.tolist() == [-1.0, 1.0, 2.0, 3.0]
```

`other` is the value of the elements outside of the array. It is a value of the array's type or a number of it.

When `boundary=True` is set, Yo also compiles a version of the kernel without the
checks. A group that lies inside of all bounds runs that version, and the groups at the
edges run the checked one. The `versioned` property of a variant tells whether the
version exists.

A negative index is allowed where the array starts inside of a bigger one. For
example, `x[10:]` is an array whose first element is `x[10]` of the original, so its
index `-10` reaches the start of the original. The reference device accepts only the
indices of the array itself.

## Masks: `where`

`where=` gives a condition for each element. Elements where it is false are left out:
a load gives `other` (or zero if none is given) and a store writes nothing. A mask
works for scalars, vectors and tiles alike:

```python
@yl.kernel
def tail(x: yl.ptr(yl.f32), y: yl.ptr(yl.f32), n: yl.scalar(yl.i32, min=0), B: yl.const):
    i = yl.range(B)
    v = yl.load(x, i, where=i < n, other=0.0)
    yl.store(y, i, v * 2.0, where=i < n)


dev = yo.device("ref")
x = dev.array([1.0, 2.0, 3.0, 4.0])
y = dev.full(4, 9.0)
tail[1](x, y, 3, B=4)
assert y.tolist() == [2.0, 4.0, 6.0, 9.0]
```

Use `where` when the number of elements is not a multiple of the tile size, as here.
A mask chooses elements, but it does not check the index of an element that it keeps.
For that, use `boundary=True`.

## Vector loads

`yl.load(ptr, i, lanes=k)` reads a vector of `k` elements, from element `i` on.
`yl.store` with a vector of values and a scalar index writes the vector to consecutive
elements. See [Vectors and scalars](vectors.md).

## Atomics

Groups may write the same element only with atomic operations. An atomic operation
combines a value with the element at once, and it returns the old element:

```python
@yl.kernel
def histogram(x: yl.ptr(yl.i32), h: yl.ptr(yl.i32), B: yl.const):
    i = yl.range(B)
    yl.atomic_add(h, x[i], 1)


dev = yo.device("ref")
h = dev.zeros(4, yl.i32)
histogram[1](dev.array([0, 1, 1, 3, 3, 3, 0, 2], yl.i32), h, B=8)
assert h.tolist() == [2, 2, 1, 3]
```

| Function                                | Effect on the element `ptr[i]`                    |
|-----------------------------------------|---------------------------------------------------|
| `atomic_add(ptr, i, v)`                 | adds `v`                                          |
| `atomic_min(ptr, i, v)`                 | keeps the lesser of it and `v`                    |
| `atomic_max(ptr, i, v)`                 | keeps the greater of it and `v`                   |
| `atomic_and(ptr, i, v)`                 | bitwise and with `v`                              |
| `atomic_or(ptr, i, v)`                  | bitwise or with `v`                               |
| `atomic_xor(ptr, i, v)`                 | bitwise exclusive or with `v`                     |
| `atomic_exchange(ptr, i, v)`            | replaces it by `v`                                |
| `atomic_cas(ptr, i, expected, new)`     | replaces it by `new` if it equals `expected`      |

Each of them returns the old element as a `Value`. `atomic_cas` is a compare-and-swap,
which is the building block for other atomic updates. Atomics are slower than plain
accesses, so use them where groups really meet on the same element.

## Size

`ptr.size` is the number of elements of the array, as a value of the kernel. `ptr.dtype`
is its type. These are the way for a kernel to know the length of an array that a
launch gave:

```python
@yl.kernel
def fill(y: yl.ptr(yl.i32)):
    i = yl.range(4)
    yl.store(y, i, 7, where=i < y.size)
```

## Memory of the group and the thread

`yl.shared` and `yl.private` allocate memory of their own. See
[Threads, shared memory and barriers](threads.md).
