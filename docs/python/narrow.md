# Narrow types

Types of less than 8 bits are _narrow_. They are `u1` (a Boolean) and the integers
`u2` and `u4`. In memory, narrow elements are packed: an array of 32 `u1` elements takes
4 bytes, and an array of `u2` elements takes 2 bits each.

```python
import yothon as yo
import yothon.lang as yl

dev = yo.device("cpu")
flags = dev.zeros(32, yl.u1)
assert flags.nbytes == 4

nibbles = dev.zeros(8, yl.u4)
assert nibbles.nbytes == 4
```

Elements are written from the least bit on, so element 0 is the lowest bits of the first
byte.

Narrow elements work like any other type in a kernel. Yo computes operations on tiles of
narrow types on whole words. You do not need to do anything for this.

Two rules follow from the packing:

- A kernel gets the memory of a slice only if it starts at a multiple of 32 bits. Another
  slice is copied for the launch, and copied back if the kernel writes it.
- Elements that share a word are written together. Two groups that write neighboring
  narrow elements at the same time race, which is undefined, as for any other element.

Arrays of `u2` and `u4` show as `uint8` in NumPy, one element per byte. Files store them
as `u8`. See [Arrays and NumPy](arrays.md).

```python
@yl.kernel
def bump(x: yl.ptr(yl.u4), B: yl.const):
    i = yl.range(B)
    x[i] = x[i] + 1


dev = yo.device("ref")
x = dev.array([0, 1, 14, 15], yl.u4)
bump[1](x, B=4)
assert x.tolist() == [1, 2, 15, 0]
```

The sum wraps as an unsigned integer of 4 bits, so 15 + 1 is 0.
