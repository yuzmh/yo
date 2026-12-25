# yo-ana

Facts about Yolang values, used by the rules and the passes. Facts are proven, never guessed.

- `Fact` is what is known about each element of a value: its bits, its range, and the class of a
  floating-point number. `Facts` holds one `Fact` for each value, and `refine` adds what a condition
  tells.
- `uses` counts the users of each value, and `live` finds what a kernel needs.
- `strides` tells by how much a tile of indices grows along each dimension, as `Strides`.
- `alias` says how two pointers relate, as an `Alias`: whether they may share memory.
- `trips` counts the iterations of a loop, and `counter` gives the `Fact` of its counter.
- `Real` is a set of classes that a floating-point number may be in.

Each analysis keeps one entry for each value, in an array, since values are dense numbers.
