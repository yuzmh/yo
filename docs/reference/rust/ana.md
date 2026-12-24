# yo-ana

Facts about Yolang values, used by the rules and the passes. Facts are proven, never guessed.

- `Fact` is what is known about each element of a value: its bits, its range, and the class of a
  floating-point number. `Facts` holds one `Fact` for each value, and `refine` adds what a condition
  tells.
- `uses` counts the users of each value, and `live` finds what a kernel needs.
- `strides` describes tiles of indices that are affine in the position.
- `alias` relates pointers: whether two of them may share memory.
- `trips` counts the iterations of a loop.
- `Real` describes the floating-point facts.

Each analysis keeps one entry for each value, in an array, since values are dense numbers.
