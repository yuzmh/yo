# Guide

| Class         | What it is                                                                       |
| ------------- | -------------------------------------------------------------------------------- |
| `Context`     | a device with everything that belongs to it                                      |
| `Kernel`      | a function that stores into its arguments and can be launched                    |
| `Function`    | a function on values, which kernels and other functions call                     |
| `Tensor`      | a symbolic value: it says how elements will be computed when a kernel runs       |
| `Buffer`      | memory of the device                                                             |
| `ElementType` | the type of an element                                                           |

All but the context are handles, which are as cheap to copy as a pointer. The context owns what they
stand for, and frees it at its end. The code below uses `using namespace yo;` and an open context
`Ctx`. The C interface has the same parts, see the [reference](reference.md#c).

## Contexts

`Context::create` takes `"cpu"`, `"rocm"` for the first GPU of AMD, or `"rocm:N"` for another. It
returns null if the device cannot be used.

Only one thread may use a context at a time, but several contexts can be used by several threads.
Objects of one context cannot be used in another.

## Values and axes

`createAxis(N)` is a new axis. It stands for all indices from 0 to `N - 1`. Everything that is
computed from it depends on it too:

```cpp
Kernel K = Ctx->createKernel();
Tensor X = K.addArgument(F32, {8, 4}), Y = K.addArgument(F32, {8});
Tensor I = K.createAxis(8);

store(Y(I), X(I, I.getInt(0)) + X(I, I.getInt(3))); // The sum of two columns.
```

The indices of an axis are computed in any order and in parallel. `X(I, J)` is an element of a
tensor. A position is any value of the type `Index`: an axis, something computed from axes, the
number of an iteration, or an element of memory after `cast(V, Index)`.

!!! warning

    Positions have to be inside of the shape. Yo checks those whose range it knows when the kernel
    is built, and none while the kernel runs. All others that are out of bounds read or write other
    memory.

Operations also take whole tensors of the same shape, and scalars without axes go with every tensor:
`store(Y, X * 2 + Y)`. There is no other broadcasting; use axes to say which element belongs to
which.

`bind(V, {J, I})` is the opposite of taking elements: the tensor whose element at `J, I` is `V`. It
has to name all axes that `V` depends on. A bound tensor does not have to be in memory: the compiler
decides.

Both operands of an operation have the same type. `cast` keeps the number and `bitCast` the bits. A
plain number takes the type of the other operand, and `V.getInt(3)` or `V.getFloat(0.5)` makes one of
the type of `V`.

## Reductions

`reduce(Op, V, {J})` combines `V` over all indices of `J`, by `Add`, `Mul`, `Min`, `Max`, `And`, `Or`
or `Xor`. `sum(V, {J})` is the most frequent one:

```cpp
Kernel K = Ctx->createKernel();
Tensor X = K.addArgument(F32, {8, 4}), Y = K.addArgument(F32, {8, 4});
Tensor I = K.createAxis(8), J = K.createAxis(4);

Tensor V = X(I, J);
Tensor E = exp(V - reduce(BinaryOp::Max, V, {J}));
store(Y(I, J), E / sum(E, {J})); // The softmax of each row.
```

The result still depends on the other axes, `I` here. The order is not defined, so a sum of floats
may differ a little between devices and numbers of threads. The type stays the same: cast small
numbers to a wider type before you add many of them.

## Stores and updates

`store(Place, V)` writes a whole tensor or an element. All axes that the value depends on have to be
in the positions. If two indices lead to the same place, one of their values stays.

Stores take effect in the order of the calls. A value that was read before keeps the old elements,
also in a single store that reads its own memory:

```cpp
store(X(I), X(99 - I)); // Reverse X in place.
```

`update(Op, Place, V)` combines instead. Any number of indices may lead to the same place, and none
of them gets lost:

```cpp
update(BinaryOp::Add, Bins(cast(Color(I), Index)), Bins.getInt(1)); // A histogram.
```

There is no condition around a store. `select(C, A, B)` chooses between two values, and both are
computed.

## Variables, constants and loops

`createVariable` adds memory that lives for one launch, and `createConstant` a tensor whose elements
are known. Most kernels need no variables, as each value can be used more than once.

A loop runs its iterations one after another. Memory brings a value from one to the next:

```cpp
Kernel K = Ctx->createKernel();
Tensor Heat = K.addArgument(F64, {100});

K.loop(1000, [&](Tensor Step) {
  Tensor I = K.createAxis(98), Mid = Heat(I + 1);
  store(Heat(I + 1), Mid * 0.5 + (Heat(I) + Heat(I + 2)) * 0.25);
});
```

Each iteration launches its work again. So it should be a pass over much data, and not a loop over
single elements.

## Functions

```cpp
Function Mix = Ctx->createFunction();
Tensor A = Mix.addArgument(F32), B = Mix.addArgument(F32);
Tensor T = Mix.addArgument(F32);
Mix.setResult(A + T * (B - A));

store(Y(I), Mix(X(I), Y(I), Y.getFloat(0.25)));
```

A call costs nothing when the kernel runs, as the compiler optimizes both together. The first call,
compilation or launch closes a function: nothing can be added after that.

## Buffers and launches

```cpp
Buffer B = Ctx->createBuffer(I32, {2, 3});
int32_t Data[2][3] = {{1, 2, 3}, {4, 5, 6}};
bool Good = B.write(Data) && K(B) && B.read(Data);
```

Elements are in the order of rows, without gaps. `B.getData<int32_t>()` is the memory itself, for
access without a copy. It is null on a GPU.

A launch takes one buffer for each argument, with the same type and shape. The first one compiles the
kernel if `K.compile()` did not. Launches, reads and writes take effect in their order. On a GPU, a
launch may return while the kernel still runs, and `read` and `Ctx->wait()` wait for it.

A buffer that the kernel stores into cannot be another argument of the same launch. To work in place,
build a kernel with one argument that it reads and writes.

## Errors

Functions that do something return true on success, and `getLastError()` is the text of the last
error of the thread. Functions that build values return a null value after a mistake, and accept one.
A kernel remembers its first mistake, so it is enough to check `compile` or `launch`:

```cpp
Tensor I = K.createAxis(4);
store(X(I), X(I + 1));
if (!K.compile())
  puts(getLastError()); // 'yo.load' op reaches position 4 of a dimension of length 4
```

These mistakes are not found: positions out of bounds that depend on data, divisions of integers by
zero, shifts by the width or more, and reads of memory before the first store.

## Limits

- Shapes and the lengths of axes and loops are fixed when the kernel is built.
- There are at most 8 dimensions, and none of length 0.
- There are no scans, and no loops whose length depends on data.
- A context has one device. Kernels live as long as their context.
