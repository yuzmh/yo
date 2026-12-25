"""The language of kernels. By convention it is imported as ``yl``.

    import yothon as yo
    import yothon.lang as yl

    @yl.kernel
    def add(a: yl.ptr(yl.f32), b: yl.ptr(yl.f32), y: yl.ptr(yl.f32), B: yl.const):
        i = yl.range(B)
        y[i] = a[i] + b[i]

    dev = yo.device("ref")
    a = dev.ones(1024)
    y = dev.empty(1024)
    add[4](a, a, y, B=256)

A launch runs groups, one for each point of a grid, in any order and in parallel. A
kernel is written for one group, at the level that suits it:

- Tiles are arrays that the whole group computes together. ``yl.range(B)`` is the tile
  of indices that belong to the group, and operations on tiles broadcast as in NumPy.
- Scalars and vectors. ``yl.load(a, i, lanes=8)`` reads a vector.
- Threads. After ``yl.group(threads=64)`` each value belongs to one of 64 threads,
  which share memory from ``yl.shared`` and meet at a ``yl.barrier()``.

Types
    Integers and floats convert on their own only to a type that has all their values:
    i16 to i32 or f32, but not i32 to f32, and u32 and i32 do not mix. ``yl.f32(x)``
    converts to any type. Numbers of Python take the type of the other operand.
    Integer arithmetic wraps. Comparisons give u1, a Boolean, which & | ^ and ~ combine.

    A type can stay open, as in ``def add[T](a: yl.ptr(T), y: yl.ptr(T), b: T)``. The
    arrays of a launch tell it, or a keyword, ``T=yl.f32``, and the body sees it as ``T``.
    ``T: yl.Float`` limits it to a group of types. ``yl.ptr(yl.Vec(T, 4))`` is an array of
    vectors, whose lanes are the last axis of the array.

Control flow
    A ``for`` over ``range`` is unrolled. A ``for`` over ``yl.loop(n)``, and ``if`` and
    ``while`` on traced scalars, run with the kernel. Helpers that have these need
    ``@yl.func``. For elements of tiles there is ``yl.select``.

Variants
    Python runs the body once for each combination of types, constants, device and
    layout of the arrays, and the result is kept. So the body has no other effects,
    and later changes of the variables around it do not show until ``add.clear()``.

What the kernel has to ensure
    Some things cost too much to check, and damage memory or stop the process if they
    are wrong: an index out of bounds without ``boundary=True``, a write that another
    group reads or writes without atomics, an integer division by zero, a shift by
    the width or more, and a wrong ``yl.assume``. The device "ref" reports most of them.
"""

from yothon._yo import (
    Compiled,
    Contract,
    DType,
    Float,
    Int,
    Kernel,
    Launcher,
    Loop,
    Number,
    Pointer,
    SInt,
    Stats,
    UInt,
    Value,
    Vec,
    abs,
    abs_diff,
    acos,
    add_carry,
    add_sat,
    asin,
    assume,
    atan,
    atan2,
    atomic_add,
    atomic_and,
    atomic_cas,
    atomic_exchange,
    atomic_max,
    atomic_min,
    atomic_or,
    atomic_xor,
    avg_ceil,
    avg_floor,
    barrier,
    bf16,
    bitcast,
    bitreverse,
    broadcast_to,
    bswap,
    cast,
    cbrt,
    ceil,
    clmul,
    clz,
    compress,
    const,
    copysign,
    cos,
    cosh,
    cospi,
    ctz,
    dot2,
    dot4,
    erf,
    exp,
    exp2,
    expand,
    expm1,
    f16,
    f32,
    f64,
    floor,
    fma,
    fshl,
    gelu,
    grid,
    group,
    group_id,
    hypot,
    i8,
    i16,
    i32,
    i64,
    iota,
    kernel,
    load,
    log,
    log1p,
    log2,
    lookup,
    loop,
    maximum,
    minimum,
    mix,
    mul_wide,
    mulhi,
    normal,
    pdep,
    pext,
    philox,
    popcount,
    pow,
    private,
    ptr,
    quot,
    range,
    reduce,
    rem,
    rotl,
    round,
    round_shift,
    rsqrt,
    scalar,
    scan,
    select,
    shared,
    shuffle,
    sigmoid,
    sin,
    sinh,
    sinpi,
    softplus,
    sort,
    splat,
    sqrt,
    store,
    sub_borrow,
    sub_id,
    sub_reduce,
    sub_sat,
    sub_scan,
    tan,
    tanh,
    thread_id,
    thread_range,
    trunc,
    u1,
    u2,
    u4,
    u8,
    u16,
    u32,
    u64,
    uniform,
    vector,
)
from yothon.flow import func

__all__ = sorted(name for name in globals() if not name.startswith("_"))
