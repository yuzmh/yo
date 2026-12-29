"""Fast kernels and arrays in Python.

    import yothon as yo

    @yo.jit
    def matmul(a, b, y):
        i, j, k = yo.axes(y, b.shape[0])
        y[i, j] = yo.sum(a[i, k] * b[k, j], k)

    dev = yo.device("cpu")
    a, b = dev.ones((256, 512)), dev.ones((512, 128))
    y = dev.empty((256, 128))
    matmul(a, b, y)

A kernel stores into its arguments, or returns new arrays. Arrays also compute on their
own, with the operators and methods of NumPy. Results are computed when somebody needs
them, and what waits becomes one kernel. The same functions work on arrays and on the
values of a kernel.
"""

from yothon import _core
from yothon._core import *  # noqa: F403
from yothon.arr import DType, clip, device, dtype, fma, reduce, sign, where
from yothon.kern import (
    Function,
    axes,
    axis,
    bind,
    constant,
    jit,
    loop,
    other,
    store,
    until,
    update,
    var,
    when,
)
from yothon.ops import (
    all,
    any,
    argmax,
    argmin,
    argsort,
    bincount,
    concat,
    cumprod,
    cumsum,
    einsum,
    mean,
    norm,
    prod,
    scan,
    softmax,
    sort,
    stack,
    std,
    sum,
    take_along_axis,
)

for _name in (
    "u1 u2 u4 u8 u16 u32 u64 i2 i4 i8 i16 i32 i64 f16 bf16 f32 f64 index".split()
):
    globals()[_name] = dtype(_name)

#: Groups of types, for parameters such as ``T: yo.Float``.
UInt = tuple(map(dtype, "u1 u2 u4 u8 u16 u32 u64".split()))
SInt = tuple(map(dtype, "i2 i4 i8 i16 i32 i64".split()))
Float = tuple(map(dtype, "f16 bf16 f32 f64".split()))
Int = UInt + SInt
Num = Int + Float

#: The version of the library.
__version__ = "{}.{}.{}".format(
    _core._version // 10000, _core._version // 100 % 100, _core._version % 100
)
