//! The functions of `yothon.lang` that a kernel calls.

use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};
use yo_yl::{Class, Flags, Inst, Op, Scalar, Space, Ty};

use crate::{
    dtype::{DType, Num},
    flow::Loop,
    mem::{Extent, Guard, Pointer},
    trace::{self, Arith, Fault, Operand, Res, Trace, fits},
    val::{Axes, Value, reduce as reduce_value},
};

pub type Any<'a, 'py> = &'a Bound<'py, PyAny>;

/// Appends an operation on some operands.
pub fn apply<const N: usize, T>(
    py: Python<'_>,
    args: [Any<'_, '_>; N],
    f: impl FnOnce(&mut Trace, [Operand; N]) -> Res<T>,
) -> PyResult<T> {
    trace::with(py, |t| {
        let mut out = [Operand::Num(Num::Int(0)); N];
        for (slot, x) in out.iter_mut().zip(args) {
            *slot = t.operand(x)?;
        }

        f(t, out)
    })
}

// Places in the grid.

/// Appends an instruction without operands that gives an index.
fn index(py: Python<'_>, axis: u8, op: Op) -> PyResult<Value> {
    trace::with(py, |t| {
        check_axis(axis)?;
        let v = (t.b).push(Inst::new(op, Ty::I32, &[]).with_sub(axis));

        Ok(t.wrap(v, DType::I32))
    })
}

fn check_axis(axis: u8) -> Res<()> {
    if axis > 2 {
        return Fault::value(format!("the grid has the axes 0, 1 and 2, not {axis}"));
    }

    Ok(())
}

/// Returns `group_id * n + lane`, and has each launch check that it fits.
fn owned(
    t: &mut Trace,
    axis: u8,
    n: u32,
    ty: Ty,
    lane: impl FnOnce(&mut Trace) -> yo_yl::Val,
) -> Value {
    let span = &mut t.spans[usize::from(axis)];
    *span = (*span).max(n);

    let flags = Flags::NSW | Flags::NUW;
    let group = t.b.group_id(axis);
    let count = t.b.int(Ty::I32, i64::from(n));
    let base = t.b.elem(Op::Mul, &[group, count], flags);
    let base = t.b.splat(base, ty);
    let lane = lane(t);
    let v = t.b.elem(Op::Add, &[base, lane], flags);

    t.wrap(v, DType::I32)
}

/// The tile of `n` indices that this group owns: `group_id(axis) * n` and following.
///
/// All groups together have every index below `grid * n` once. The launch makes sure
/// that these fit into an i32.
#[pyfunction]
#[pyo3(signature = (n, axis=0))]
pub fn range(py: Python<'_>, n: u32, axis: u8) -> PyResult<Value> {
    trace::with(py, |t| {
        check_axis(axis)?;
        if n > i32::MAX as u32 {
            return Fault::value(format!("a group cannot own {n} indices"));
        }
        let ty = t.tile(Scalar::I32, &[n])?;

        Ok(owned(t, axis, n, ty, |t| t.b.iota(ty)))
    })
}

/// The index of this group along an axis of the grid.
#[pyfunction]
#[pyo3(signature = (axis=0))]
pub fn group_id(py: Python<'_>, axis: u8) -> PyResult<Value> {
    index(py, axis, Op::GroupId)
}

/// The extent of the grid along an axis.
#[pyfunction]
#[pyo3(signature = (axis=0))]
pub fn grid(py: Python<'_>, axis: u8) -> PyResult<Value> {
    index(py, axis, Op::Grid)
}

/// Gives the group `threads` threads, which run the rest of the kernel side by side.
///
/// Such a kernel works with scalars and vectors instead of tiles, and tells its
/// threads apart with `yl.thread_id()`. `subgroup` is the number of threads that
/// `yl.sub_reduce` and `yl.sub_scan` combine. This comes before anything else.
#[pyfunction]
#[pyo3(signature = (threads, subgroup=None))]
pub fn group(py: Python<'_>, threads: u32, subgroup: Option<u32>) -> PyResult<()> {
    trace::with(py, |t| {
        if !t.func().block(t.b.block()).insts.is_empty() || t.func().threads != 1 {
            return Fault::value("yl.group comes first, and only once");
        }
        if threads == 0 {
            return Fault::value("a group has at least one thread");
        }
        if subgroup.is_some_and(|s| s == 0 || !threads.is_multiple_of(s)) {
            return Fault::value("the threads of a group make up whole subgroups");
        }

        let f = t.b.func_mut();
        f.threads = threads;
        f.subgroup = subgroup.unwrap_or(0);

        Ok(())
    })
}

/// The number of this thread within its group.
#[pyfunction]
pub fn thread_id(py: Python<'_>) -> PyResult<Value> {
    trace::with(py, |t| {
        let v = thread(t);
        Ok(t.wrap(v, DType::I32))
    })
}

fn thread(t: &mut Trace) -> yo_yl::Val {
    if t.func().threads == 1 {
        return t.b.int(Ty::I32, 0);
    }

    t.b.push(Inst::new(Op::LocalId, Ty::I32, &[]))
}

/// The number of this thread among all of the grid:
/// `group_id(axis) * threads + thread_id()`.
#[pyfunction]
#[pyo3(signature = (axis=0))]
pub fn thread_range(py: Python<'_>, axis: u8) -> PyResult<Value> {
    trace::with(py, |t| {
        check_axis(axis)?;
        let n = t.func().threads;

        Ok(owned(t, axis, n, Ty::I32, thread))
    })
}

/// The number of this subgroup within its group.
#[pyfunction]
pub fn sub_id(py: Python<'_>) -> PyResult<Value> {
    trace::with(py, |t| {
        let v = if subgroup(t)? == 1 {
            t.b.int(Ty::I32, 0)
        } else {
            t.b.push(Inst::new(Op::SubId, Ty::I32, &[]))
        };

        Ok(t.wrap(v, DType::I32))
    })
}

fn subgroup(t: &Trace) -> Res<u32> {
    match t.func().subgroup {
        0 if t.func().threads == 1 => Ok(1),
        0 => Fault::value("give the size of subgroups: yl.group(threads, subgroup=...)"),
        n => Ok(n),
    }
}

/// Combines a scalar over the threads of the subgroup. `op` is as in `yl.reduce`.
#[pyfunction]
#[pyo3(signature = (x, op="add"))]
pub fn sub_reduce(py: Python<'_>, x: Any<'_, '_>, op: &str) -> PyResult<Value> {
    combine(py, x, op, Op::SubReduce)
}

/// Combines a scalar over the threads of the subgroup up to this one.
#[pyfunction]
#[pyo3(signature = (x, op="add"))]
pub fn sub_scan(py: Python<'_>, x: Any<'_, '_>, op: &str) -> PyResult<Value> {
    combine(py, x, op, Op::SubScan)
}

fn combine(py: Python<'_>, x: Any<'_, '_>, op: &str, how: Op) -> PyResult<Value> {
    apply(py, [x], |t, [x]| {
        let dtype = t.dtype(x);
        let monoid = t.pick(Arith::monoid(op)?, dtype)?;
        let v = t.convert(x, dtype)?;

        if subgroup(t)? == 1 {
            return Ok(t.wrap(v, dtype));
        }

        let ty = t.ty(v);
        let v = (t.b).push(Inst::new(how, ty, &[v]).with_sub(monoid as u8));

        Ok(t.wrap(v, dtype))
    })
}

/// Waits until all threads of the group are here, and makes their writes visible to
/// each other. Kernels on tiles need none.
#[pyfunction]
pub fn barrier(py: Python<'_>) -> PyResult<()> {
    trace::with(py, |t| {
        if t.func().threads > 1 {
            t.b.push(Inst::new(Op::Barrier, Ty::VOID, &[]));
        }

        Ok(())
    })
}

// Memory.

/// Memory of `count` elements that the threads of the group share. Its contents are
/// undefined at first.
#[pyfunction]
pub fn shared(py: Python<'_>, dtype: DType, count: u32) -> PyResult<Pointer> {
    local(py, Space::Shared, dtype, count)
}

/// Memory of `count` elements for this thread. Its contents are undefined at first.
#[pyfunction]
pub fn private(py: Python<'_>, dtype: DType, count: u32) -> PyResult<Pointer> {
    local(py, Space::Private, dtype, count)
}

fn local(py: Python<'_>, space: Space, dtype: DType, count: u32) -> PyResult<Pointer> {
    trace::with(py, |t| {
        if count == 0 || count > i32::MAX as u32 {
            return Fault::value(format!("{count} elements are none or too many"));
        }

        Ok(Pointer {
            val: t.b.alloc(space, dtype.elem, count),
            scope: t.scope(),
            dtype,
            extent: Extent::Count(count),
        })
    })
}

fn guard(t: &Trace, boundary: bool, mask: Option<Any<'_, '_>>) -> Res<Guard> {
    Ok(Guard {
        boundary,
        mask: mask.map(|m| t.operand(m)).transpose()?,
    })
}

/// Reads the elements of `ptr` with the indices `i`.
///
/// With `boundary=True`, indices outside of the array give `other`, as do elements
/// where `where` is false. Without it, they are an error that nothing detects.
/// `lanes=8` reads a vector: the element `i` and its 7 neighbors.
#[pyfunction]
#[pyo3(signature = (ptr, i, *, boundary=false, other=None, r#where=None, lanes=None))]
pub fn load(
    py: Python<'_>,
    ptr: &Pointer,
    i: Any<'_, '_>,
    boundary: bool,
    other: Option<Any<'_, '_>>,
    r#where: Option<Any<'_, '_>>,
    lanes: Option<u32>,
) -> PyResult<Value> {
    trace::with(py, |t| {
        let i = t.operand(i)?;
        let guard = guard(t, boundary, r#where)?;
        let other = other.map(|v| t.operand(v)).transpose()?;

        t.load(ptr, i, lanes, guard, other)
    })
}

/// Writes `value` to the elements of `ptr` with the indices `i`.
///
/// With `boundary=True`, indices outside of the array write nothing, and neither do
/// elements where `where` is false. A vector with a scalar index goes to neighbors.
#[pyfunction]
#[pyo3(signature = (ptr, i, value, *, boundary=false, r#where=None))]
pub fn store(
    py: Python<'_>,
    ptr: &Pointer,
    i: Any<'_, '_>,
    value: Any<'_, '_>,
    boundary: bool,
    r#where: Option<Any<'_, '_>>,
) -> PyResult<()> {
    trace::with(py, |t| {
        let i = t.operand(i)?;
        let value = t.operand(value)?;
        let guard = guard(t, boundary, r#where)?;

        t.store(ptr, i, value, guard)
    })
}

macro_rules! atomics {
    ($($(#[$doc:meta])* $name:ident $op:expr;)*) => {
        $(
            $(#[$doc])*
            #[pyfunction]
            pub fn $name(
                py: Python<'_>,
                ptr: &Pointer,
                i: Any<'_, '_>,
                value: Any<'_, '_>,
            ) -> PyResult<Value> {
                apply(py, [i, value], |t, [i, v]| t.atomic(ptr, i, v, $op))
            }
        )*
    };
}

atomics! {
    /// Adds to elements at once, and returns the old ones.
    atomic_add Some(Arith::Add);
    /// Replaces elements by the lesser of them and a value, and returns the old ones.
    atomic_min Some(Arith::Min);
    /// Replaces elements by the greater of them and a value, and returns the old ones.
    atomic_max Some(Arith::Max);
    /// Keeps the bits of elements that a value has, and returns the old ones.
    atomic_and Some(Arith::And);
    /// Sets the bits of a value in elements, and returns the old ones.
    atomic_or Some(Arith::Or);
    /// Flips the bits of a value in elements, and returns the old ones.
    atomic_xor Some(Arith::Xor);
    /// Replaces elements by a value, and returns the old ones.
    atomic_exchange None;
}

/// Replaces elements that equal `expected` by `new`, and returns the old ones.
#[pyfunction]
pub fn atomic_cas(
    py: Python<'_>,
    ptr: &Pointer,
    i: Any<'_, '_>,
    expected: Any<'_, '_>,
    new: Any<'_, '_>,
) -> PyResult<Value> {
    apply(py, [i, expected, new], |t, [i, e, n]| t.cas(ptr, i, e, n))
}

// Shapes.

/// A tile with the number of each element in row-major order, or a vector with the
/// number of each lane.
#[pyfunction]
#[pyo3(signature = (*shape, lanes=None))]
pub fn iota(py: Python<'_>, shape: &Bound<'_, PyTuple>, lanes: Option<u32>) -> PyResult<Value> {
    trace::with(py, |t| {
        let dims = dims(shape)?;
        let ty = match lanes {
            Some(n) if dims.is_empty() => t.vector(Scalar::I32, n)?,
            Some(_) => return Fault::value("give a shape or lanes, not both"),
            None => t.tile(Scalar::I32, &dims)?,
        };
        let v = t.b.iota(ty);

        Ok(t.wrap(v, DType::I32))
    })
}

/// Reads extents that stand alone or in one tuple.
fn dims(args: &Bound<'_, PyTuple>) -> PyResult<Vec<u32>> {
    match args.get_item(0) {
        Ok(first) if args.len() == 1 => first.extract().or_else(|_| args.extract()),
        _ => args.extract(),
    }
}

/// Repeats a value so that it has a shape, under the rules of NumPy.
#[pyfunction]
#[pyo3(signature = (x, *shape))]
pub fn broadcast_to(py: Python<'_>, x: Any<'_, '_>, shape: &Bound<'_, PyTuple>) -> PyResult<Value> {
    apply(py, [x], |t, [x]| {
        let dtype = t.dtype(x);
        let v = t.convert(x, dtype)?;
        let ty = t.tile(dtype.elem, &dims(shape)?)?;

        let common = t.common(ty, t.ty(v))?;
        if !fits(common, ty) {
            return Fault::value(format!(
                "{} does not broadcast to {}",
                t.shape_text(t.ty(v)),
                t.shape_text(ty)
            ));
        }
        let v = t.b.broadcast(v, ty);

        Ok(t.wrap(v, dtype))
    })
}

/// A vector of the given scalars.
#[pyfunction]
#[pyo3(signature = (*lanes))]
pub fn vector(py: Python<'_>, lanes: &Bound<'_, PyTuple>) -> PyResult<Value> {
    trace::with(py, |t| {
        let list: Res<Vec<Operand>> = lanes.iter().map(|x| t.operand(&x)).collect();
        let list = list?;
        let dtype = t.join(&list)?;
        let ty = t.vector(dtype.elem, list.len() as u32)?;
        let mut out = t.b.bits(ty, 0);

        for (k, x) in list.into_iter().enumerate() {
            let x = t.convert(x, dtype)?;
            if !t.ty(x).is_scalar() {
                return Fault::ty("a vector consists of scalars");
            }

            out = (t.b).push(Inst::new(Op::Insert, ty, &[out, x]).with_imm(k as u32));
        }

        Ok(t.wrap(out, dtype))
    })
}

/// A vector with a scalar in every lane.
#[pyfunction]
pub fn splat(py: Python<'_>, x: Any<'_, '_>, lanes: u32) -> PyResult<Value> {
    apply(py, [x], |t, [x]| {
        let dtype = t.dtype(x);
        let v = t.convert(x, dtype)?;
        let ty = t.vector(dtype.elem, lanes)?;
        if !t.ty(v).is_scalar() {
            return Fault::ty(format!("{} is no scalar", t.shape_text(t.ty(v))));
        }
        let v = t.b.splat(v, ty);

        Ok(t.wrap(v, dtype))
    })
}

/// Combines the elements of a tile along an axis, several, or all, or the lanes of a
/// vector. The order is unspecified.
///
/// `op` is "add", "mul", "min", "max", "and", "or" or "xor". Tiles have methods such
/// as `x.sum()` for the usual ones.
#[pyfunction]
#[pyo3(signature = (x, op="add", axis=None, keepdims=false))]
pub fn reduce(
    py: Python<'_>,
    x: Any<'_, '_>,
    op: &str,
    axis: Option<Axes>,
    keepdims: bool,
) -> PyResult<Value> {
    apply(py, [x], |t, [x]| {
        let dtype = t.dtype(x);
        let v = t.convert(x, dtype)?;

        reduce_value(t, v, dtype, Arith::monoid(op)?, axis, keepdims)
    })
}

/// Combines each element of a tile with all before it along an axis. `op` is as in
/// `yl.reduce`.
#[pyfunction]
#[pyo3(signature = (x, op="add", axis=-1))]
pub fn scan(py: Python<'_>, x: Any<'_, '_>, op: &str, axis: i64) -> PyResult<Value> {
    apply(py, [x], |t, [x]| {
        let dtype = t.dtype(x);
        let v = t.convert(x, dtype)?;
        let v = t.scan(v, dtype, Arith::monoid(op)?, axis)?;

        Ok(t.wrap(v, dtype))
    })
}

// Elements.

/// Converts to another type, whatever that loses.
///
/// Integers keep their lower bits. Floats lose their fraction, and stop at the limits
/// of the type; NaN becomes 0. As u1, everything but 0 is 1.
#[pyfunction]
pub fn cast(py: Python<'_>, x: Any<'_, '_>, dtype: DType) -> PyResult<Value> {
    apply(py, [x], |t, [x]| t.cast(x, dtype))
}

/// Takes the bits of a value as another type of the same width.
#[pyfunction]
pub fn bitcast(py: Python<'_>, x: Any<'_, '_>, dtype: DType) -> PyResult<Value> {
    apply(py, [x], |t, [x]| {
        let from = t.dtype(x);
        if from.elem.bits() != dtype.elem.bits() {
            return Fault::ty(format!(
                "{} and {} have different widths",
                from.name(),
                dtype.name()
            ));
        }

        let v = t.convert(x, from)?;
        let v = t.b.cast(Op::Bitcast, v, dtype.elem);

        Ok(t.wrap(v, dtype))
    })
}

/// `a` where `cond` is true, else `b`. Both are computed.
#[pyfunction]
pub fn select(
    py: Python<'_>,
    cond: Any<'_, '_>,
    a: Any<'_, '_>,
    b: Any<'_, '_>,
) -> PyResult<Value> {
    apply(py, [cond, a, b], |t, [c, a, b]| t.select(c, a, b))
}

/// `a` to the power of `b`, as `a ** b`.
///
/// `positive=True` states that `a` is greater than zero. This allows a faster way,
/// which gives NaN for others, and which some devices need.
#[pyfunction]
#[pyo3(signature = (a, b, positive=false))]
pub fn pow(py: Python<'_>, a: Any<'_, '_>, b: Any<'_, '_>, positive: bool) -> PyResult<Value> {
    apply(py, [a, b], |t, [a, b]| {
        if !positive {
            return t.power(a, b);
        }

        let v = t.math(Op::Pow, [a, b])?;
        t.b.func_mut().inst_mut(v.val).flags = Flags::AFN;

        Ok(v)
    })
}

/// States that a condition holds, for all elements if it is a tile.
///
/// The compiler relies on it. If it does not hold, anything can happen.
#[pyfunction]
pub fn assume(py: Python<'_>, cond: Any<'_, '_>) -> PyResult<()> {
    trace::with(py, |t| {
        let cond = t.operand(cond)?;
        let cond = t.boolean(cond)?;
        let all = reduce_value(t, cond, DType::U1, Arith::And, None, false)?;
        t.b.push(Inst::new(Op::Assume, Ty::VOID, &[all.val]));

        Ok(())
    })
}

/// Upper bits of `a:b`, as one number of twice the width, shifted to the left by `c`
/// modulo the width.
#[pyfunction]
pub fn fshl(py: Python<'_>, a: Any<'_, '_>, b: Any<'_, '_>, c: Any<'_, '_>) -> PyResult<Value> {
    apply(py, [a, b, c], |t, args| t.bitwise(Op::Fshl, args))
}

/// Rotates the bits to the left. The number is taken modulo the width.
#[pyfunction]
pub fn rotl(py: Python<'_>, x: Any<'_, '_>, by: Any<'_, '_>) -> PyResult<Value> {
    apply(py, [x, by], |t, [x, by]| t.bitwise(Op::Fshl, [x, x, by]))
}

macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident($t:ident, $($arg:ident),*) $body:expr;)*) => {
        $(
            $(#[$doc])*
            #[pyfunction]
            pub fn $name(py: Python<'_>, $($arg: Any<'_, '_>),*) -> PyResult<Value> {
                apply(py, [$($arg),*], |$t, [$($arg),*]| $body)
            }
        )*
    };
}

/// Appends a function of floats or integers.
fn call<const N: usize>(t: &mut Trace, op: Op, args: [Operand; N]) -> Res<Value> {
    if op.has(Class::FLOAT) {
        t.math(op, args)
    } else {
        t.bitwise(op, args)
    }
}

functions! {
    /// The lesser of two. Of a number and a NaN it is the number.
    minimum(t, a, b) t.arith(Arith::Min, a, b);
    /// The greater of two. Of a number and a NaN it is the number.
    maximum(t, a, b) t.arith(Arith::Max, a, b);
    /// The magnitude.
    abs(t, x) t.abs(x);
    /// The quotient of integers, rounded toward zero. It is as fast as the device
    /// allows, where `//` rounds down as in Python. Division by zero is undefined.
    quot(t, a, b) t.arith(Arith::Quot, a, b);
    /// The remainder that belongs to `yl.quot`, with the sign of `a`.
    rem(t, a, b) t.arith(Arith::Rem, a, b);
    /// The upper half of the product of integers.
    mulhi(t, a, b) t.arith(Arith::MulHi, a, b);
    /// The sum of integers, which stops at the limits of the type.
    add_sat(t, a, b) t.arith(Arith::AddSat, a, b);
    /// The difference of integers, which stops at the limits of the type.
    sub_sat(t, a, b) t.arith(Arith::SubSat, a, b);

    /// The number of ones.
    popcount(t, x) call(t, Op::Popcnt, [x]);
    /// The number of zeros above the highest one.
    clz(t, x) call(t, Op::Clz, [x]);
    /// The number of zeros below the lowest one.
    ctz(t, x) call(t, Op::Ctz, [x]);
    /// The bits in the opposite order.
    bitreverse(t, x) call(t, Op::BitRev, [x]);

    /// `a * b + c`, rounded once.
    fma(t, a, b, c) call(t, Op::Fma, [a, b, c]);
    /// The magnitude of `a` with the sign of `b`.
    copysign(t, a, b) call(t, Op::CopySign, [a, b]);
    /// The square root.
    sqrt(t, x) call(t, Op::Sqrt, [x]);
    /// Rounds down.
    floor(t, x) call(t, Op::Floor, [x]);
    /// Rounds up.
    ceil(t, x) call(t, Op::Ceil, [x]);
    /// Rounds to the nearest integer, and to the even one of two.
    round(t, x) call(t, Op::Round, [x]);
    /// Rounds toward zero.
    trunc(t, x) call(t, Op::FTrunc, [x]);
    /// The exponential.
    exp(t, x) call(t, Op::Exp, [x]);
    /// The power of two.
    exp2(t, x) call(t, Op::Exp2, [x]);
    /// The natural logarithm.
    log(t, x) call(t, Op::Log, [x]);
    /// The binary logarithm.
    log2(t, x) call(t, Op::Log2, [x]);
    /// The sine. In f32 it is exact to about two units in the last place up to 2^20.
    /// Beyond it loses digits, and from about 2^24 on the result means nothing.
    sin(t, x) call(t, Op::Sin, [x]);
    /// The cosine, with the limits of `yl.sin`.
    cos(t, x) call(t, Op::Cos, [x]);
    /// The hyperbolic tangent.
    tanh(t, x) call(t, Op::Tanh, [x]);
}

/// The numbers from `start` up to `stop`, for a `for` that runs with the kernel.
///
/// Write `for k in yl.loop(n):` in the kernel itself, or in a helper with `@yl.func`.
/// The bounds may be traced; `step` is a positive constant. A `range` of Python is
/// unrolled instead. `parallel=True` states that no iteration needs another.
#[pyfunction]
#[pyo3(name = "loop", signature = (start, stop=None, step=1, *, parallel=false))]
pub fn loop_(
    py: Python<'_>,
    start: Py<PyAny>,
    stop: Option<Py<PyAny>>,
    step: i64,
    parallel: bool,
) -> PyResult<Loop> {
    if step <= 0 {
        return Err(PyValueError::new_err("a loop has a positive step"));
    }

    let (start, stop) = match stop {
        Some(stop) => (start, stop),
        None => (0i64.into_pyobject(py)?.into_any().unbind(), start),
    };

    Ok(Loop {
        start,
        stop,
        step,
        parallel,
    })
}
