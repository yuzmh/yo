//! The functions of `yothon.lang` for the grid, memory and shapes.

use pyo3::{prelude::*, types::PyTuple};
use yo_lang::{Arith, Fault, Guard, Operand, Trace, check_step};

use crate::{
    dtype::DType,
    elem::{known, read},
    flow::Loop,
    mem::Pointer,
    trace::{self, Res, operand, operands, raise},
    val::{Axes, Value, list},
};

pub type Any<'a, 'py> = &'a Bound<'py, PyAny>;

/// Calls `f` with the kernel under construction and some operands.
pub fn apply<const N: usize, T>(
    py: Python<'_>,
    args: [Any<'_, '_>; N],
    f: impl FnOnce(&Trace, [Operand; N]) -> yo_lang::Res<T>,
) -> PyResult<T> {
    trace::with(py, |t| {
        let mut out = [Operand::Num(yo::Num::Int(0)); N];
        for (slot, x) in out.iter_mut().zip(args) {
            *slot = operand(t, x)?;
        }

        Ok(f(t, out)?)
    })
}

/// Calls `f` with the kernel under construction, for a function without operands.
fn index(
    py: Python<'_>,
    f: impl FnOnce(&Trace) -> yo_lang::Res<yo_lang::Value>,
) -> PyResult<Value> {
    trace::with(py, |t| Ok(Value(f(t)?)))
}

// Places in the grid.

/// The tile of `n` indices that this group owns: `group_id(axis) * n` and following.
///
/// All groups together have every index below `grid * n` once. The launch makes sure
/// that these fit into an i32.
#[pyfunction]
#[pyo3(signature = (n, axis=0))]
pub fn range(py: Python<'_>, n: u32, axis: u8) -> PyResult<Value> {
    index(py, |t| t.range(n, axis))
}

/// The index of this group along an axis of the grid.
#[pyfunction]
#[pyo3(signature = (axis=0))]
pub fn group_id(py: Python<'_>, axis: u8) -> PyResult<Value> {
    index(py, |t| t.group_id(axis))
}

/// The extent of the grid along an axis.
#[pyfunction]
#[pyo3(signature = (axis=0))]
pub fn grid(py: Python<'_>, axis: u8) -> PyResult<Value> {
    index(py, |t| t.grid(axis))
}

/// Gives the group `threads` threads, which run the rest of the kernel side by side.
///
/// Such a kernel works with scalars and vectors instead of tiles, and tells its
/// threads apart with `yl.thread_id()`. `subgroup` is the number of threads that
/// `yl.sub_reduce` and `yl.sub_scan` combine. This comes before anything else.
#[pyfunction]
#[pyo3(signature = (threads, subgroup=None))]
pub fn group(py: Python<'_>, threads: u32, subgroup: Option<u32>) -> PyResult<()> {
    trace::with(py, |t| Ok(t.group(threads, subgroup)?))
}

/// The number of this thread within its group.
#[pyfunction]
pub fn thread_id(py: Python<'_>) -> PyResult<Value> {
    index(py, |t| Ok(t.thread_id()))
}

/// The number of this thread among all of the grid:
/// `group_id(axis) * threads + thread_id()`.
#[pyfunction]
#[pyo3(signature = (axis=0))]
pub fn thread_range(py: Python<'_>, axis: u8) -> PyResult<Value> {
    index(py, |t| t.thread_range(axis))
}

/// The number of this subgroup within its group.
#[pyfunction]
pub fn sub_id(py: Python<'_>) -> PyResult<Value> {
    index(py, Trace::sub_id)
}

/// Combines a scalar over the threads of the subgroup. `op` is as in `yl.reduce`.
#[pyfunction]
#[pyo3(signature = (x, op="add"))]
pub fn sub_reduce(py: Python<'_>, x: Any<'_, '_>, op: &str) -> PyResult<Value> {
    apply(py, [x], |t, [x]| t.sub_reduce(x, Arith::monoid(op)?)).map(Value)
}

/// Combines a scalar over the threads of the subgroup up to this one.
#[pyfunction]
#[pyo3(signature = (x, op="add"))]
pub fn sub_scan(py: Python<'_>, x: Any<'_, '_>, op: &str) -> PyResult<Value> {
    apply(py, [x], |t, [x]| t.sub_scan(x, Arith::monoid(op)?)).map(Value)
}

/// Waits until all threads of the group are here, and makes their writes visible to
/// each other. Kernels on tiles need none.
#[pyfunction]
pub fn barrier(py: Python<'_>) -> PyResult<()> {
    trace::with(py, |t| {
        t.barrier();
        Ok(())
    })
}

// Memory.

/// Memory of `count` elements that the threads of the group share. Its contents are
/// undefined at first.
#[pyfunction]
pub fn shared(py: Python<'_>, dtype: Any<'_, '_>, count: u32) -> PyResult<Pointer> {
    let (dtype, lanes) = known(&read(&PyTuple::new(py, [dtype])?)?)?;

    trace::with(py, |t| Ok(Pointer(t.shared(dtype, lanes, count)?)))
}

/// Memory of `count` elements for this thread. Its contents are undefined at first.
#[pyfunction]
pub fn private(py: Python<'_>, dtype: Any<'_, '_>, count: u32) -> PyResult<Pointer> {
    let (dtype, lanes) = known(&read(&PyTuple::new(py, [dtype])?)?)?;

    trace::with(py, |t| Ok(Pointer(t.private(dtype, lanes, count)?)))
}

fn guard(t: &Trace, boundary: bool, mask: Option<Any<'_, '_>>) -> Res<Guard> {
    Ok(Guard {
        boundary,
        mask: mask.map(|m| operand(t, m)).transpose()?,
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
        let i = operand(t, i)?;
        let guard = guard(t, boundary, r#where)?;
        let other = other.map(|v| operand(t, v)).transpose()?;

        Ok(Value(t.load_with(ptr.0, i, lanes, guard, other)?))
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
        let i = operand(t, i)?;
        let value = operand(t, value)?;
        let guard = guard(t, boundary, r#where)?;

        Ok(t.store_with(ptr.0, i, value, guard)?)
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
                apply(py, [i, value], |t, [i, v]| t.atomic(ptr.0, i, v, $op)).map(Value)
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
    apply(py, [i, expected, new], |t, [i, e, n]| {
        t.atomic_cas(ptr.0, i, e, n)
    })
    .map(Value)
}

// Shapes.

/// A tile with the number of each element in row-major order, or a vector with the
/// number of each lane.
#[pyfunction]
#[pyo3(signature = (*shape, lanes=None))]
pub fn iota(py: Python<'_>, shape: &Bound<'_, PyTuple>, lanes: Option<u32>) -> PyResult<Value> {
    trace::with(py, |t| {
        let dims = dims(shape)?;

        Ok(Value(match lanes {
            Some(n) if dims.is_empty() => t.iota_lanes(n)?,
            Some(_) => return Err(Fault::Value("give a shape or lanes, not both".into()).into()),
            None => t.iota(&dims)?,
        }))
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
    trace::with(py, |t| {
        let x = operand(t, x)?;

        Ok(Value(t.broadcast_to(x, &dims(shape)?)?))
    })
}

/// A vector of the given scalars.
#[pyfunction]
#[pyo3(signature = (*lanes))]
pub fn vec(py: Python<'_>, lanes: &Bound<'_, PyTuple>) -> PyResult<Value> {
    trace::with(py, |t| Ok(Value(t.vec(&operands(t, lanes)?)?)))
}

/// A vector with a scalar in every lane.
#[pyfunction]
pub fn splat(py: Python<'_>, x: Any<'_, '_>, lanes: u32) -> PyResult<Value> {
    apply(py, [x], |t, [x]| t.splat(x, lanes)).map(Value)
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
        t.reduce(x, Arith::monoid(op)?, list(&axis), keepdims)
    })
    .map(Value)
}

/// Combines each element of a tile with all before it along an axis. `op` is as in
/// `yl.reduce`.
#[pyfunction]
#[pyo3(signature = (x, op="add", axis=-1))]
pub fn scan(py: Python<'_>, x: Any<'_, '_>, op: &str, axis: i64) -> PyResult<Value> {
    apply(py, [x], |t, [x]| t.scan(x, Arith::monoid(op)?, axis)).map(Value)
}

// Elements.

/// Converts to another type, whatever that loses.
///
/// Integers keep their lower bits. Floats lose their fraction, and stop at the limits
/// of the type; NaN becomes 0. As u1, everything but 0 is 1.
#[pyfunction]
pub fn cast(py: Python<'_>, x: Any<'_, '_>, dtype: DType) -> PyResult<Value> {
    apply(py, [x], |t, [x]| t.cast(x, dtype.core())).map(Value)
}

/// Takes the bits of a value as another type of the same width.
#[pyfunction]
pub fn bitcast(py: Python<'_>, x: Any<'_, '_>, dtype: DType) -> PyResult<Value> {
    apply(py, [x], |t, [x]| t.bitcast(x, dtype.core())).map(Value)
}

/// States that a condition holds, for all elements if it is a tile.
///
/// The compiler relies on it. If it does not hold, anything can happen.
#[pyfunction]
pub fn assume(py: Python<'_>, cond: Any<'_, '_>) -> PyResult<()> {
    apply(py, [cond], |t, [cond]| t.assume(cond))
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
    check_step(step).map_err(raise)?;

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
