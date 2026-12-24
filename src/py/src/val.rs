//! Traced values, which behave like numbers of Python.

use pyo3::{
    exceptions::{PyIndexError, PyTypeError},
    prelude::*,
    pyclass::CompareOp,
    types::PyTuple,
};
use yo_yl::{Inst, Op, Ty, Val};

use crate::{
    dtype::DType,
    trace::{self, Arith, Fault, Operand, Res, Trace, Untraceable},
};

/// A value that a kernel computes: a scalar, a vector or a tile.
///
/// Arithmetic on it adds instructions to the kernel that is being compiled.
#[pyclass(frozen, module = "yo.lang")]
pub struct Value {
    /// The number of the scope that made it.
    pub scope: u64,
    pub val: Val,
    pub dtype: DType,
}

type Any<'a, 'py> = &'a Bound<'py, PyAny>;

impl Value {
    /// Appends an operation on this value and another operand.
    fn on(
        &self,
        py: Python<'_>,
        other: Any<'_, '_>,
        f: impl FnOnce(&mut Trace, Operand, Operand) -> Res<Self>,
    ) -> PyResult<Self> {
        trace::with(py, |t| {
            t.check_scope(self.scope)?;
            let other = t.operand(other)?;

            f(t, Operand::Traced(self.val, self.dtype), other)
        })
    }

    /// Appends an operation on this value alone.
    fn alone(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Trace, Val) -> Res<Self>,
    ) -> PyResult<Self> {
        trace::with(py, |t| {
            t.check_scope(self.scope)?;
            f(t, self.val)
        })
    }

    fn arith(&self, py: Python<'_>, op: Arith, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.arith(op, a, b))
    }

    /// Like [`arith`](Self::arith), with this value on the right.
    fn swapped(&self, py: Python<'_>, op: Arith, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.arith(op, b, a))
    }

    fn reduce(
        &self,
        py: Python<'_>,
        op: Arith,
        axis: Option<Axes>,
        keepdims: bool,
    ) -> PyResult<Self> {
        self.alone(py, |t, v| reduce(t, v, self.dtype, op, axis, keepdims))
    }
}

/// One axis, or several.
#[derive(FromPyObject)]
pub enum Axes {
    One(i64),
    Many(Vec<i64>),
}

/// Combines the elements along some axes, or all of them.
pub fn reduce(
    t: &mut Trace,
    v: Val,
    dtype: DType,
    op: Arith,
    axes: Option<Axes>,
    keepdims: bool,
) -> Res<Value> {
    let ty = t.ty(v);
    if !ty.is_tile() {
        if axes.is_some() || keepdims {
            return Fault::ty(format!("{} has no axes", t.shape_text(ty)));
        }

        let v = t.reduce(v, dtype, op, 1)?;
        return Ok(t.wrap(v, dtype));
    }

    let mut dims = t.dims(v)?;
    let list = match axes {
        None => (0..dims.len() as i64).collect(),
        Some(Axes::One(k)) => vec![k],
        Some(Axes::Many(list)) => list,
    };

    let mut set = 0;
    for k in list {
        let k = Trace::axis(k, dims.len())?;
        set |= 1 << k;
        dims[k] = 1;
    }
    if set == 0 {
        return Ok(t.wrap(v, dtype));
    }

    let mut out = t.reduce(v, dtype, op, set)?;
    if keepdims {
        let dims: Vec<i64> = dims.into_iter().map(i64::from).collect();
        out = t.reshape(out, &dims)?;
    }

    Ok(t.wrap(out, dtype))
}

/// Reads a shape or an order, given as several numbers or as one tuple or list.
fn numbers(args: &Bound<'_, PyTuple>) -> PyResult<Vec<i64>> {
    if args.len() == 1
        && let Ok(list) = args.get_item(0)?.extract()
    {
        return Ok(list);
    }

    args.extract()
}

#[pymethods]
impl Value {
    /// The element type.
    #[getter]
    fn dtype(&self) -> DType {
        self.dtype
    }

    /// The extents of a tile. Scalars and vectors have none.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let dims = trace::with(py, |t| {
            t.check_scope(self.scope)?;
            Ok(t.func().shape(t.ty(self.val)).dims().to_vec())
        })?;

        PyTuple::new(py, dims)
    }

    /// The number of lanes of a vector, and 1 for others.
    #[getter]
    fn lanes(&self, py: Python<'_>) -> PyResult<u32> {
        trace::with(py, |t| {
            t.check_scope(self.scope)?;
            Ok(t.ty(self.val).lanes())
        })
    }

    /// The tile with its dimensions in the opposite order.
    #[getter(T)]
    fn transposed(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |t, v| {
            let order: Vec<usize> = (0..t.dims(v)?.len()).rev().collect();
            let v = t.permute(v, &order)?;

            Ok(t.wrap(v, self.dtype))
        })
    }

    /// Converts the elements. See `yl.cast`.
    fn astype(&self, py: Python<'_>, dtype: DType) -> PyResult<Self> {
        self.alone(py, |t, v| t.cast(Operand::Traced(v, self.dtype), dtype))
    }

    /// The same elements in another shape. One extent may be -1.
    #[pyo3(signature = (*shape))]
    fn reshape(&self, py: Python<'_>, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let dims = numbers(shape)?;

        self.alone(py, |t, v| {
            let v = t.reshape(v, &dims)?;
            Ok(t.wrap(v, self.dtype))
        })
    }

    /// Exchanges the dimensions. Each number names the old axis that goes there.
    #[pyo3(signature = (*axes))]
    fn permute(&self, py: Python<'_>, axes: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let axes = numbers(axes)?;

        self.alone(py, |t, v| {
            let rank = t.dims(v)?.len();
            let order: Res<Vec<usize>> = axes.iter().map(|&k| Trace::axis(k, rank)).collect();
            let v = t.permute(v, &order?)?;

            Ok(t.wrap(v, self.dtype))
        })
    }

    /// The sum along one axis, several, or all.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn sum(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.reduce(py, Arith::Add, axis, keepdims)
    }

    /// The product along one axis, several, or all.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn prod(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.reduce(py, Arith::Mul, axis, keepdims)
    }

    /// The least element along one axis, several, or all.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn min(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.reduce(py, Arith::Min, axis, keepdims)
    }

    /// The greatest element along one axis, several, or all.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn max(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.reduce(py, Arith::Max, axis, keepdims)
    }

    /// Whether any element is true.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn any(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.alone(py, |t, v| {
            let v = t.boolean(Operand::Traced(v, self.dtype))?;
            reduce(t, v, DType::U1, Arith::Or, axis, keepdims)
        })
    }

    /// Whether all elements are true.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn all(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.alone(py, |t, v| {
            let v = t.boolean(Operand::Traced(v, self.dtype))?;
            reduce(t, v, DType::U1, Arith::And, axis, keepdims)
        })
    }

    /// One lane of a vector.
    fn __getitem__(&self, py: Python<'_>, lane: Any<'_, '_>) -> PyResult<Self> {
        let Ok(lane) = lane.extract::<i64>() else {
            return Err(PyTypeError::new_err("lanes have constant numbers"));
        };
        let lanes = i64::from(self.lanes(py)?);
        let at = if lane < 0 { lane + lanes } else { lane };

        self.alone(py, |t, v| {
            let ty = t.ty(v);
            if !ty.is_vector() {
                return Fault::ty(format!(
                    "{} has no lanes to index: use sum, reshape, permute or yl.select",
                    t.shape_text(ty)
                ));
            }
            if at < 0 || at >= lanes {
                let e = PyIndexError::new_err(format!("no lane {lane} among {lanes}"));
                return Err(Fault::Raised(e));
            }

            let inst = Inst::new(Op::Extract, Ty::scalar(ty.elem()), &[v]).with_imm(at as u32);
            let v = t.b.push(inst);

            Ok(t.wrap(v, self.dtype))
        })
    }

    fn __add__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.arith(py, Arith::Add, other)
    }

    fn __radd__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.swapped(py, Arith::Add, other)
    }

    fn __sub__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.arith(py, Arith::Sub, other)
    }

    fn __rsub__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.swapped(py, Arith::Sub, other)
    }

    fn __mul__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.arith(py, Arith::Mul, other)
    }

    fn __rmul__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.swapped(py, Arith::Mul, other)
    }

    fn __truediv__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.arith(py, Arith::Div, other)
    }

    fn __rtruediv__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.swapped(py, Arith::Div, other)
    }

    fn __floordiv__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.floor_div(a, b, false))
    }

    fn __rfloordiv__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.floor_div(b, a, false))
    }

    fn __mod__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.floor_div(a, b, true))
    }

    fn __rmod__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.floor_div(b, a, true))
    }

    fn __pow__(
        &self,
        py: Python<'_>,
        other: Any<'_, '_>,
        _modulo: Option<Any<'_, '_>>,
    ) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.power(a, b))
    }

    fn __rpow__(
        &self,
        py: Python<'_>,
        other: Any<'_, '_>,
        _modulo: Option<Any<'_, '_>>,
    ) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.power(b, a))
    }

    fn __and__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.arith(py, Arith::And, other)
    }

    fn __rand__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.swapped(py, Arith::And, other)
    }

    fn __or__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.arith(py, Arith::Or, other)
    }

    fn __ror__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.swapped(py, Arith::Or, other)
    }

    fn __xor__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.arith(py, Arith::Xor, other)
    }

    fn __rxor__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.swapped(py, Arith::Xor, other)
    }

    fn __lshift__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.shift(a, b, true))
    }

    fn __rlshift__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.shift(b, a, true))
    }

    fn __rshift__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.shift(a, b, false))
    }

    fn __rrshift__(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
        self.on(py, other, |t, a, b| t.shift(b, a, false))
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |t, v| t.negate(Operand::Traced(v, self.dtype)))
    }

    fn __pos__(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |t, v| Ok(t.wrap(v, self.dtype)))
    }

    fn __abs__(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |t, v| t.abs(Operand::Traced(v, self.dtype)))
    }

    fn __invert__(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |t, v| {
            if self.dtype.is_float() {
                return Fault::ty("~ works on integers, not on floats");
            }

            let ones = t.b.bits(t.ty(v), u64::MAX);
            let v = t.b.binary(Op::Xor, v, ones);

            Ok(t.wrap(v, self.dtype))
        })
    }

    fn __richcmp__(&self, py: Python<'_>, other: Any<'_, '_>, op: CompareOp) -> PyResult<Self> {
        match op {
            CompareOp::Eq => self.arith(py, Arith::Eq, other),
            CompareOp::Ne => self.arith(py, Arith::Ne, other),
            CompareOp::Lt => self.arith(py, Arith::Lt, other),
            CompareOp::Le => self.arith(py, Arith::Le, other),
            CompareOp::Gt => self.swapped(py, Arith::Lt, other),
            CompareOp::Ge => self.swapped(py, Arith::Le, other),
        }
    }

    /// Fails, which tells the compiler to look at the control flow of the kernel.
    fn __bool__(&self) -> PyResult<bool> {
        Err(Untraceable::new_err(
            "a traced value has no truth value while Python runs. In the kernel itself, and \
             in helpers with @yl.func, `if`, `while`, `and`, `or` and `not` work on scalars, \
             unless they contain `return`, `break` or `continue`. Elsewhere use yl.select, \
             and &, | and ~",
        ))
    }

    fn __index__(&self) -> PyResult<i64> {
        Err(PyTypeError::new_err(
            "a traced value is not known while the kernel is compiled: shapes, `range` and \
             the like need constants. For loops there is yl.loop",
        ))
    }

    /// Makes operators of NumPy leave the work to this class.
    #[classattr]
    fn __array_ufunc__() -> Option<bool> {
        None
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let name = self.dtype.name();
        let shape = trace::with(py, |t| {
            t.check_scope(self.scope)?;
            Ok(t.shape_text(t.ty(self.val)))
        });

        match shape {
            Ok(shape) => format!("<{shape} of {name}>"),
            Err(_) => format!("<{name} of another kernel>"),
        }
    }
}
