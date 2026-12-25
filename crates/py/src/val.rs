//! Traced values, which behave like numbers of Python.
//!
//! The code that `pymethods` makes for operators of a macro calls its unsafe functions
//! without a block, which only this file can permit.
#![allow(unsafe_op_in_unsafe_fn)]

use pyo3::{
    conversion::FromPyObjectOwned,
    exceptions::{PyIndexError, PyTypeError},
    prelude::*,
    pyclass::CompareOp,
    types::PyTuple,
};
use yo_lang::{Arith, Operand, Trace};

use crate::{
    dtype::DType,
    trace::{self, operand},
};

/// A value that a kernel computes: a scalar, a vector or a tile.
///
/// Arithmetic on it adds instructions to the kernel that is being compiled.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Value(pub yo_lang::Value);

type Any<'a, 'py> = &'a Bound<'py, PyAny>;

impl Value {
    /// Calls `f` with the kernel under construction and this value.
    fn ask<T>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&Trace, yo_lang::Value) -> yo_lang::Res<T>,
    ) -> PyResult<T> {
        trace::with(py, |t| {
            t.check(self.0)?;
            Ok(f(t, self.0)?)
        })
    }

    /// Appends an operation on this value alone.
    fn alone(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&Trace, yo_lang::Value) -> yo_lang::Res<yo_lang::Value>,
    ) -> PyResult<Self> {
        self.ask(py, f).map(Self)
    }

    /// Appends an operation on this value and another operand.
    fn on(
        &self,
        py: Python<'_>,
        other: Any<'_, '_>,
        f: impl FnOnce(&Trace, Operand, Operand) -> yo_lang::Res<yo_lang::Value>,
    ) -> PyResult<Self> {
        trace::with(py, |t| {
            t.check(self.0)?;
            let other = operand(t, other)?;

            Ok(Self(f(t, self.0.into(), other)?))
        })
    }

    fn reduce(
        &self,
        py: Python<'_>,
        op: Arith,
        axis: Option<Axes>,
        keepdims: bool,
    ) -> PyResult<Self> {
        self.alone(py, |t, v| t.reduce(v, op, list(&axis), keepdims))
    }
}

/// One axis, or several.
#[derive(FromPyObject)]
pub enum Axes {
    One(i64),
    Many(Vec<i64>),
}

/// Returns the axes, or nothing for all.
pub fn list(axes: &Option<Axes>) -> Option<&[i64]> {
    axes.as_ref().map(|axes| match axes {
        Axes::One(k) => std::slice::from_ref(k),
        Axes::Many(list) => list,
    })
}

/// Reads a shape or an order, given as several numbers or as one tuple or list.
pub fn several<'py, T: FromPyObjectOwned<'py>>(args: &Bound<'py, PyTuple>) -> PyResult<Vec<T>> {
    if args.len() == 1
        && let Ok(list) = args.get_item(0)?.extract()
    {
        return Ok(list);
    }

    args.extract()
}

/// Fails for the third argument of `pow`.
pub fn check_modulo(modulo: Option<Any<'_, '_>>) -> PyResult<()> {
    match modulo {
        Some(_) => Err(PyTypeError::new_err("there are no powers with a modulo")),
        None => Ok(()),
    }
}

/// Defines operators in both orders.
macro_rules! operators {
    ($($name:ident $swapped:ident $op:ident;)*) => {
        #[pymethods]
        impl Value {
            $(fn $name(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
                self.on(py, other, |t, a, b| t.$op(a, b))
            }

            fn $swapped(&self, py: Python<'_>, other: Any<'_, '_>) -> PyResult<Self> {
                self.on(py, other, |t, a, b| t.$op(b, a))
            })*
        }
    };
}

operators! {
    __add__ __radd__ add;
    __sub__ __rsub__ sub;
    __mul__ __rmul__ mul;
    __truediv__ __rtruediv__ div;
    __floordiv__ __rfloordiv__ floor_div;
    __mod__ __rmod__ modulo;
    __and__ __rand__ and;
    __or__ __ror__ or;
    __xor__ __rxor__ xor;
    __lshift__ __rlshift__ shl;
    __rshift__ __rrshift__ shr;
}

#[pymethods]
impl Value {
    /// The element type.
    #[getter]
    fn dtype(&self) -> DType {
        self.0.dtype.into()
    }

    /// The extents of a tile. Scalars and vectors have none.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.ask(py, Trace::dims)?)
    }

    /// The number of lanes of a vector, and 1 for others.
    #[getter]
    fn lanes(&self, py: Python<'_>) -> PyResult<u32> {
        self.ask(py, Trace::lanes)
    }

    /// The tile with its dimensions in the opposite order.
    #[getter(T)]
    fn transposed(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |t, v| t.transpose(v))
    }

    /// Converts the elements. See `yl.cast`.
    fn astype(&self, py: Python<'_>, dtype: DType) -> PyResult<Self> {
        self.alone(py, |t, v| t.cast(v, dtype.0))
    }

    /// The same elements in another shape. One extent may be -1.
    #[pyo3(signature = (*shape))]
    fn reshape(&self, py: Python<'_>, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let dims = several(shape)?;

        self.alone(py, |t, v| t.reshape(v, &dims))
    }

    /// Exchanges the dimensions. Each number names the old axis that goes there.
    #[pyo3(signature = (*axes))]
    fn permute(&self, py: Python<'_>, axes: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let axes = several(axes)?;

        self.alone(py, |t, v| t.permute(v, &axes))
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
        self.alone(py, |t, v| t.any(v, list(&axis), keepdims))
    }

    /// Whether all elements are true.
    #[pyo3(signature = (axis=None, keepdims=false))]
    fn all(&self, py: Python<'_>, axis: Option<Axes>, keepdims: bool) -> PyResult<Self> {
        self.alone(py, |t, v| t.all(v, list(&axis), keepdims))
    }

    /// One lane of a vector.
    fn __getitem__(&self, py: Python<'_>, lane: Any<'_, '_>) -> PyResult<Self> {
        let Ok(lane) = lane.extract::<i64>() else {
            return Err(PyTypeError::new_err("lanes have constant numbers"));
        };

        // Python ends the iteration over a vector with this error.
        let lanes = i64::from(self.lanes(py)?);
        if lanes > 1 && !(-lanes..lanes).contains(&lane) {
            return Err(PyIndexError::new_err(format!(
                "no lane {lane} among {lanes}"
            )));
        }

        self.alone(py, |t, v| t.lane(v, lane))
    }

    fn __pow__(
        &self,
        py: Python<'_>,
        other: Any<'_, '_>,
        modulo: Option<Any<'_, '_>>,
    ) -> PyResult<Self> {
        check_modulo(modulo)?;

        self.on(py, other, |t, a, b| t.pow(a, b))
    }

    fn __rpow__(
        &self,
        py: Python<'_>,
        other: Any<'_, '_>,
        modulo: Option<Any<'_, '_>>,
    ) -> PyResult<Self> {
        check_modulo(modulo)?;

        self.on(py, other, |t, a, b| t.pow(b, a))
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |t, v| t.neg(v))
    }

    fn __pos__(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |_, v| Ok(v))
    }

    fn __abs__(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |t, v| t.abs(v))
    }

    fn __invert__(&self, py: Python<'_>) -> PyResult<Self> {
        self.alone(py, |t, v| t.not(v))
    }

    fn __richcmp__(&self, py: Python<'_>, other: Any<'_, '_>, op: CompareOp) -> PyResult<Self> {
        self.on(py, other, |t, a, b| match op {
            CompareOp::Eq => t.eq(a, b),
            CompareOp::Ne => t.ne(a, b),
            CompareOp::Lt => t.lt(a, b),
            CompareOp::Le => t.le(a, b),
            CompareOp::Gt => t.gt(a, b),
            CompareOp::Ge => t.ge(a, b),
        })
    }

    /// Fails, which tells the compiler to look at the control flow of the kernel.
    fn __bool__(&self) -> PyResult<bool> {
        Err(trace::untraceable(
            "a traced value has no truth value while Python runs. In the kernel itself, and \
             in helpers with @yl.func, `if`, `while`, `and`, `or` and `not` work on scalars, \
             unless they contain `return`, `break`, `continue` or `del`, or a `while` has `:=` in \
             its condition. Elsewhere use yl.select, and &, | and ~",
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
        let name = self.0.dtype;

        match self.ask(py, Trace::text) {
            Ok(shape) => format!("<{shape} of {name}>"),
            Err(_) => format!("<{name} of another kernel>"),
        }
    }
}
