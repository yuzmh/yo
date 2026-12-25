//! Element types and numbers as Python has them.

use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyFloat, PyInt, PyType},
};
use yo::Num;

use crate::{array::Array, lang::apply, val::Value};

/// The type of an element, such as `yl.f32`.
///
/// Calling it converts a value: `yl.f32(x)`.
#[pyclass(frozen, eq, hash, module = "yothon.lang", from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DType(pub yo::DType);

impl From<yo::DType> for DType {
    fn from(t: yo::DType) -> Self {
        Self(t)
    }
}

impl DType {
    pub const I32: Self = Self(yo::DType::I32);
    pub const F32: Self = Self(yo::DType::F32);
}

#[pymethods]
impl DType {
    /// Returns the type with a name.
    #[new]
    fn py_new(name: &str) -> PyResult<Self> {
        yo::DType::named(name).map(Self).ok_or_else(|| {
            let names = yo::DType::ALL.map(|(name, _)| name).join(", ");
            PyValueError::new_err(format!("no type `{name}`: there are {names}"))
        })
    }

    /// Converts a value to this type, as `yl.cast` does.
    fn __call__(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Value> {
        apply(py, [x], |t, [x]| t.cast(x, self.0)).map(Value)
    }

    /// The name.
    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }

    /// The width. Elements of less than 8 bits are packed in memory.
    #[getter]
    fn bits(&self) -> u32 {
        self.0.bits()
    }

    /// Whether numbers may be negative.
    #[getter]
    fn signed(&self) -> bool {
        self.0.signed
    }

    /// The least integer, or the least finite number.
    #[getter]
    fn min<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(py, self.0.range().0)
    }

    /// The greatest integer, or the greatest finite number.
    #[getter]
    fn max<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(py, self.0.range().1)
    }

    fn __repr__(&self) -> String {
        format!("yl.{}", self.0)
    }

    /// Lets `pickle` and `copy` find the type again.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyType>, (&'static str,)) {
        (slf.get_type(), (slf.get().name(),))
    }
}

/// Reads a number of Python. Returns `None` for other objects.
pub fn number(obj: &Bound<'_, PyAny>) -> PyResult<Option<Num>> {
    // An array with one element converts to a number, but only if it is asked to.
    if obj.is_instance_of::<Array>() {
        return Ok(None);
    }

    if let Ok(v) = obj.cast::<PyBool>() {
        return Ok(Some(Num::Bool(v.is_true())));
    }

    if let Ok(v) = obj.cast::<PyFloat>() {
        return Ok(Some(Num::Real(v.value())));
    }

    // NumPy and others have integers and floats of their own.
    if obj.is_instance_of::<PyInt>() || obj.hasattr("__index__")? {
        if let Ok(v) = obj.extract::<i64>() {
            return Ok(Some(Num::Int(i128::from(v))));
        }

        return match obj.extract::<u64>() {
            Ok(v) => Ok(Some(Num::Int(i128::from(v)))),
            Err(e) if e.is_instance_of::<PyOverflowError>(obj.py()) => Err(
                PyOverflowError::new_err(format!("{obj} has more than 64 bits")),
            ),
            Err(e) => Err(e),
        };
    }
    if obj.hasattr("__float__")? {
        return Ok(Some(Num::Real(obj.extract()?)));
    }

    Ok(None)
}

/// Reads a number, or fails for other objects.
pub fn expect(obj: &Bound<'_, PyAny>) -> PyResult<Num> {
    number(obj)?.ok_or_else(|| {
        let kind = obj.get_type();
        PyTypeError::new_err(format!("{kind} is no number"))
    })
}

/// Returns a number as an object of Python.
pub fn object(py: Python<'_>, num: Num) -> PyResult<Bound<'_, PyAny>> {
    Ok(match num {
        Num::Bool(v) => PyBool::new(py, v).to_owned().into_any(),
        Num::Int(v) => v.into_pyobject(py)?.into_any(),
        Num::Real(v) => PyFloat::new(py, v).into_any(),
    })
}
