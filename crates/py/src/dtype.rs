//! Element types and numbers as Python has them.

use std::ops::Deref;

use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyFloat, PyInt, PyType},
};
use yo::Num;
use yo_yl::Scalar;

use crate::{array::Array, lang::apply, val::Value};

/// The type of an element, such as `yl.f32`.
///
/// Calling it converts a value: `yl.f32(x)`.
#[pyclass(frozen, eq, hash, module = "yothon.lang", from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DType(yo::DType);

impl From<yo::DType> for DType {
    fn from(t: yo::DType) -> Self {
        Self(t)
    }
}

impl Deref for DType {
    type Target = yo::DType;

    fn deref(&self) -> &yo::DType {
        &self.0
    }
}

impl DType {
    pub const U1: Self = Self(yo::DType::U1);
    pub const I32: Self = Self(yo::DType::I32);
    pub const F32: Self = Self(yo::DType::F32);

    /// Returns the type as the crate `yo` has it.
    pub fn core(self) -> yo::DType {
        self.0
    }

    /// Returns the type with a name.
    pub fn named(name: &str) -> Option<Self> {
        yo::DType::named(name).map(Self)
    }

    /// Returns the bits of a number, or why the type has no such number. A float
    /// takes the nearest value.
    pub fn bits(self, num: Num) -> Result<u64, String> {
        self.0.encode(num)
    }

    /// Returns the greatest number, which is finite.
    fn most(self) -> Num {
        match self.elem {
            Scalar::F16 => Num::Real(65504.0),
            Scalar::BF16 => self.number(0x7F7F),
            Scalar::F32 => Num::Real(f64::from(f32::MAX)),
            Scalar::F64 => Num::Real(f64::MAX),
            _ => Num::Int(self.limits().1),
        }
    }

    /// Returns the number with the given bits.
    pub fn number(self, bits: u64) -> Num {
        self.0.decode(bits)
    }
}

#[pymethods]
impl DType {
    /// Returns the type with a name.
    #[new]
    fn py_new(name: &str) -> PyResult<Self> {
        Self::named(name).ok_or_else(|| {
            let names = yo::DType::ALL.map(|(name, _)| name).join(", ");
            PyValueError::new_err(format!("no type `{name}`: there are {names}"))
        })
    }

    /// Converts a value to this type, as `yl.cast` does.
    fn __call__(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Value> {
        apply(py, [x], |t, [x]| t.cast(x, self.0)).map(Value)
    }

    /// The name.
    #[getter(name)]
    fn py_name(&self) -> &'static str {
        self.name()
    }

    /// The width. Elements of less than 8 bits are packed in memory.
    #[getter(bits)]
    fn width(&self) -> u32 {
        self.elem.bits()
    }

    /// Whether numbers may be negative.
    #[getter(signed)]
    fn is_signed(&self) -> bool {
        self.signed
    }

    /// The least integer, or the least finite number.
    #[getter]
    fn min<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let least = match self.most() {
            Num::Real(v) => Num::Real(-v),
            _ => Num::Int(self.limits().0),
        };

        object(py, least)
    }

    /// The greatest integer, or the greatest finite number.
    #[getter]
    fn max<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        object(py, self.most())
    }

    fn __repr__(&self) -> String {
        format!("yl.{}", self.name())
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

    if obj.is_instance_of::<PyInt>() {
        if let Ok(v) = obj.extract::<i64>() {
            return Ok(Some(Num::Int(i128::from(v))));
        }

        return match obj.extract::<u64>() {
            Ok(v) => Ok(Some(Num::Int(i128::from(v)))),
            Err(_) => Err(PyOverflowError::new_err(format!(
                "{obj} has more than 64 bits"
            ))),
        };
    }

    if let Ok(v) = obj.cast::<PyFloat>() {
        return Ok(Some(Num::Real(v.value())));
    }

    // Scalars of NumPy and the like.
    if obj.hasattr("__index__")? {
        return number(&obj.call_method0("__index__")?);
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
