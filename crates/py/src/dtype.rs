//! Element types and numbers as Python has them.

use std::ops::Deref;

use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyFloat, PyInt, PyType},
};
use yo_lang::literal;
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
        literal(self.0, num.into())
    }

    /// Returns the number with the given bits.
    pub fn number(self, bits: u64) -> Num {
        self.0.decode(bits).into()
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
    fn min(&self) -> Num {
        match self.max() {
            Num::Real(v) => Num::Real(-v),
            _ => Num::Int(self.limits().0),
        }
    }

    /// The greatest integer, or the greatest finite number.
    #[getter]
    fn max(&self) -> Num {
        match self.elem {
            Scalar::F16 => Num::Real(65504.0),
            Scalar::BF16 => self.number(0x7F7F),
            Scalar::F32 => Num::Real(f64::from(f32::MAX)),
            Scalar::F64 => Num::Real(f64::MAX),
            _ => Num::Int(self.limits().1),
        }
    }

    fn __repr__(&self) -> String {
        format!("yl.{}", self.name())
    }

    /// Lets `pickle` and `copy` find the type again.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyType>, (&'static str,)) {
        (slf.get_type(), (slf.get().name(),))
    }
}

/// A number of Python, which takes the type that its surroundings need.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Num {
    Bool(bool),
    Int(i128),
    Real(f64),
}

impl From<Num> for yo::Num {
    fn from(n: Num) -> Self {
        match n {
            Num::Bool(v) => Self::Bool(v),
            Num::Int(v) => Self::Int(v),
            Num::Real(v) => Self::Real(v),
        }
    }
}

impl From<yo::Num> for Num {
    fn from(n: yo::Num) -> Self {
        match n {
            yo::Num::Bool(v) => Self::Bool(v),
            yo::Num::Int(v) => Self::Int(v),
            yo::Num::Real(v) => Self::Real(v),
        }
    }
}

impl Num {
    /// Reads a number. Returns `None` for other objects.
    pub fn read(obj: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        // An array with one element converts to a number, but only if it is asked to.
        if obj.is_instance_of::<Array>() {
            return Ok(None);
        }

        if let Ok(v) = obj.cast::<PyBool>() {
            return Ok(Some(Self::Bool(v.is_true())));
        }

        if obj.is_instance_of::<PyInt>() {
            if let Ok(v) = obj.extract::<i64>() {
                return Ok(Some(Self::Int(i128::from(v))));
            }

            let wide = obj.extract::<u64>();
            return match wide {
                Ok(v) => Ok(Some(Self::Int(i128::from(v)))),
                Err(_) => Err(PyOverflowError::new_err(format!(
                    "{obj} has more than 64 bits"
                ))),
            };
        }

        if let Ok(v) = obj.cast::<PyFloat>() {
            return Ok(Some(Self::Real(v.value())));
        }

        // Scalars of NumPy and the like.
        if obj.hasattr("__index__")? {
            return Self::read(&obj.call_method0("__index__")?);
        }
        if obj.hasattr("__float__")? {
            return Ok(Some(Self::Real(obj.extract()?)));
        }

        Ok(None)
    }

    /// Reads a number, or fails for other objects.
    pub fn expect(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::read(obj)?.ok_or_else(|| {
            let kind = obj.get_type();
            PyTypeError::new_err(format!("{kind} is no number"))
        })
    }

    /// Returns the type that the number has if nothing else decides.
    pub fn dtype(self) -> DType {
        DType(yo::Num::from(self).dtype())
    }
}

impl<'py> IntoPyObject<'py> for Num {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        Ok(match self {
            Self::Bool(v) => PyBool::new(py, v).to_owned().into_any(),
            Self::Int(v) => match i64::try_from(v) {
                Ok(v) => v.into_pyobject(py)?.into_any(),
                Err(_) => (v as u64).into_pyobject(py)?.into_any(),
            },
            Self::Real(v) => PyFloat::new(py, v).into_any(),
        })
    }
}
