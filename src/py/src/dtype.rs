//! Element types with a sign, and numbers of Python.
//!
//! Yolang has integers without a sign. The sign lives in [`DType`], and chooses the
//! operations.

use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyFloat, PyInt, PyType},
};
use yo_yl::{Op, Scalar, eval};

use crate::{trace, val::Value};

/// The type of an element, such as `yl.f32`.
///
/// Calling it converts a value: `yl.f32(x)`.
#[pyclass(frozen, eq, hash, module = "yo.lang", from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DType {
    pub elem: Scalar,
    pub signed: bool,
}

impl DType {
    pub const U1: Self = Self::unsigned(Scalar::BOOL);
    pub const I32: Self = Self::signed(Scalar::I32);
    pub const I64: Self = Self::signed(Scalar::I64);
    pub const F32: Self = Self::signed(Scalar::F32);

    /// Every type with its name.
    pub const ALL: [(&'static str, Self); 15] = [
        ("u1", Self::U1),
        ("u2", Self::unsigned(Scalar::int(2))),
        ("u4", Self::unsigned(Scalar::int(4))),
        ("u8", Self::unsigned(Scalar::I8)),
        ("u16", Self::unsigned(Scalar::I16)),
        ("u32", Self::unsigned(Scalar::I32)),
        ("u64", Self::unsigned(Scalar::I64)),
        ("i8", Self::signed(Scalar::I8)),
        ("i16", Self::signed(Scalar::I16)),
        ("i32", Self::I32),
        ("i64", Self::I64),
        ("f16", Self::signed(Scalar::F16)),
        ("bf16", Self::signed(Scalar::BF16)),
        ("f32", Self::F32),
        ("f64", Self::signed(Scalar::F64)),
    ];

    const fn unsigned(elem: Scalar) -> Self {
        Self {
            elem,
            signed: false,
        }
    }

    const fn signed(elem: Scalar) -> Self {
        Self { elem, signed: true }
    }

    pub fn name(self) -> &'static str {
        let known = Self::ALL.iter().find(|(_, t)| *t == self);

        known.expect("every type has a name").0
    }

    /// Returns the type with a name.
    pub fn named(name: &str) -> Option<Self> {
        let known = Self::ALL.iter().find(|(n, _)| *n == name);

        known.map(|&(_, dtype)| dtype)
    }

    pub fn is_float(self) -> bool {
        self.elem.is_float()
    }

    /// Returns the least and the greatest integer.
    pub fn limits(self) -> (i128, i128) {
        let bits = self.elem.bits();

        if self.signed {
            (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
        } else {
            (0, (1 << bits) - 1)
        }
    }

    /// Returns whether this type has all values of another, so that a conversion
    /// loses nothing.
    pub fn holds(self, other: Self) -> bool {
        let digits = |t: Scalar| match t {
            Scalar::F16 => 11,
            Scalar::BF16 => 8,
            Scalar::F32 => 24,
            _ => 53,
        };
        let bits = other.elem.bits();

        match (self.is_float(), other.is_float()) {
            (true, true) => {
                self == other || self.elem.bits() > bits && digits(self.elem) > digits(other.elem)
            }
            (true, false) => bits - u32::from(other.signed) <= digits(self.elem),
            (false, true) => false,

            (false, false) => {
                let (min, max) = self.limits();
                let (low, high) = other.limits();

                min <= low && high <= max
            }
        }
    }

    /// Returns the type that both convert to without loss.
    pub fn join(self, other: Self) -> Option<Self> {
        if self.holds(other) {
            Some(self)
        } else {
            other.holds(self).then_some(other)
        }
    }

    /// Returns the bits of a number, or why the type has no such number. A float
    /// takes the nearest value.
    pub fn bits(self, num: Num) -> Result<u64, String> {
        if self.is_float() {
            let real = match num {
                Num::Bool(v) => f64::from(u8::from(v)),
                Num::Int(v) => v as f64,
                Num::Real(v) => v,
            };
            let bits = eval(Op::FCast, Scalar::F64, self.elem, &[real.to_bits()]);

            return Ok(bits.expect("every number rounds"));
        }

        let int = match num {
            Num::Bool(v) => i128::from(v),
            Num::Int(v) => v,
            Num::Real(v) => {
                return Err(format!(
                    "{v:?} is no integer: convert it, or the other side with yl.f32(...)"
                ));
            }
        };

        let (min, max) = self.limits();
        if int < min || int > max {
            return Err(format!(
                "{int} does not fit into {}, which has {min} to {max}",
                self.name()
            ));
        }

        Ok(int as u64 & self.elem.mask())
    }

    /// Returns the number with the given bits.
    pub fn number(self, bits: u64) -> Num {
        if self.is_float() {
            let wide = eval(Op::FCast, self.elem, Scalar::F64, &[bits]);

            return Num::Real(f64::from_bits(wide.expect("every number widens")));
        }
        if self == Self::U1 {
            return Num::Bool(bits & 1 == 1);
        }
        if !self.signed {
            return Num::Int(i128::from(bits));
        }

        let shift = 64 - self.elem.bits();

        Num::Int(i128::from((bits as i64) << shift >> shift))
    }
}

#[pymethods]
impl DType {
    /// Returns the type with a name.
    #[new]
    fn py_new(name: &str) -> PyResult<Self> {
        Self::named(name).ok_or_else(|| {
            let names = Self::ALL.map(|(name, _)| name).join(", ");
            PyValueError::new_err(format!("no type `{name}`: there are {names}"))
        })
    }

    /// Converts a value to this type, as `yl.cast` does.
    fn __call__(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Value> {
        trace::with(py, |t| {
            let x = t.operand(x)?;
            t.cast(x, *self)
        })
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

impl Num {
    /// Reads a number. Returns `None` for other objects.
    pub fn read(obj: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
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
        match self {
            Self::Bool(_) => DType::U1,
            Self::Int(_) => DType::I32,
            Self::Real(_) => DType::F32,
        }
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
