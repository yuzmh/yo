//! What annotations say about the parameters of a kernel.
//!
//! [`read`] finds the parameters of a function, and the type parameters that they use.

use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyString, PyTuple},
};

use crate::{
    dtype::{DType, Num},
    elem::{self, Elem},
    generic::{Generics, signature},
};

/// The alignment that a variant may rely on if all arrays have it.
pub const ALIGN: u64 = 64;

/// What a launch gives for a parameter. `V` is a type variable, as in [`Elem`].
pub enum Kind<V> {
    /// An array.
    Ptr {
        elem: Elem<V>,
        noalias: bool,
        align: u32,
    },
    /// A number, or one for each lane of a vector.
    Scalar { elem: Elem<V>, range: Range },
    /// An object that is known while the kernel is compiled.
    Const,
}

/// The least and the greatest integer that a launch may give.
#[derive(Clone, Copy, Default)]
pub struct Range {
    min: Option<i64>,
    max: Option<i64>,
}

impl Range {
    /// Fails if a type has no such numbers.
    fn check(self, dtype: DType) -> Result<(), String> {
        if self.min.is_none() && self.max.is_none() {
            return Ok(());
        }
        if dtype.is_float() {
            return Err(format!(
                "only integers have min and max, not {}",
                dtype.name()
            ));
        }

        let (least, greatest) = dtype.limits();
        let low = self.min.map_or(least, i128::from);
        let high = self.max.map_or(greatest, i128::from);

        if low > high || low < least || high > greatest {
            return Err(format!(
                "{low} to {high} is no range of {}, which has {least} to {greatest}",
                dtype.name()
            ));
        }

        Ok(())
    }

    /// Returns why a number is not in the range, if so.
    pub fn refuse(self, dtype: DType, num: Num) -> Option<String> {
        if self.min.is_none() && self.max.is_none() {
            return None;
        }
        if let Err(text) = self.check(dtype) {
            return Some(text);
        }

        let Num::Int(v) = num else {
            return None;
        };
        let low = self.min.map_or(i128::MIN, i128::from);
        let high = self.max.map_or(i128::MAX, i128::from);
        if (low..=high).contains(&v) {
            return None;
        }

        Some(match (self.min, self.max) {
            (Some(min), Some(max)) => format!("{v} is not from {min} to {max}"),
            (Some(min), None) => format!("{v} is less than {min}"),
            _ => format!("{v} is greater than {high}"),
        })
    }

    /// Returns the range for the compiler, which knows only those with a sign.
    pub fn bounds(self, dtype: DType) -> Option<(i64, i64)> {
        if dtype.is_float() || self.min.is_none() && self.max.is_none() {
            return None;
        }

        let (least, greatest) = dtype.limits();
        let most = (1i128 << (dtype.elem.bits() - 1)) - 1;
        let low = self.min.map_or(least, i128::from);
        let high = self.max.map_or(greatest, i128::from);

        (high <= most).then_some((low as i64, high as i64))
    }
}

/// What the annotation of a parameter says. `yl.ptr`, `yl.scalar` and `yl.const` make
/// one.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Contract(pub Kind<Py<PyAny>>);

#[pymethods]
impl Contract {
    fn __repr__(&self) -> String {
        match &self.0 {
            Kind::Ptr { elem, .. } => format!("yl.ptr({elem})"),
            Kind::Scalar { elem, .. } => format!("yl.scalar({elem})"),
            Kind::Const => "yl.const".into(),
        }
    }
}

/// The parameter is an array on the device.
///
/// It accepts arrays of the given types and groups of types, or of every type without
/// any, and the kernel is compiled for each. A type variable, as in `yl.ptr(T)`, stands
/// for one type that all parameters with it share. With `yl.Vec(T, 4)`, the last axis of
/// the array has 4 elements, and an index leads to a vector of them.
///
/// `noalias=True` states that the kernel writes no memory that this and another
/// parameter share, and `align=64` that the first element is aligned to so many bytes.
/// Launches check both.
#[pyfunction]
#[pyo3(signature = (*dtypes, noalias=false, align=1))]
pub fn ptr(dtypes: &Bound<'_, PyTuple>, noalias: bool, align: u32) -> PyResult<Contract> {
    if !align.is_power_of_two() || u64::from(align) > ALIGN {
        return Err(PyValueError::new_err(format!(
            "arrays are aligned to 1, 2, 4, ... or {ALIGN} bytes, not {align}"
        )));
    }

    Ok(Contract(Kind::Ptr {
        elem: Elem::read(dtypes)?,
        noalias,
        align,
    }))
}

/// The parameter is a number that each launch gives, as with the type alone. The type
/// may be a type variable or `yl.Vec`.
///
/// Launches check that an integer is not below `min` and not above `max`, on which
/// the compiler relies.
#[pyfunction]
#[pyo3(signature = (dtype, min=None, max=None))]
pub fn scalar(dtype: &Bound<'_, PyAny>, min: Option<i64>, max: Option<i64>) -> PyResult<Contract> {
    let elem = Elem::read(&PyTuple::new(dtype.py(), [dtype])?)?;
    let range = Range { min, max };

    match &elem.dtypes[..] {
        &[one] => range.check(one).map_err(|text| {
            if one.is_float() {
                PyTypeError::new_err(text)
            } else {
                PyValueError::new_err(text)
            }
        })?,

        [] => {}

        _ => {
            return Err(PyTypeError::new_err(
                "a number has one type: write a type parameter, as in def f[T: yl.Float](a: T)",
            ));
        }
    }

    Ok(Contract(Kind::Scalar { elem, range }))
}

/// One parameter of a kernel.
pub struct Param {
    pub name: String,
    /// The name as Python has it, which keywords are compared with.
    pub key: Py<PyString>,
    pub kind: Kind<usize>,
    pub default: Option<Py<PyAny>>,
}

impl Param {
    /// Returns the elements of an array or number.
    pub fn elem(&self) -> Option<&Elem<usize>> {
        match &self.kind {
            Kind::Ptr { elem, .. } | Kind::Scalar { elem, .. } => Some(elem),
            Kind::Const => None,
        }
    }
}

/// Returns the parameters and the type parameters of a function. `title` tells the
/// kernel in errors.
pub fn read(func: &Bound<'_, PyAny>, title: &str) -> PyResult<(Vec<Param>, Generics)> {
    let py = func.py();
    let empty = py
        .import("inspect")?
        .getattr("Parameter")?
        .getattr("empty")?;

    let mut generics = Generics::default();
    let signature = signature(func, &mut generics)?;
    let mut params = Vec::new();

    for p in signature
        .getattr("parameters")?
        .call_method0("values")?
        .try_iter()?
    {
        let p = p?;
        let key = p.getattr("name")?.cast_into::<PyString>()?;
        let name: String = key.extract()?;
        let kind: String = p.getattr("kind")?.getattr("name")?.extract()?;
        let note = p.getattr("annotation")?;
        let default = p.getattr("default")?;

        let elem = elem::note(&note)?.map(|e| e.place(py, &mut generics));
        let contract = note.cast::<Contract>().ok().map(|c| &c.get().0);

        let kind = match (contract, elem.transpose()?) {
            _ if kind.starts_with("VAR") || kind == "POSITIONAL_ONLY" => None,
            (Some(Kind::Const), _) => Some(Kind::Const),

            (Some(&Kind::Ptr { noalias, align, .. }), Some(elem)) => Some(Kind::Ptr {
                elem,
                noalias,
                align,
            }),

            (Some(&Kind::Scalar { range, .. }), Some(elem)) => Some(Kind::Scalar { elem, range }),

            (None, Some(elem)) => Some(Kind::Scalar {
                elem,
                range: Range::default(),
            }),

            _ => None,
        };
        let Some(kind) = kind else {
            return Err(PyTypeError::new_err(format!(
                "{title}: the parameter `{name}` needs an annotation: \
                 yl.ptr(...), a type such as yl.i32, yl.scalar(...) or yl.const"
            )));
        };

        params.push(Param {
            name,
            key: key.unbind(),
            kind,
            default: (!default.is(&empty)).then(|| default.unbind()),
        });
    }

    Ok((params, generics))
}

/// Returns the names of types for an error.
pub fn list(dtypes: &[DType]) -> String {
    let names: Vec<&str> = dtypes.iter().map(|d| d.name()).collect();

    names.join(" or ")
}
