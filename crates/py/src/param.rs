//! What annotations say about the parameters of a kernel.
//!
//! [`read`] finds the parameters of a function, and the type parameters that they use.

use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyString, PyTuple},
};
use yo_lang::{Generics, Kind, Param, Range};

use crate::{
    elem::{note, read as read_elem, text},
    generic::{Vars, signature},
    trace::raise,
};

/// What the annotation of a parameter says. `yl.ptr`, `yl.scalar` and `yl.const` make
/// one.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Contract(pub Kind<Py<PyAny>>);

#[pymethods]
impl Contract {
    fn __repr__(&self) -> String {
        match &self.0 {
            Kind::Ptr { elem, .. } => format!("yl.ptr({})", text(elem)),
            Kind::Scalar { elem, .. } => format!("yl.scalar({})", text(elem)),
            Kind::Const => "yl.const".into(),
        }
    }
}

impl Contract {
    fn new(kind: Kind<Py<PyAny>>) -> PyResult<Self> {
        kind.check().map_err(raise)?;

        Ok(Self(kind))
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
    Contract::new(Kind::Ptr {
        elem: read_elem(dtypes)?,
        noalias,
        align,
    })
}

/// The parameter is a number that each launch gives, as with the type alone. The type
/// may be a type variable or `yl.Vec`.
///
/// Launches check that an integer is not below `min` and not above `max`, on which
/// the compiler relies.
#[pyfunction]
#[pyo3(signature = (dtype, min=None, max=None))]
pub fn scalar(dtype: &Bound<'_, PyAny>, min: Option<i64>, max: Option<i64>) -> PyResult<Contract> {
    Contract::new(Kind::Scalar {
        elem: read_elem(&PyTuple::new(dtype.py(), [dtype])?)?,
        range: Range { min, max },
    })
}

/// What Python knows about a parameter.
pub struct Slot {
    /// The name as Python has it, which keywords are compared with.
    pub key: Py<PyString>,
    pub default: Option<Py<PyAny>>,
}

/// What the signature of a function says.
#[derive(Default)]
pub struct Signature {
    pub params: Vec<Param>,
    /// One for each parameter.
    pub slots: Vec<Slot>,
    pub generics: Generics,
    /// One for each type parameter.
    pub vars: Vars,
}

/// Returns the parameters and the type parameters of a function. `title` tells the
/// kernel in errors.
pub fn read(func: &Bound<'_, PyAny>, title: &str) -> PyResult<Signature> {
    let py = func.py();
    let empty = py
        .import("inspect")?
        .getattr("Parameter")?
        .getattr("empty")?;

    let mut out = Signature::default();
    let signature = signature(func, &mut out.vars, &mut out.generics)?;

    for p in signature
        .getattr("parameters")?
        .call_method0("values")?
        .try_iter()?
    {
        let p = p?;
        let key = p.getattr("name")?.cast_into::<PyString>()?;
        let name: String = key.extract()?;
        let way: String = p.getattr("kind")?.getattr("name")?.extract()?;
        let default = p.getattr("default")?;

        let kind = note(&p.getattr("annotation")?)?
            .filter(|_| !way.starts_with("VAR") && way != "POSITIONAL_ONLY")
            .ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "{title}: the parameter `{name}` needs an annotation: \
                     yl.ptr(...), a type such as yl.i32, yl.scalar(...) or yl.const"
                ))
            })?;
        let kind = kind.map(|var| out.vars.add(&mut out.generics, var.bind(py)))?;
        if let Some(elem) = kind.elem() {
            let done = out.generics.check(&name, elem);
            done.map_err(|text| PyTypeError::new_err(format!("{title}: {text}")))?;
        }

        out.params.push(Param { name, kind });
        out.slots.push(Slot {
            key: key.unbind(),
            default: (!default.is(&empty)).then(|| default.unbind()),
        });
    }

    Ok(out)
}
