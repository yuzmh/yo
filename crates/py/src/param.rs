//! What annotations say about the parameters of a kernel.
//!
//! [`read`] finds the parameters of a function, and the type parameters that they use.

use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyString, PyTuple},
};

use crate::{
    dtype::DType,
    generic::{Generics, is_var},
};

/// The alignment that a variant may rely on if all arrays have it.
pub const ALIGN: u64 = 64;

/// What the annotation of a parameter says. `yl.ptr`, `yl.scalar` and `yl.const` make
/// one.
#[pyclass(frozen, module = "yothon.lang")]
pub enum Contract {
    /// An array, with the types that it may have, or none for all.
    Ptr {
        dtypes: Vec<DType>,
        /// The type variable that stands in the place of the types.
        var: Option<Py<PyAny>>,
        noalias: bool,
        align: u32,
    },
    /// A number that each launch gives. Without a type, it has that of a type variable.
    Scalar {
        dtype: Option<DType>,
        range: Option<(i64, i64)>,
    },
    /// An object that is known while the kernel is compiled.
    Const {},
}

#[pymethods]
impl Contract {
    fn __repr__(&self) -> String {
        match self {
            Self::Ptr { var: Some(var), .. } => format!("yl.ptr({var})"),

            Self::Ptr { dtypes, .. } => {
                let names: Vec<_> = dtypes.iter().map(|d| format!("yl.{}", d.name())).collect();
                format!("yl.ptr({})", names.join(", "))
            }

            Self::Scalar { dtype, .. } => {
                let name = dtype.map_or("T", DType::name);
                format!("yl.scalar(yl.{name})")
            }

            Self::Const {} => "yl.const".into(),
        }
    }
}

/// The parameter is an array on the device.
///
/// It accepts arrays of the given types, or of every type without any. The kernel is
/// compiled for each. A type variable, as in `yl.ptr(T)`, stands for one type that all
/// parameters with it share. `noalias=True` states that the kernel writes no memory that
/// this and another parameter share, and `align=64` that the first element is
/// aligned to so many bytes. Launches check both.
#[pyfunction]
#[pyo3(signature = (*dtypes, noalias=false, align=1))]
pub fn ptr(dtypes: &Bound<'_, PyTuple>, noalias: bool, align: u32) -> PyResult<Contract> {
    if !align.is_power_of_two() || u64::from(align) > ALIGN {
        return Err(PyValueError::new_err(format!(
            "arrays are aligned to 1, 2, 4, ... or {ALIGN} bytes, not {align}"
        )));
    }

    let first = dtypes.iter().next();
    let var = match first {
        Some(v) if dtypes.len() == 1 && is_var(&v)? => Some(v.unbind()),
        _ => None,
    };

    let dtypes = if var.is_some() {
        Vec::new()
    } else {
        dtypes
            .iter()
            .map(|v| {
                v.extract().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "yl.ptr takes types such as yl.f32, or one type variable, not {v}"
                    ))
                })
            })
            .collect::<PyResult<_>>()?
    };

    Ok(Contract::Ptr {
        dtypes,
        var,
        noalias,
        align,
    })
}

/// The parameter is a number that each launch gives, as with the type alone.
///
/// Launches check that an integer is not below `min` and not above `max`, on which
/// the compiler relies.
#[pyfunction]
#[pyo3(signature = (dtype, min=None, max=None))]
pub fn scalar(dtype: DType, min: Option<i64>, max: Option<i64>) -> PyResult<Contract> {
    let range = if min.is_none() && max.is_none() {
        None
    } else {
        if dtype.is_float() {
            return Err(PyTypeError::new_err("only integers have min and max"));
        }

        // The compiler knows ranges with a sign only.
        let (least, greatest) = dtype.limits();
        let most = (1i128 << (dtype.elem.bits() - 1)) - 1;
        let low = min.map_or(least, i128::from);
        let high = max.map_or(greatest, i128::from);

        if low > high || low < least || high > most {
            return Err(PyValueError::new_err(format!(
                "{low} to {high} is no range of {}: give min and max from {least} to {most}",
                dtype.name()
            )));
        }

        Some((low as i64, high as i64))
    };

    Ok(Contract::Scalar {
        dtype: Some(dtype),
        range,
    })
}

/// One parameter of a kernel.
pub struct Param {
    pub name: String,
    /// The name as Python has it, which keywords are compared with.
    pub key: Py<PyString>,
    pub contract: Py<Contract>,
    pub default: Option<Py<PyAny>>,

    /// The type parameter that gives the type, by its position.
    pub generic: Option<usize>,
}

/// What a launch gives, before it is checked.
pub struct Given<'py> {
    /// The argument of each parameter, with defaults in the gaps.
    pub args: Vec<Bound<'py, PyAny>>,
    /// The type of each type parameter that is given by name.
    pub types: Vec<Option<DType>>,
}

impl Param {
    /// Returns the type of a number, which the contract or a type parameter has.
    pub fn dtype(&self, stated: Option<DType>, types: &[DType]) -> DType {
        let generic = || types[self.generic.expect("a number has a type")];

        stated.unwrap_or_else(generic)
    }
}

/// Returns the names of types for an error.
pub fn list(dtypes: &[DType]) -> String {
    let names: Vec<&str> = dtypes.iter().map(|d| d.name()).collect();

    names.join(" or ")
}

/// Returns the parameters and the type parameters of a function. `title` tells the
/// kernel in errors.
pub fn read(func: &Bound<'_, PyAny>, title: &str) -> PyResult<(Vec<Param>, Generics)> {
    let py = func.py();
    let inspect = py.import("inspect")?;
    let empty = inspect.getattr("Parameter")?.getattr("empty")?;
    let mut generics = Generics::default();

    // Python 3.12 does not find type parameters in annotations that are strings.
    let locals = PyDict::new(py);
    if let Some(vars) = func.getattr_opt("__type_params__")? {
        for var in vars.try_iter()? {
            let var = var?;
            if !is_var(&var)? {
                return Err(PyTypeError::new_err(format!(
                    "{title}: the type parameter {var} is no single type"
                )));
            }

            generics.add(&var)?;
            locals.set_item(var.getattr("__name__")?, var)?;
        }
    }

    let options = PyDict::new(py);
    options.set_item("eval_str", true)?;
    options.set_item("locals", locals)?;
    let signature = inspect.call_method("signature", (func,), Some(&options))?;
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
        let mut generic = None;

        let contract = if kind.starts_with("VAR") || kind == "POSITIONAL_ONLY" {
            None
        } else if is_var(&note)? {
            generic = Some(generics.add(&note)?);
            let new = Contract::Scalar {
                dtype: None,
                range: None,
            };

            Some(Py::new(py, new)?)
        } else if let Ok(dtype) = note.extract::<DType>() {
            let new = Contract::Scalar {
                dtype: Some(dtype),
                range: None,
            };

            Some(Py::new(py, new)?)
        } else {
            note.cast_into::<Contract>().ok().map(Bound::unbind)
        };

        let Some(contract) = contract else {
            return Err(PyTypeError::new_err(format!(
                "{title}: the parameter `{name}` needs an annotation: \
                 yl.ptr(...), a type such as yl.i32, yl.scalar(...) or yl.const"
            )));
        };
        if let Contract::Ptr { var: Some(var), .. } = contract.get() {
            generic = Some(generics.add(var.bind(py))?);
        }

        params.push(Param {
            name,
            key: key.unbind(),
            contract,
            default: (!default.is(&empty)).then(|| default.unbind()),
            generic,
        });
    }

    Ok((params, generics))
}
