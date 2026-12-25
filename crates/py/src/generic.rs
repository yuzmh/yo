//! Type parameters of kernels: the variables `T` of `def add[T](x: yl.ptr(T), a: T)`, or
//! of `typing.TypeVar`.
//!
//! A launch gives each one a type, by name or through its arrays. The kernel is compiled
//! for these types, and its body sees them in the place of the variables.

use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyDict, PyList, PyString},
};

use crate::{dtype::DType, param::list};

/// One type parameter.
struct Generic {
    name: String,
    key: Py<PyString>,
    var: Py<PyAny>,
    /// The types that it may have, or none for all.
    dtypes: Vec<DType>,
    default: Option<DType>,
}

/// The type parameters of a kernel in order.
///
/// While the arguments of a launch are read, a list has the type of each that is known
/// so far. Errors are texts, to which the kernel adds its name.
#[derive(Default)]
pub struct Generics(Vec<Generic>);

impl Generic {
    fn new(var: &Bound<'_, PyAny>) -> PyResult<Self> {
        let key = var.getattr("__name__")?.cast_into::<PyString>()?;
        let name: String = key.extract()?;

        // `T: (yl.f32, yl.f64)` has constraints, and `T: REAL` with a tuple has a bound.
        let bound = var.getattr("__bound__")?;
        let known = if bound.is_none() {
            var.getattr("__constraints__")?
        } else {
            bound
        };
        let dtypes = known.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "`{name}` is limited by several types, as in {name}: (yl.f32, yl.f64), \
                 not by {known}"
            ))
        })?;

        // Defaults are new in Python 3.13.
        let empty = var.py().import("typing")?.getattr_opt("NoDefault")?;
        let default = match (var.getattr_opt("__default__")?, empty) {
            (Some(v), Some(empty)) if !v.is(&empty) => Some(v.extract()?),
            _ => None,
        };

        Ok(Self {
            name,
            key: key.unbind(),
            var: var.clone().unbind(),
            dtypes,
            default,
        })
    }

    /// Returns the type of a launch, if there is one and it is permitted.
    fn check(&self, known: Option<DType>) -> Result<DType, String> {
        let name = &self.name;
        let dtype = known.or(self.default).ok_or_else(|| {
            format!("no array tells the type `{name}`: give it by name, as in {name}=yl.f32")
        })?;

        if !self.dtypes.is_empty() && !self.dtypes.contains(&dtype) {
            let names = list(&self.dtypes);
            return Err(format!("`{name}` takes {names}, not {}", dtype.name()));
        }

        Ok(dtype)
    }
}

impl Generics {
    /// Returns the position of a type variable, which is added if it is new.
    pub fn add(&mut self, var: &Bound<'_, PyAny>) -> PyResult<usize> {
        if let Some(k) = self.0.iter().position(|g| g.var.is(var)) {
            return Ok(k);
        }
        self.0.push(Generic::new(var)?);

        Ok(self.0.len() - 1)
    }

    /// Returns a list without any known type.
    pub fn unknown(&self) -> Vec<Option<DType>> {
        vec![None; self.0.len()]
    }

    /// Returns the position of the type parameter with a name.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.0.iter().position(|g| g.name == name)
    }

    /// Returns the type that an array has if nothing else tells it.
    pub fn guess(&self, k: usize, types: &[Option<DType>]) -> Option<DType> {
        types[k].or(self.0[k].default)
    }

    /// Notes that the parameter `name` has a type, which must be the same for all
    /// parameters of the type parameter `k`.
    pub fn settle(
        &self,
        types: &mut [Option<DType>],
        k: usize,
        name: &str,
        dtype: DType,
    ) -> Result<(), String> {
        let known = *types[k].get_or_insert(dtype);
        if known == dtype {
            return Ok(());
        }

        Err(format!(
            "`{name}` has {}, but `{}` is {}",
            dtype.name(),
            self.0[k].name,
            known.name()
        ))
    }

    /// Returns the type of each type parameter, with defaults in the gaps.
    pub fn finish(&self, types: &[Option<DType>]) -> Result<Vec<DType>, String> {
        (self.0.iter().zip(types))
            .map(|(g, &known)| g.check(known))
            .collect()
    }

    /// Returns the function with types in the place of the variables.
    pub fn specialize<'py>(
        &self,
        func: &Bound<'py, PyAny>,
        types: &[DType],
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.0.is_empty() {
            return Ok(func.clone());
        }

        let py = func.py();
        let pairs = self.0.iter().zip(types).map(|(g, &t)| (&g.var, t));

        py.import("yothon.flow")?
            .call_method1("specialize", (func, PyList::new(py, pairs)?))
    }

    /// Returns the types by name.
    pub fn dict<'py>(&self, py: Python<'py>, types: &[DType]) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (g, &dtype) in self.0.iter().zip(types) {
            out.set_item(&g.key, dtype)?;
        }

        Ok(out)
    }
}

pub fn is_var(v: &Bound<'_, PyAny>) -> PyResult<bool> {
    v.is_instance(&v.py().import("typing")?.getattr("TypeVar")?)
}
