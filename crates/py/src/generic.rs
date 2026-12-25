//! Type parameters: the variables of `def add[T, N: int](x: yl.ptr(yl.Vec(T, N)))`, or of
//! `typing.TypeVar`.
//!
//! Each one stands for a type or, with the bound `int`, for a whole number. A launch or
//! call gives them by name or through its arguments. The function is compiled for these
//! [picks](Pick), and its body sees them in the place of the variables.

use pyo3::{
    exceptions::{PyNameError, PyTypeError},
    prelude::*,
    types::{PyDict, PyInt, PyList, PyString, PyTuple},
};

use crate::{
    dtype::DType,
    elem::{self, Elem},
};

/// What a type parameter stands for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, FromPyObject, IntoPyObject)]
pub enum Pick {
    Type(DType),
    Int(i64),
}

impl Pick {
    fn is_int(self) -> bool {
        matches!(self, Self::Int(_))
    }

    fn text(self) -> String {
        match self {
            Self::Type(dtype) => dtype.name().into(),
            Self::Int(n) => n.to_string(),
        }
    }
}

/// One type parameter.
struct Generic {
    name: String,
    key: Py<PyString>,
    var: Py<PyAny>,
    /// It stands for a number.
    is_int: bool,
    /// What it may stand for, or nothing for all.
    known: Vec<Pick>,
    default: Option<Pick>,
}

/// The type parameters of a function in order.
///
/// While arguments are read, a list has the picks that are known so far. Errors are
/// texts, to which the caller adds the name of the function.
#[derive(Default)]
pub struct Generics(Vec<Generic>);

impl Generic {
    fn new(var: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = var.py();
        let key = var.getattr("__name__")?.cast_into::<PyString>()?;
        let name: String = key.extract()?;

        // `T: (yl.f32, yl.f64)` has constraints, and `T: yl.Float` has a bound.
        let bound = var.getattr("__bound__")?;
        let mut is_int = bound.is(py.get_type::<PyInt>());
        let known = if bound.is_none() {
            var.getattr("__constraints__")?
        } else {
            bound
        };

        let mut list = Vec::new();
        if !is_int {
            flatten(&known, &mut list)?;
        }

        let picks: Result<Vec<Pick>, _> = list.iter().map(|v| v.extract()).collect();
        let picks = picks.ok().filter(|p| {
            let numbers = p.iter().filter(|p| p.is_int()).count();
            is_int |= numbers > 0;

            numbers == 0 || numbers == p.len()
        });
        let picks = picks.ok_or_else(|| {
            PyTypeError::new_err(format!(
                "`{name}` is limited by types, as in {name}: yl.Float or \
                 {name}: (yl.f32, yl.f64), by numbers, or by int, not by {known}"
            ))
        })?;

        // Defaults are new in Python 3.13.
        let empty = py.import("typing")?.getattr_opt("NoDefault")?;
        let default = match (var.getattr_opt("__default__")?, empty) {
            (Some(v), Some(empty)) if !v.is(&empty) => Some(v.extract()?),
            _ => None,
        };

        Ok(Self {
            name,
            key: key.unbind(),
            var: var.clone().unbind(),
            is_int,
            known: picks,
            default,
        })
    }

    /// Returns the pick, if there is one and it is permitted.
    fn check(&self, pick: Option<Pick>) -> Result<Pick, String> {
        let name = &self.name;
        let pick = pick.or(self.default).ok_or_else(|| {
            if self.is_int {
                format!("no argument tells the number `{name}`: give it by name, as in {name}=4")
            } else {
                format!("no argument tells the type `{name}`: give it by name, as in {name}=yl.f32")
            }
        })?;

        if !self.known.is_empty() && !self.known.contains(&pick) {
            let names: Vec<_> = self.known.iter().map(|p| p.text()).collect();
            let names = names.join(" or ");

            return Err(format!("`{name}` takes {names}, not {}", pick.text()));
        }

        Ok(pick)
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

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns a list without any pick.
    pub fn unknown(&self) -> Vec<Option<Pick>> {
        vec![None; self.0.len()]
    }

    /// Returns the position of the type parameter with a name.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.0.iter().position(|g| g.name == name)
    }

    /// Reads what an argument by name gives to a type parameter.
    pub fn read(&self, k: usize, v: &Bound<'_, PyAny>) -> Result<Pick, String> {
        let g = &self.0[k];
        let pick = v.extract().ok().filter(|p: &Pick| p.is_int() == g.is_int);

        pick.ok_or_else(|| {
            let kind = if g.is_int {
                "whole number"
            } else {
                "type such as yl.f32"
            };

            format!("`{}` is a {kind}, not {v}", g.name)
        })
    }

    /// Returns the pick so far, or the default.
    pub fn guess(&self, k: usize, picks: &[Option<Pick>]) -> Option<Pick> {
        picks[k].or(self.0[k].default)
    }

    /// Notes what the parameter `name` gives to the type parameter `k`, which must be the
    /// same for all parameters.
    pub fn settle(
        &self,
        picks: &mut [Option<Pick>],
        k: usize,
        name: &str,
        pick: Pick,
    ) -> Result<(), String> {
        let g = &self.0[k];
        if pick.is_int() != g.is_int {
            let kind = if g.is_int { "number" } else { "type" };
            return Err(format!("`{}` is no {kind}, as `{name}` uses it", g.name));
        }

        let known = *picks[k].get_or_insert(pick);
        if known == pick {
            return Ok(());
        }

        let lanes = if g.is_int { " lanes" } else { "" };

        Err(format!(
            "`{name}` has {}{lanes}, but `{}` is {}",
            pick.text(),
            g.name,
            known.text()
        ))
    }

    /// Returns all picks, with defaults in the gaps.
    pub fn finish(&self, picks: &[Option<Pick>]) -> Result<Vec<Pick>, String> {
        (self.0.iter().zip(picks))
            .map(|(g, &pick)| g.check(pick))
            .collect()
    }

    /// Returns the function with picks in the place of the variables.
    pub fn specialize<'py>(
        &self,
        func: &Bound<'py, PyAny>,
        picks: &[Pick],
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.is_empty() {
            return Ok(func.clone());
        }

        let py = func.py();
        let pairs = self.0.iter().zip(picks).map(|(g, &p)| (&g.var, p));

        py.import("yothon.flow")?
            .call_method1("specialize", (func, PyList::new(py, pairs)?))
    }

    /// Returns the picks by name.
    pub fn dict<'py>(&self, py: Python<'py>, picks: &[Pick]) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (g, &pick) in self.0.iter().zip(picks) {
            out.set_item(&g.key, pick)?;
        }

        Ok(out)
    }
}

pub fn is_var(v: &Bound<'_, PyAny>) -> PyResult<bool> {
    v.is_instance(&v.py().import("typing")?.getattr("TypeVar")?)
}

/// Appends an object, or what is in a tuple and the tuples inside of it.
pub fn flatten<'py>(v: &Bound<'py, PyAny>, out: &mut Vec<Bound<'py, PyAny>>) -> PyResult<()> {
    let Ok(list) = v.cast::<PyTuple>() else {
        out.push(v.clone());
        return Ok(());
    };

    list.iter().try_for_each(|v| flatten(&v, out))
}

/// Returns the signature of a function, and adds its type parameters.
pub fn signature<'py>(
    func: &Bound<'py, PyAny>,
    generics: &mut Generics,
) -> PyResult<Bound<'py, PyAny>> {
    let py = func.py();

    // Python 3.12 does not find type parameters in annotations that are strings.
    let locals = PyDict::new(py);
    if let Some(vars) = func.getattr_opt("__type_params__")? {
        for var in vars.try_iter()? {
            let var = var?;
            if !is_var(&var)? {
                return Err(PyTypeError::new_err(format!(
                    "the type parameter {var} is no single type"
                )));
            }

            generics.add(&var)?;
            locals.set_item(var.getattr("__name__")?, var)?;
        }
    }

    let options = PyDict::new(py);
    options.set_item("eval_str", true)?;
    options.set_item("locals", locals)?;

    py.import("inspect")?
        .call_method("signature", (func,), Some(&options))
}

/// A function with type parameters that kernels call.
#[pyclass(frozen)]
pub struct Helper {
    name: String,
    func: Py<PyAny>,
    signature: Py<PyAny>,
    generics: Generics,
    /// The parameters whose annotations have elements.
    params: Vec<(String, Elem<usize>)>,
}

/// Returns what calls a function for the types of its arguments, or nothing if it has no
/// type parameters. `func` is the function with its control flow rewritten.
#[pyfunction]
pub fn _helper(
    py: Python<'_>,
    original: &Bound<'_, PyAny>,
    func: Py<PyAny>,
) -> PyResult<Option<Helper>> {
    let mut generics = Generics::default();
    let signature = match signature(original, &mut generics) {
        Ok(signature) => signature,
        // Annotations may have names that only type checkers import.
        Err(e) if e.is_instance_of::<PyNameError>(py) && generics.is_empty() => {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };

    let mut params = Vec::new();
    for p in signature
        .getattr("parameters")?
        .call_method0("values")?
        .try_iter()?
    {
        let p = p?;
        if let Some(elem) = elem::note(&p.getattr("annotation")?)? {
            let elem = elem.place(py, &mut generics)?;
            params.push((p.getattr("name")?.extract()?, elem));
        }
    }

    if generics.is_empty() {
        return Ok(None);
    }

    Ok(Some(Helper {
        name: original.getattr("__name__")?.extract()?,
        func,
        signature: signature.unbind(),
        generics,
        params,
    }))
}

#[pymethods]
impl Helper {
    #[pyo3(signature = (*args, **named))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        named: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let wrong = |text| PyTypeError::new_err(format!("`{}`: {text}", self.name));
        let mut picks = self.generics.unknown();
        let rest = PyDict::new(py);

        for (name, v) in named.into_iter().flatten() {
            match self.generics.find(name.extract()?) {
                Some(k) => picks[k] = Some(self.generics.read(k, &v).map_err(wrong)?),
                None => rest.set_item(name, v)?,
            }
        }

        let bound = self.signature.bind(py);
        let bound = bound.call_method("bind", args, Some(&rest))?;
        let bound = bound.getattr("arguments")?.cast_into::<PyDict>()?;

        for (name, elem) in &self.params {
            if let Some(v) = bound.get_item(name)? {
                elem.meet_value(&self.generics, &mut picks, name, &v)?
                    .map_err(wrong)?;
            }
        }

        let picks = self.generics.finish(&picks).map_err(wrong)?;
        let func = self.generics.specialize(self.func.bind(py), &picks)?;

        func.call(args, Some(&rest))
    }
}
