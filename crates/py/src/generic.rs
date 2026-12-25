//! Type parameters: the variables of `def add[T, N: int](x: yl.ptr(yl.Vec(T, N)))`, or of
//! `typing.TypeVar`.
//!
//! Each one stands for a type or, with the bound `int`, for a whole number. A launch or
//! call gives them by name or through its arguments. The function is compiled for these
//! [picks](Pick), and its body sees them in the place of the variables.

use pyo3::{
    exceptions::{PyNameError, PyTypeError},
    gc::{PyTraverseError, PyVisit},
    prelude::*,
    types::{PyDict, PyInt, PyString, PyTuple},
};
use yo_lang::{Elem, Generic, Generics, Pick};

use crate::{
    dtype::DType,
    elem::{self, meet},
};

/// Reads what a type parameter stands for: a type or a whole number.
fn extract(v: &Bound<'_, PyAny>) -> PyResult<Pick> {
    match v.extract::<DType>() {
        Ok(dtype) => Ok(Pick::Type(dtype.0)),
        Err(_) => v.extract().map(Pick::Int),
    }
}

/// Returns a pick as Python has it.
fn object(py: Python<'_>, pick: Pick) -> PyResult<Bound<'_, PyAny>> {
    match pick {
        Pick::Type(dtype) => Bound::new(py, DType(dtype)).map(Bound::into_any),
        Pick::Int(n) => Ok(n.into_pyobject(py)?.into_any()),
    }
}

/// The type variables of a function in the order of its [`Generics`].
#[derive(Default)]
pub struct Vars(Vec<Var>);

struct Var {
    name: Py<PyString>,
    object: Py<PyAny>,
}

/// Reads a type variable.
fn read(var: &Bound<'_, PyAny>, name: String) -> PyResult<Generic> {
    let py = var.py();

    // `T: (yl.f32, yl.f64)` has constraints, and `T: yl.Float` has a bound.
    let bound = var.getattr("__bound__")?;
    let known = if bound.is_none() {
        var.getattr("__constraints__")?
    } else {
        bound.clone()
    };

    let mut list = Vec::new();
    let mut is_int = bound.is(py.get_type::<PyInt>());
    if !is_int {
        flatten(&known, &mut list)?;
    }

    let picks: PyResult<Vec<Pick>> = list.iter().map(extract).collect();
    let picks = picks.ok().filter(|picks| {
        let numbers = picks.iter().filter(|p| p.is_int()).count();
        is_int |= numbers > 0;

        numbers == 0 || numbers == picks.len()
    });
    let known = picks.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "`{name}` is limited by types, as in {name}: yl.Float or \
             {name}: (yl.f32, yl.f64), by numbers, or by int, not by {known}"
        ))
    })?;

    // Defaults are new in Python 3.13.
    let empty = py.import("typing")?.getattr_opt("NoDefault")?;
    let default = match (var.getattr_opt("__default__")?, empty) {
        (Some(v), Some(empty)) if !v.is(&empty) => Some(extract(&v)?),
        _ => None,
    };

    Ok(Generic {
        name,
        is_int,
        known,
        default,
    })
}

/// Reads what an argument by name gives to a type parameter.
pub fn pick(g: &Generic, v: &Bound<'_, PyAny>) -> Result<Pick, String> {
    let pick = extract(v).ok().filter(|p| p.is_int() == g.is_int);

    pick.ok_or_else(|| g.refuse(v))
}

impl Vars {
    /// Shows the objects to the garbage collector.
    pub fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.0.iter().try_for_each(|v| visit.call(&v.object))
    }

    /// Returns the position of a type variable, which is added if it is new.
    pub fn add(&mut self, generics: &mut Generics, var: &Bound<'_, PyAny>) -> PyResult<usize> {
        if let Some(k) = self.0.iter().position(|v| v.object.is(var)) {
            return Ok(k);
        }

        let name = var.getattr("__name__")?.cast_into::<PyString>()?;
        generics.0.push(read(var, name.extract()?)?);
        self.0.push(Var {
            name: name.unbind(),
            object: var.clone().unbind(),
        });

        Ok(self.0.len() - 1)
    }

    /// Returns the function with picks in the place of the variables.
    pub fn specialize<'py>(
        &self,
        func: &Bound<'py, PyAny>,
        picks: &[Pick],
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.0.is_empty() {
            return Ok(func.clone());
        }

        let py = func.py();
        let pairs = (self.0.iter().zip(picks)).map(|(v, &p)| Ok((&v.object, object(py, p)?)));
        let pairs: Vec<_> = pairs.collect::<PyResult<_>>()?;

        py.import("yothon.flow")?
            .call_method1("specialize", (func, pairs))
    }

    /// Returns the picks by name.
    pub fn dict<'py>(&self, py: Python<'py>, picks: &[Pick]) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (v, &pick) in self.0.iter().zip(picks) {
            out.set_item(&v.name, object(py, pick)?)?;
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
    vars: &mut Vars,
    generics: &mut Generics,
) -> PyResult<Bound<'py, PyAny>> {
    let py = func.py();

    // Python 3.12 does not find type parameters in annotations that are strings.
    let locals = PyDict::new(py);
    if let Some(list) = func.getattr_opt("__type_params__")? {
        for var in list.try_iter()? {
            let var = var?;
            if !is_var(&var)? {
                return Err(PyTypeError::new_err(format!(
                    "the type parameter {var} is no single type"
                )));
            }

            vars.add(generics, &var)?;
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
    vars: Vars,
    /// The parameters whose annotations have elements.
    params: Vec<(String, Elem)>,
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
    let mut vars = Vars::default();
    let signature = match signature(original, &mut vars, &mut generics) {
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
        let kind = elem::note(&p.getattr("annotation")?)?;
        let elem = kind.as_ref().and_then(|kind| kind.elem());

        if let Some(elem) = elem {
            let elem = elem.map(|var| vars.add(&mut generics, var.bind(py)))?;
            let name: String = p.getattr("name")?.extract()?;
            generics.check(&name, &elem).map_err(PyTypeError::new_err)?;
            params.push((name, elem));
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
        vars,
        params,
    }))
}

#[pymethods]
impl Helper {
    /// A helper that calls itself has itself among its variables.
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.func)?;
        visit.call(&self.signature)?;

        self.vars.traverse(&visit)
    }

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
                Some(k) => picks[k] = Some(pick(&self.generics.0[k], &v).map_err(wrong)?),
                None => rest.set_item(name, v)?,
            }
        }

        let bound = self.signature.bind(py);
        let bound = bound.call_method("bind", args, Some(&rest))?;
        let bound = bound.getattr("arguments")?.cast_into::<PyDict>()?;

        for (name, elem) in &self.params {
            if let Some(v) = bound.get_item(name)? {
                meet(elem, &self.generics, &mut picks, name, &v)?.map_err(wrong)?;
            }
        }

        let picks = self.generics.finish(&picks).map_err(wrong)?;
        let func = self.vars.specialize(self.func.bind(py), &picks)?;

        func.call(args, Some(&rest))
    }
}
