//! The elements of arrays and numbers in annotations: a type, a type variable, or vectors
//! of them.

use std::hash::{Hash, Hasher};

use pyo3::{exceptions::PyTypeError, prelude::*, types::PyTuple};
use rustc_hash::FxHasher;
use yo_lang::{Generics, Kind, Lanes, Pick, Range, check_lanes};

use crate::{
    dtype::DType,
    generic::{flatten, is_var},
    param::Contract,
    trace::{self, operands, raise},
    val::Value,
};

/// What annotations say about elements, with the objects of type variables.
type Elem = yo_lang::Elem<Py<PyAny>>;

/// Reads types and groups of types, one type variable, or one `yl.Vec`.
pub fn read(args: &Bound<'_, PyTuple>) -> PyResult<Elem> {
    if args.len() == 1 {
        let one = args.get_item(0)?;
        if is_var(&one)? {
            return Ok(Elem::var(one.unbind()));
        }
        if let Ok(vec) = one.cast::<Vector>() {
            return copy(args.py(), &vec.get().0);
        }
    }

    let mut list = Vec::new();
    flatten(args.as_any(), &mut list)?;

    let one = |v: &Bound<'_, PyAny>| {
        v.extract::<DType>().map(|dtype| dtype.0).map_err(|_| {
            PyTypeError::new_err(format!(
                "elements are types such as yl.f32, one type variable or one yl.Vec, not {v}"
            ))
        })
    };

    Ok(Elem {
        dtypes: list.iter().map(one).collect::<PyResult<_>>()?,
        var: None,
        lanes: None,
    })
}

fn copy(py: Python<'_>, elem: &Elem) -> PyResult<Elem> {
    elem.map(|var| Ok(var.clone_ref(py)))
}

/// Returns the type and lanes of memory or a value, which have to be known.
pub fn known(elem: &Elem) -> PyResult<(yo::DType, Option<u32>)> {
    elem.known().ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{} is no single type. Functions that use a type variable need @yl.func, \
             and a parameter with it",
            text(elem)
        ))
    })
}

/// Returns the elements as Python writes them.
pub fn text(elem: &Elem) -> String {
    let names: Vec<_> = elem.dtypes.iter().map(|d| format!("yl.{d}")).collect();
    let mut text = names.join(", ");

    if let Some(var) = &elem.var {
        text = var.to_string();
    } else if elem.lanes.is_some() && names.len() > 1 {
        text = format!("({text})");
    }

    match &elem.lanes {
        None => text,
        Some(Lanes::Is(n)) => format!("yl.Vec({text}, {n})"),
        Some(Lanes::Var(v)) => format!("yl.Vec({text}, {v})"),
    }
}

/// Compares a value or memory of a kernel with the elements of the parameter `name`, and
/// gives it to the type parameters. Numbers of Python tell nothing.
pub fn meet(
    elem: &yo_lang::Elem,
    generics: &Generics,
    picks: &mut [Option<Pick>],
    name: &str,
    v: &Bound<'_, PyAny>,
) -> PyResult<Result<(), String>> {
    let dtype: Option<DType> = v.getattr_opt("dtype")?.and_then(|d| d.extract().ok());
    let lanes = match dtype {
        Some(_) if elem.lanes.is_some() => v.getattr("lanes")?.extract()?,
        _ => None,
    };

    Ok(elem.meet(generics, picks, name, dtype.map(|dtype| dtype.0), lanes))
}

/// Returns what an annotation says about a parameter, if it does.
pub fn note(v: &Bound<'_, PyAny>) -> PyResult<Option<Kind<Py<PyAny>>>> {
    let py = v.py();

    if let Ok(contract) = v.cast::<Contract>() {
        let kind = &contract.get().0;
        return kind.map(|var| Ok(var.clone_ref(py))).map(Some);
    }

    if is_var(v)? || v.is_instance_of::<Vector>() || v.is_instance_of::<DType>() {
        return Ok(Some(Kind::Scalar {
            elem: read(&PyTuple::new(py, [v])?)?,
            range: Range::ALL,
        }));
    }

    Ok(None)
}

/// The type of vectors with some lanes of an element type, such as `yl.Vec(yl.f32, 4)`.
///
/// `yl.ptr(yl.Vec(yl.f32, 4))` is an array whose last axis has 4 elements, and one index
/// leads to all of them. A parameter `a: yl.Vec(yl.f32, 4)` takes 4 numbers. Calling the
/// type makes a vector, of one value for all lanes or one for each.
///
/// The type and the lanes may be type parameters.
#[pyclass(frozen, name = "Vec", module = "yothon.lang")]
pub struct Vector(Elem);

#[pymethods]
impl Vector {
    #[new]
    fn new(dtype: &Bound<'_, PyAny>, lanes: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut elem = read(&PyTuple::new(dtype.py(), [dtype])?)?;
        if elem.lanes.is_some() {
            return Err(PyTypeError::new_err("the lanes of a vector are no vectors"));
        }

        elem.lanes = Some(if is_var(lanes)? {
            Lanes::Var(lanes.clone().unbind())
        } else {
            let n = lanes.extract()?;
            check_lanes(n).map_err(raise)?;

            Lanes::Is(n)
        });

        Ok(Self(elem))
    }

    /// The type of each lane.
    #[getter]
    fn dtype(&self) -> PyResult<DType> {
        Ok(known(&self.0)?.0.into())
    }

    /// The number of lanes.
    #[getter]
    fn lanes(&self) -> PyResult<Option<u32>> {
        Ok(known(&self.0)?.1)
    }

    /// Makes a vector, and converts what is given as `yl.cast` does.
    #[pyo3(signature = (*xs))]
    fn __call__(&self, py: Python<'_>, xs: &Bound<'_, PyTuple>) -> PyResult<Value> {
        let (dtype, lanes) = known(&self.0)?;
        let lanes = lanes.expect("vectors have lanes");

        trace::with(py, |t| {
            Ok(Value(t.to_vec(&operands(t, xs)?, dtype, lanes)?))
        })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        // Type variables are the same if they are identical.
        let plain = |elem: &Elem| {
            let elem = elem.map(|var| Ok::<_, PyErr>(var.as_ptr() as usize));
            elem.expect("nothing fails here")
        };

        other
            .cast::<Self>()
            .is_ok_and(|other| plain(&self.0) == plain(&other.get().0))
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = FxHasher::default();
        self.0.dtypes.hash(&mut hasher);

        if let Some(Lanes::Is(n)) = self.0.lanes {
            n.hash(&mut hasher);
        }

        hasher.finish()
    }

    fn __repr__(&self) -> String {
        text(&self.0)
    }
}
