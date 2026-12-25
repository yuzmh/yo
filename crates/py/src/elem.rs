//! The elements of arrays and numbers: a type, a type variable, or vectors of them.

use std::hash::{Hash, Hasher};

use pyo3::{exceptions::PyTypeError, prelude::*, types::PyTuple};
use rustc_hash::FxHasher;

use crate::{
    dtype::DType,
    generic::{Generics, Pick, flatten, is_var},
    param::{Contract, Kind},
    trace::{self, Fault, Operand, Res},
    val::Value,
};

/// What annotations say about elements.
///
/// `V` is a type variable: the object in annotations, and its position among the type
/// parameters in a kernel.
pub struct Elem<V> {
    /// The types that are accepted, or none for all.
    pub dtypes: Vec<DType>,
    /// The type variable that gives the type.
    pub var: Option<V>,
    /// The lanes, if the elements are vectors.
    pub lanes: Option<Lanes<V>>,
}

/// The number of lanes of a vector.
pub enum Lanes<V> {
    Is(u32),
    Var(V),
}

impl Elem<Py<PyAny>> {
    /// Reads types and groups of types, one type variable, or one `yl.Vec`.
    pub fn read(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let py = args.py();

        if args.len() == 1 {
            let one = args.get_item(0)?;
            if is_var(&one)? {
                return Ok(Self {
                    dtypes: Vec::new(),
                    var: Some(one.unbind()),
                    lanes: None,
                });
            }
            if let Ok(vec) = one.cast::<Vector>() {
                return Ok(vec.get().0.copy(py));
            }
        }

        let mut list = Vec::new();
        flatten(args.as_any(), &mut list)?;

        let one = |v: &Bound<'_, PyAny>| {
            v.extract::<DType>().map_err(|_| {
                PyTypeError::new_err(format!(
                    "elements are types such as yl.f32, one type variable or one yl.Vec, not {v}"
                ))
            })
        };

        Ok(Self {
            dtypes: list.iter().map(one).collect::<PyResult<_>>()?,
            var: None,
            lanes: None,
        })
    }

    fn copy(&self, py: Python<'_>) -> Self {
        Self {
            dtypes: self.dtypes.clone(),
            var: self.var.as_ref().map(|v| v.clone_ref(py)),
            lanes: self.lanes.as_ref().map(|lanes| match lanes {
                Lanes::Is(n) => Lanes::Is(*n),
                Lanes::Var(v) => Lanes::Var(v.clone_ref(py)),
            }),
        }
    }

    /// Adds the type variables to those of a function, and refers to them.
    pub fn place(&self, py: Python<'_>, generics: &mut Generics) -> PyResult<Elem<usize>> {
        let mut add = |v: &Py<PyAny>| generics.add(v.bind(py));

        Ok(Elem {
            dtypes: self.dtypes.clone(),
            var: self.var.as_ref().map(&mut add).transpose()?,
            lanes: match &self.lanes {
                None => None,
                Some(Lanes::Is(n)) => Some(Lanes::Is(*n)),
                Some(Lanes::Var(v)) => Some(Lanes::Var(add(v)?)),
            },
        })
    }

    /// Returns the type and lanes of memory or a value, which have to be known.
    pub fn known(&self) -> PyResult<(DType, Option<u32>)> {
        match (&self.dtypes[..], &self.lanes) {
            (&[dtype], None) => Ok((dtype, None)),
            (&[dtype], Some(Lanes::Is(n))) => Ok((dtype, Some(*n))),

            _ => Err(PyTypeError::new_err(format!(
                "{self} is no single type. Functions that use a type variable need @yl.func, \
                 and a parameter with it"
            ))),
        }
    }

    fn is(&self, other: &Self) -> bool {
        let var = match (&self.var, &other.var) {
            (Some(a), Some(b)) => a.is(b),
            (None, None) => true,
            _ => false,
        };
        let lanes = match (&self.lanes, &other.lanes) {
            (Some(Lanes::Is(a)), Some(Lanes::Is(b))) => a == b,
            (Some(Lanes::Var(a)), Some(Lanes::Var(b))) => a.is(b),
            (None, None) => true,
            _ => false,
        };

        var && lanes && self.dtypes == other.dtypes
    }
}

impl std::fmt::Display for Elem<Py<PyAny>> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<_> = (self.dtypes.iter())
            .map(|d| format!("yl.{}", d.name()))
            .collect();
        let mut text = names.join(", ");

        if let Some(var) = &self.var {
            text = var.to_string();
        } else if self.lanes.is_some() && names.len() > 1 {
            text = format!("({text})");
        }

        match &self.lanes {
            None => f.write_str(&text),
            Some(Lanes::Is(n)) => write!(f, "yl.Vec({text}, {n})"),
            Some(Lanes::Var(v)) => write!(f, "yl.Vec({text}, {v})"),
        }
    }
}

impl Elem<usize> {
    /// Returns the type, if nothing but the type parameters decides it.
    pub fn guess(&self, generics: &Generics, picks: &[Option<Pick>]) -> Option<DType> {
        if let &[one] = &self.dtypes[..] {
            return Some(one);
        }

        match generics.guess(self.var?, picks)? {
            Pick::Type(dtype) => Some(dtype),
            Pick::Int(_) => None,
        }
    }

    /// Returns the type of a number.
    pub fn dtype(&self, picks: &[Pick]) -> DType {
        match self.var.map(|k| picks[k]) {
            Some(Pick::Type(dtype)) => dtype,
            _ => self.dtypes[0],
        }
    }

    /// Returns the number of lanes. One that no vector can have is 0.
    pub fn count(&self, picks: &[Pick]) -> Option<u32> {
        match self.lanes.as_ref()? {
            Lanes::Is(n) => Some(*n),

            Lanes::Var(k) => match picks[*k] {
                Pick::Int(n) => Some(u32::try_from(n).unwrap_or(0)),
                Pick::Type(_) => Some(0),
            },
        }
    }

    /// Returns whether an annotation has something to compare or give.
    #[inline]
    pub fn is_open(&self) -> bool {
        self.var.is_some() || self.lanes.is_some()
    }

    /// Compares what the parameter `name` gets with the annotation, and gives it to the
    /// type parameters.
    pub fn meet(
        &self,
        generics: &Generics,
        picks: &mut [Option<Pick>],
        name: &str,
        dtype: Option<DType>,
        lanes: Option<usize>,
    ) -> Result<(), String> {
        if let (Some(k), Some(dtype)) = (self.var, dtype) {
            generics.settle(picks, k, name, Pick::Type(dtype))?;
        }

        match (&self.lanes, lanes) {
            (Some(Lanes::Is(n)), Some(lanes)) if *n as usize != lanes => {
                Err(format!("`{name}` takes vectors of {n} lanes, not {lanes}"))
            }
            (Some(Lanes::Var(k)), Some(lanes)) => {
                generics.settle(picks, *k, name, Pick::Int(lanes as i64))
            }
            _ => Ok(()),
        }
    }

    /// Like [`meet`](Self::meet), with a value or memory of a kernel. Numbers of Python
    /// tell nothing.
    pub fn meet_value(
        &self,
        generics: &Generics,
        picks: &mut [Option<Pick>],
        name: &str,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<Result<(), String>> {
        let dtype = v.getattr_opt("dtype")?.and_then(|d| d.extract().ok());
        let lanes = match dtype {
            Some(_) if self.lanes.is_some() => v.getattr("lanes")?.extract()?,
            _ => None,
        };

        Ok(self.meet(generics, picks, name, dtype, lanes))
    }
}

/// Returns what an annotation says about elements, if it does.
pub fn note(v: &Bound<'_, PyAny>) -> PyResult<Option<Elem<Py<PyAny>>>> {
    if let Ok(contract) = v.cast::<Contract>() {
        return Ok(match &contract.get().0 {
            Kind::Ptr { elem, .. } | Kind::Scalar { elem, .. } => Some(elem.copy(v.py())),
            Kind::Const => None,
        });
    }

    if is_var(v)? || v.is_instance_of::<Vector>() || v.is_instance_of::<DType>() {
        return Elem::read(&PyTuple::new(v.py(), [v])?).map(Some);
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
pub struct Vector(Elem<Py<PyAny>>);

#[pymethods]
impl Vector {
    #[new]
    fn new(dtype: &Bound<'_, PyAny>, lanes: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut elem = Elem::read(&PyTuple::new(dtype.py(), [dtype])?)?;
        if elem.lanes.is_some() {
            return Err(PyTypeError::new_err("the lanes of a vector are no vectors"));
        }

        elem.lanes = Some(if is_var(lanes)? {
            Lanes::Var(lanes.clone().unbind())
        } else {
            let n = lanes.extract()?;
            trace::check_lanes(n)?;

            Lanes::Is(n)
        });

        Ok(Self(elem))
    }

    /// The type of each lane.
    #[getter]
    fn dtype(&self) -> PyResult<DType> {
        Ok(self.0.known()?.0)
    }

    /// The number of lanes.
    #[getter]
    fn lanes(&self) -> PyResult<Option<u32>> {
        Ok(self.0.known()?.1)
    }

    /// Makes a vector, and converts what is given as `yl.cast` does.
    #[pyo3(signature = (*xs))]
    fn __call__(&self, py: Python<'_>, xs: &Bound<'_, PyTuple>) -> PyResult<Value> {
        let (dtype, lanes) = self.0.known()?;
        let lanes = lanes.unwrap_or(1);

        trace::with(py, |t| {
            let xs: Res<Vec<Operand>> = xs.iter().map(|x| t.operand(&x)).collect();
            let mut vals = Vec::with_capacity(lanes as usize);
            for x in xs? {
                vals.push(t.cast(x, dtype)?.val);
            }

            if let &[one] = &vals[..] {
                let ty = t.ty(one);
                let to = t.vector(dtype.elem, lanes)?;

                if ty.is_scalar() {
                    let v = t.b.splat(one, to);
                    return Ok(t.wrap(v, dtype));
                }
                if ty == to {
                    return Ok(t.wrap(one, dtype));
                }

                return Fault::value(format!(
                    "{} does not become a vector of {lanes} lanes",
                    t.shape_text(ty)
                ));
            }

            if vals.len() != lanes as usize {
                return Fault::value(format!(
                    "a vector of {lanes} lanes takes 1 or {lanes} values, not {}",
                    vals.len()
                ));
            }

            t.pack(&vals, dtype)
        })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|other| self.0.is(&other.get().0))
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
        self.0.to_string()
    }
}
