//! Launches of kernels.
//!
//! [`Kernel::launch`] is the path that has to be fast. It reads the arguments of Python, and
//! [`yo::Spec`] does all else.

use std::{hash::Hasher, sync::Arc};

use pyo3::{
    exceptions::PyValueError,
    gc::{PyTraverseError, PyVisit},
    prelude::*,
    types::{PyDict, PyTuple},
};
use rustc_hash::FxHasher;
use yo::{Given, Key, Launch};
use yo_lang::{Kind, Pick};

use crate::{
    array::Array,
    dev::raise,
    dtype::number,
    kernel::Kernel,
    trace::{Res, same},
    variant::Compiled,
};

/// The argument of each parameter, with defaults in the gaps, and what a call names for each
/// type parameter.
pub type Call<'py> = (Vec<Bound<'py, PyAny>>, Vec<Option<Pick>>);

impl Kernel {
    /// Finds the parameter of each argument.
    pub fn bind<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        named: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Call<'py>> {
        let py = args.py();
        let params = &self.spec.params;
        if args.len() > params.len() {
            return Err(self.wrong(format_args!(
                "takes {} arguments, not {}",
                params.len(),
                args.len()
            )));
        }

        let mut out = Vec::with_capacity(params.len());
        out.extend(args);
        let mut used = 0;
        let mut missing = None;

        for (param, slot) in params.iter().zip(&self.slots).skip(args.len()) {
            let given = match named {
                Some(named) => named.get_item(&slot.key)?,
                None => None,
            };
            used += usize::from(given.is_some());

            match (given, &slot.default) {
                (Some(v), _) => out.push(v),
                (None, Some(v)) => out.push(v.bind(py).clone()),
                (None, None) => missing = missing.or(Some(&param.name)),
            }
        }

        let mut types = self.spec.generics.unknown();
        if let Some(named) = named
            && named.len() > used
        {
            self.name_types(&mut types, args.len(), named)?;
        }

        match missing {
            Some(name) => Err(self.wrong(format_args!("the argument `{name}` is missing"))),
            None => Ok((out, types)),
        }
    }

    /// Reads the keywords that are type parameters. The first `count` parameters have an
    /// argument already.
    #[cold]
    fn name_types(
        &self,
        types: &mut [Option<Pick>],
        count: usize,
        named: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        for (name, v) in named {
            let text: String = name.extract()?;

            match self.spec.params.iter().position(|p| p.name == text) {
                Some(k) if k < count => {
                    return Err(self.wrong(format_args!("`{name}` is given twice")));
                }
                Some(_) => continue,
                None => {}
            }

            let k = (self.spec.generics.find(&text))
                .ok_or_else(|| self.wrong(format_args!("there is no parameter `{name}`")))?;
            types[k] = Some(self.pick(k, &v)?);
        }

        Ok(())
    }

    /// Reads the numbers and arrays of a launch, and finds or compiles the variant for them.
    pub fn prepare(
        &self,
        py: Python<'_>,
        grid: [u32; 3],
        (args, types): Call<'_>,
    ) -> PyResult<Launch<Py<PyAny>>> {
        let mut given = Vec::with_capacity(args.len());
        let mut constants = Vec::new();

        for (param, v) in self.spec.params.iter().zip(&args) {
            let name = &param.name;
            let wrong = |text: String| self.wrong(format_args!("`{name}`{text}"));
            let read = |v: &Bound<'_, PyAny>| {
                number(v)?.ok_or_else(|| wrong(format!(": {} is no number", v.get_type())))
            };

            given.push(match &param.kind {
                Kind::Ptr { .. } => {
                    let array = v.cast::<Array>().map_err(|_| {
                        wrong(format!(" takes a yothon.Array, not {}", v.get_type()))
                    })?;
                    // It is computed here, where other threads can run meanwhile.
                    let tensor = array.get().ready(py).map_err(|e| {
                        let text = format_args!("`{name}`: {}", e.value(py));
                        PyValueError::new_err(self.spec.error(text))
                    })?;

                    Given::Tensor(tensor)
                }

                Kind::Scalar { elem, .. } if elem.lanes.is_some() => {
                    let list = v
                        .try_iter()
                        .map_err(|_| wrong(format!(" takes a number for each lane, not {v}")))?;
                    let nums = list.map(|v| read(&v?)).collect::<PyResult<_>>();

                    Given::Nums(nums?)
                }

                Kind::Scalar { .. } => Given::Num(read(v)?),

                Kind::Const => {
                    constants.push(v.clone());
                    Given::Open
                }
            });
        }

        let hash = hash(&constants)?;
        let same = |known: &[Py<PyAny>]| equal(known, &constants);
        let build = |key: &Key| self.build(py, key, &constants);

        Ok((self.spec).prepare(grid, &given, types, hash, same, build)?)
    }

    fn launch(&self, py: Python<'_>, grid: [u32; 3], call: Call<'_>) -> PyResult<()> {
        let launch = self.prepare(py, grid, call)?;
        let done = py.detach(|| launch.run());

        done.map_err(|e| raise(yo::Error(self.spec.error(e))))
    }

    /// Reads one to three numbers of groups.
    pub fn grid(&self, grid: &Bound<'_, PyAny>) -> PyResult<[u32; 3]> {
        let one = |v: &Bound<'_, PyAny>| {
            v.extract::<u32>()
                .ok()
                .filter(|&n| n <= i32::MAX as u32)
                .ok_or_else(|| {
                    PyValueError::new_err(self.spec.error(format_args!(
                        "the grid has up to three numbers from 0 to 2^31 - 1, not {grid}"
                    )))
                })
        };

        let mut out = [1; 3];
        if let Ok(list) = grid.cast::<PyTuple>() {
            if list.is_empty() || list.len() > 3 {
                one(grid)?;
            }
            for (slot, v) in out.iter_mut().zip(list) {
                *slot = one(&v)?;
            }
        } else {
            out[0] = one(grid)?;
        }

        Ok(out)
    }
}

/// Returns a hash of constants, as Python has it.
pub fn hash(constants: &[Bound<'_, PyAny>]) -> PyResult<u64> {
    let mut hasher = FxHasher::default();
    for v in constants {
        hasher.write_isize(v.hash()?);
    }

    Ok(hasher.finish())
}

/// Returns whether constants are the same. Most are identical, which is fast to see.
pub fn equal(known: &[Py<PyAny>], constants: &[Bound<'_, PyAny>]) -> Res<bool> {
    for (a, b) in known.iter().zip(constants) {
        if !a.is(b) && !same(a.bind(b.py()), b)? {
            return Ok(false);
        }
    }

    Ok(true)
}

/// A kernel with a grid.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Launcher {
    pub kernel: Py<Kernel>,
    pub grid: [u32; 3],
}

#[pymethods]
impl Launcher {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.kernel)
    }

    #[pyo3(signature = (*args, **named))]
    fn __call__(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        named: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let kernel = self.kernel.get();

        kernel.launch(py, self.grid, kernel.bind(args, named)?)
    }

    /// Compiles the kernel for the grid and the lengths of the arrays of a launch, without
    /// running it, and returns the result. If they are not worth a kernel of their own, that
    /// is the one for all sizes.
    #[pyo3(signature = (*args, **named))]
    fn compile(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        named: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Compiled> {
        let kernel = self.kernel.get();
        let launch = kernel.prepare(py, self.grid, kernel.bind(args, named)?)?;

        let new = py.detach(|| launch.compile());
        let new = new.map_err(|e| raise(yo::Error(kernel.spec.error(e))))?;

        let variant = launch.variant();
        let mut all = variant.sized().into_iter();
        let sizes = all.find(|fit| Arc::ptr_eq(&fit.kernel, &new));

        kernel.compiled(
            py,
            variant.clone(),
            new,
            sizes.map_or_else(Vec::new, |fit| fit.sizes),
        )
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.grid;

        format!(
            "<yo kernel {} on a grid of {x} x {y} x {z}>",
            self.kernel.get().spec.name
        )
    }
}
