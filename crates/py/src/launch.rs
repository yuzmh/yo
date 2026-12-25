//! Launches of kernels.
//!
//! [`Kernel::launch`] is the path that has to be fast. It reads the arguments of Python, and
//! [`yo::Spec`] does all else.

use std::hash::Hasher;

use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyTuple},
};
use rustc_hash::FxHasher;
use yo::{Given, Key, Launch};
use yo_lang::{Kind, Pick};

use crate::{
    array::Array,
    dev::raise,
    dtype::Num,
    kernel::Kernel,
    trace::{Res, same},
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
        let fail = |text: String| Err(self.wrong(text));
        if args.len() > params.len() {
            return fail(format!(
                "takes {} arguments, not {}",
                params.len(),
                args.len()
            ));
        }

        let mut out: Vec<Option<Bound<'py, PyAny>>> = Vec::with_capacity(params.len());
        out.extend(args.iter().map(Some));
        out.resize(params.len(), None);
        let mut types = self.spec.generics.unknown();

        for (name, value) in named.into_iter().flatten() {
            // Python makes equal keywords identical as a rule.
            let known = (self.slots.iter()).position(|slot| name.is(&slot.key));
            let known = match known {
                Some(k) => Some(k),
                None => {
                    let text: String = name.extract()?;
                    params.iter().position(|p| p.name == text)
                }
            };

            let Some(k) = known else {
                self.name_type(&mut types, &name, &value)?;
                continue;
            };
            if out[k].replace(value).is_some() {
                return fail(format!("`{name}` is given twice"));
            }
        }

        let mut args = Vec::with_capacity(out.len());
        for ((given, param), slot) in out.into_iter().zip(params).zip(&self.slots) {
            let default = || slot.default.as_ref().map(|v| v.bind(py).clone());
            let Some(v) = given.or_else(default) else {
                return fail(format!("the argument `{}` is missing", param.name));
            };
            args.push(v);
        }

        Ok((args, types))
    }

    /// Reads a keyword that is no parameter, so it has to be a type parameter.
    #[cold]
    fn name_type(
        &self,
        types: &mut [Option<Pick>],
        name: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let text: String = name.extract()?;
        let k = (self.spec.generics.find(&text))
            .ok_or_else(|| self.wrong(format_args!("there is no parameter `{name}`")))?;

        types[k] = Some(self.pick(k, v)?);

        Ok(())
    }

    /// Reads the numbers and arrays of a launch, and finds or compiles the variant for them.
    pub fn prepare(
        &self,
        py: Python<'_>,
        grid: [u32; 3],
        (args, types): Call<'_>,
    ) -> PyResult<Launch> {
        let mut given = Vec::with_capacity(args.len());
        let mut constants = Vec::new();

        for (param, v) in self.spec.params.iter().zip(&args) {
            let name = &param.name;
            let wrong = |text: String| self.wrong(format_args!("`{name}`{text}"));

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
                    let nums = list.map(|v| number(&v?, wrong)).collect::<PyResult<_>>();

                    Given::Nums(nums?)
                }

                Kind::Scalar { .. } => Given::Num(number(v, wrong)?),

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

/// Reads a number of a launch.
fn number(v: &Bound<'_, PyAny>, wrong: impl Fn(String) -> PyErr) -> PyResult<yo::Num> {
    match Num::read(v)? {
        Some(num) => Ok(num.into()),
        None => Err(wrong(format!(": {} is no number", v.get_type()))),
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

    fn __repr__(&self) -> String {
        let [x, y, z] = self.grid;

        format!(
            "<yo kernel {} on a grid of {x} x {y} x {z}>",
            self.kernel.get().spec.name
        )
    }
}
