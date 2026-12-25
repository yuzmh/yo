//! Launches of kernels.
//!
//! [`Kernel::launch`] is the path that has to be fast. It reads the arguments once, and
//! [`yo::Spec`] finds the variant for them.

use std::sync::Arc;

use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use yo::Arg;
use yo_lang::{Kind, Param, Pick, Range};

use crate::{
    array::Array,
    dev::{raise, run},
    dtype::{DType, Num},
    kernel::Kernel,
};

/// What a launch gives, before it is checked.
pub struct Given<'py> {
    /// The argument of each parameter, with defaults in the gaps.
    pub args: Vec<Bound<'py, PyAny>>,
    /// What stands for each type parameter that is given by name.
    pub types: Vec<Option<Pick>>,
}

/// An argument that holds its array.
enum Word {
    Array(yo::Array),
    Bits(u64),
}

impl From<&Arg<'_>> for Word {
    fn from(arg: &Arg<'_>) -> Self {
        match *arg {
            Arg::Array(array) => Self::Array(array.clone()),
            Arg::Bits(bits) => Self::Bits(bits),
        }
    }
}

impl Word {
    fn arg(&self) -> Arg<'_> {
        match self {
            Self::Array(array) => Arg::Array(array),
            Self::Bits(bits) => Arg::Bits(*bits),
        }
    }
}

impl Kernel {
    /// Finds the parameter of each argument, and the types that are given by name.
    pub fn bind<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        named: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Given<'py>> {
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

        Ok(Given { args, types })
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

    /// Appends the bits of the number in each lane of a vector.
    #[cold]
    fn numbers(
        &self,
        param: &Param,
        dtype: DType,
        range: Range,
        v: &Bound<'_, PyAny>,
        out: &mut Vec<Arg<'_>>,
    ) -> PyResult<()> {
        for v in v.try_iter()? {
            out.push(Arg::Bits(self.number(param, dtype, range, &v?)?));
        }

        Ok(())
    }

    /// Returns the bits of a number that a launch gives.
    fn number(
        &self,
        param: &Param,
        dtype: DType,
        range: Range,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<u64> {
        let wrong = |text: String| self.spec.error(format_args!("`{}`: {text}", param.name));

        let Some(num) = Num::read(v)? else {
            return Err(PyTypeError::new_err(wrong(format!(
                "{} is no number",
                v.get_type()
            ))));
        };
        if let Some(text) = range.refuse(dtype.core(), num.into()) {
            return Err(PyValueError::new_err(wrong(text)));
        }

        dtype.bits(num).map_err(|text| match num {
            Num::Real(_) => PyTypeError::new_err(wrong(text)),
            _ => PyOverflowError::new_err(wrong(text)),
        })
    }

    /// Runs the kernel. Everything that the device could trip over is checked here
    /// and in [`yo::Kernel::launch`].
    fn launch(&self, py: Python<'_>, grid: [u32; 3], given: &Given<'_>) -> PyResult<()> {
        let done = self.prepare(py, grid, given, |variant, words| {
            py.detach(|| variant.launch(grid, words))
        })?;

        match done {
            Some(done) => done.map_err(|e| raise(yo::Error(self.spec.error(e)))),
            None => self.launch_dense(py, grid, given),
        }
    }

    /// Checks the arguments of a launch, compiles the kernel for them if it is new, and
    /// calls `f` with it and what it takes. Returns `None` if an array has gaps.
    fn prepare<R>(
        &self,
        py: Python<'_>,
        grid: [u32; 3],
        given: &Given<'_>,
        f: impl FnOnce(&Arc<yo::Kernel>, &[Arg<'_>]) -> R,
    ) -> PyResult<Option<R>> {
        let mut reader = self.spec.read(given.types.clone());
        let mut constants = Vec::new();

        for (param, v) in self.spec.params.iter().zip(&given.args) {
            let name = &param.name;

            match &param.kind {
                Kind::Ptr { elem, .. } => {
                    let array = v.cast::<Array>().map_err(|_| {
                        let kind = v.get_type();
                        self.wrong(format_args!("`{name}` takes a yothon.Array, not {kind}"))
                    })?;
                    let array = array.get();

                    // The last axis has the lanes. Without axes there are none.
                    let last = || array.last().unwrap_or(1);
                    reader
                        .dtype(name, elem, array.dtype.core(), last)
                        .map_err(|e| self.fail(e))?;

                    let data = array.data(py).map_err(|e| self.about(py, param, &e))?;
                    let Some(data) = data else {
                        return Ok(None);
                    };
                    reader
                        .memory(name, data, &array.device)
                        .map_err(|e| self.fail(e))?;
                }

                Kind::Const => {
                    reader.constant(v.hash()? as u64);
                    constants.push(v.clone());
                }

                Kind::Scalar { elem, .. } if elem.lanes.is_some() => {
                    let lanes = v.len().map_err(|_| {
                        self.wrong(format_args!(
                            "`{name}` takes a number for each lane, not {v}"
                        ))
                    })?;

                    reader.lanes(name, elem, lanes).map_err(|e| self.fail(e))?;
                }

                Kind::Scalar { .. } => {}
            }
        }

        let (asked, arrays) = reader.finish().map_err(|e| self.fail(e))?;
        let variant = self.variant(py, &asked, &constants)?;
        variant.check(grid).map_err(|e| self.fail(e))?;

        let mut rest = arrays.iter();
        let mut words = Vec::with_capacity(given.args.len() + 1);

        for (param, v) in self.spec.params.iter().zip(&given.args) {
            match &param.kind {
                Kind::Ptr { .. } => {
                    words.push(Arg::Array(rest.next().expect("one for each pointer")));
                }

                Kind::Scalar { elem, range } => {
                    let dtype = elem.dtype(&asked.key.types).into();

                    if elem.lanes.is_none() {
                        words.push(Arg::Bits(self.number(param, dtype, *range, v)?));
                    } else {
                        self.numbers(param, dtype, *range, v, &mut words)?;
                    }
                }

                Kind::Const => {}
            }
        }
        words.extend(variant.sizes(&arrays));

        Ok(Some(f(&variant.kernel, &words)))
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

    /// Returns the kernel for some arguments, and what launches it again without Python.
    pub fn ready(
        &self,
        py: Python<'_>,
        grid: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        named: &Bound<'_, PyDict>,
    ) -> PyResult<(Arc<yo::Kernel>, impl Fn() -> yo::Result<()> + Sync + use<>)> {
        let grid = self.grid(grid)?;
        let given = self.bind(args, Some(named))?;

        let ready = self.prepare(py, grid, &given, |kernel, words| {
            let words: Vec<Word> = words.iter().map(Word::from).collect();
            let copy = kernel.clone();
            let launch = move || {
                let words: Vec<Arg<'_>> = words.iter().map(Word::arg).collect();
                copy.launch(grid, &words)
            };

            (kernel.clone(), launch)
        })?;

        ready.ok_or_else(|| {
            PyValueError::new_err(self.spec.error("an array has gaps: tune with a copy()"))
        })
    }

    /// Runs the kernel with copies in the place of arrays whose elements have gaps, and
    /// writes back what it changes.
    #[cold]
    fn launch_dense(&self, py: Python<'_>, grid: [u32; 3], given: &Given<'_>) -> PyResult<()> {
        let mut args = given.args.clone();
        let mut copies = Vec::new();

        for (k, v) in given.args.iter().enumerate() {
            let Ok(array) = v.cast::<Array>() else {
                continue;
            };
            let tensor = array.get().tensor()?;
            if array.get().data(py)?.is_some() {
                continue;
            }

            let copy = run(py, || tensor.copy())?;
            args[k] = Bound::new(py, Array::new(copy.clone()))?.into_any();
            copies.push((k, tensor, copy));
        }

        // Copies cannot show what the kernel writes through another array.
        for (_, tensor, _) in &copies {
            let (memory, ..) = run(py, || tensor.memory())?;
            let same = |v: &&Bound<'_, PyAny>| {
                let other = v.cast::<Array>().ok().and_then(|a| a.get().tensor().ok());
                let other = other.and_then(|t| t.memory().ok());
                other.is_some_and(|(other, ..)| other.overlaps(&memory))
            };

            if given.args.iter().filter(same).count() > 1 {
                return Err(PyValueError::new_err(self.spec.error(
                    "an array with gaps shares its memory with another argument: take a copy()",
                )));
            }
        }

        let types = given.types.clone();
        self.launch(py, grid, &Given { args, types })?;

        run(py, || {
            for (_, tensor, copy) in copies {
                tensor.assign(&copy)?;
            }

            Ok(())
        })
    }

    /// Adds the kernel and parameter to an error.
    #[cold]
    fn about(&self, py: Python<'_>, param: &Param, e: &PyErr) -> PyErr {
        PyValueError::new_err(
            self.spec
                .error(format_args!("`{}`: {}", param.name, e.value(py))),
        )
    }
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

        kernel.launch(py, self.grid, &kernel.bind(args, named)?)
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.grid;

        format!(
            "<yo kernel {} on a grid of {x} x {y} x {z}>",
            self.kernel.get().spec.name
        )
    }
}
