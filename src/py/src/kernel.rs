//! Kernels: their parameters, variants and launches.
//!
//! A kernel is compiled for each combination of types, constants and properties of
//! its arrays: a variant. [`Kernel::launch`] is the path that has to be fast. It
//! reads the arguments once, builds a [`Key`] from them, and finds the variant by its
//! hash.

use std::{
    hash::{Hash, Hasher},
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError},
    time::Instant,
};

use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyString, PyTuple},
};
use rustc_hash::{FxHashMap, FxHasher};
use yo::{Arg, access, overlaps};
use yo_yl::{Access, Builder, Flags, Func, ParamKind, Scalar};

use crate::{
    array::{Array, Device, raise},
    dtype::{DType, Num},
    mem::{Extent, Pointer},
    trace::{self, Trace, Untraceable, same},
};

/// The alignment that a variant may rely on if all arrays have it.
const ALIGN: u64 = 64;

/// What the annotation of a parameter says. `yl.ptr`, `yl.scalar` and `yl.const` make
/// one.
#[pyclass(frozen, module = "yo.lang", from_py_object)]
#[derive(Clone, Debug)]
pub enum Contract {
    /// An array, with the types that it may have, or none for all.
    Ptr {
        dtypes: Vec<DType>,
        noalias: bool,
        align: u32,
    },
    /// A number that each launch gives.
    Scalar {
        dtype: DType,
        range: Option<(i64, i64)>,
    },
    /// An object that is known while the kernel is compiled.
    Const {},
}

#[pymethods]
impl Contract {
    fn __repr__(&self) -> String {
        match self {
            Self::Ptr { dtypes, .. } => {
                let names: Vec<_> = dtypes.iter().map(|d| format!("yl.{}", d.name())).collect();
                format!("yl.ptr({})", names.join(", "))
            }
            Self::Scalar { dtype, .. } => format!("yl.scalar(yl.{})", dtype.name()),
            Self::Const {} => "yl.const".into(),
        }
    }
}

/// The parameter is an array on the device.
///
/// It accepts arrays of the given types, or of every type without any. The kernel is
/// compiled for each. `noalias=True` states that the kernel writes no memory that
/// this and another parameter share, and `align=64` that the first element is
/// aligned to so many bytes. Launches check both.
#[pyfunction]
#[pyo3(signature = (*dtypes, noalias=false, align=1))]
pub fn ptr(dtypes: Vec<DType>, noalias: bool, align: u32) -> PyResult<Contract> {
    if !align.is_power_of_two() || u64::from(align) > ALIGN {
        return Err(PyValueError::new_err(format!(
            "arrays are aligned to 1, 2, 4, ... or {ALIGN} bytes, not {align}"
        )));
    }

    Ok(Contract::Ptr {
        dtypes,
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

    Ok(Contract::Scalar { dtype, range })
}

/// One parameter of a kernel.
struct Param {
    name: String,
    /// The name as Python has it, which keywords are compared with.
    key: Py<PyString>,
    contract: Contract,
    default: Option<Py<PyAny>>,
}

/// What a variant is compiled for, apart from the device and constants.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    dtypes: Vec<DType>,
    /// Pairs of arrays that overlap, as [`overlaps`] gives them.
    overlap: u64,
    /// All arrays are aligned to [`ALIGN`].
    aligned: bool,
}

/// A compiled kernel for one key.
struct Variant {
    key: Key,
    constants: Vec<Py<PyAny>>,
    device: yo::Device,
    kernel: Arc<yo::Kernel>,

    /// The greatest number of indices that a group owns along each axis.
    spans: [u32; 3],

    /// The arrays whose extents follow the arguments, by their position among them.
    extents: Vec<usize>,
}

impl Variant {
    fn fits(&self, py: Python<'_>, asked: &Asked<'_, '_>) -> PyResult<bool> {
        if self.key != *asked.key || !self.device.is(asked.device) {
            return Ok(false);
        }

        for (a, b) in self.constants.iter().zip(asked.constants) {
            if !same(a.bind(py), b)? {
                return Ok(false);
            }
        }

        Ok(true)
    }
}

/// A variant that is looked for.
struct Asked<'a, 'py> {
    key: &'a Key,
    constants: &'a [Bound<'py, PyAny>],
    device: &'a yo::Device,
}

#[derive(Default)]
struct Cache {
    /// Variants by the hash of the key and constants.
    variants: FxHashMap<u64, Vec<Arc<Variant>>>,
    hits: u64,
    misses: u64,
    seconds: f64,
}

/// A function that runs on a device. `@yl.kernel` makes one.
///
/// `add[4](a, b, y, B=256)` runs it for a grid of 4 groups, and `add[4, 2]` for one
/// with two axes. A call without a grid, from the body of another kernel, puts the
/// body there.
#[pyclass(frozen, weakref, module = "yo.lang")]
pub struct Kernel {
    name: String,
    /// The file and line of the function.
    place: String,
    func: Py<PyAny>,
    /// The function with its control flow rewritten, once it is needed.
    rewritten: OnceLock<Py<PyAny>>,
    params: Vec<Param>,
    math: Flags,
    cache: Mutex<Cache>,
}

/// Makes a kernel from a function.
///
/// Each parameter has an annotation: `yl.ptr(...)` for an array, a type such as
/// `yl.i32` or `yl.scalar(...)` for a number, or `yl.const` for a constant.
///
/// `math="fast"` permits to regroup sums and products, to round once where the
/// program rounds twice, to ignore the sign of zero, and to approximate functions
/// other than powers. NaN and infinity keep their meaning.
#[pyfunction]
#[pyo3(signature = (func=None, *, math="strict"))]
pub fn kernel(py: Python<'_>, func: Option<Py<PyAny>>, math: &str) -> PyResult<Py<PyAny>> {
    let flags = match math {
        "strict" => Flags::NONE,
        "fast" => Flags::NSZ | Flags::ARCP | Flags::CONTRACT | Flags::REASSOC | Flags::AFN,
        _ => return Err(PyValueError::new_err("math is \"strict\" or \"fast\"")),
    };

    let Some(func) = func else {
        let this = py.import("yo.lang")?.getattr("kernel")?;
        let options = PyDict::new(py);
        options.set_item("math", math)?;
        let partial = py.import("functools")?.getattr("partial")?;

        return Ok(partial.call((this,), Some(&options))?.unbind());
    };

    Ok(Py::new(py, Kernel::new(func.bind(py), flags)?)?.into_any())
}

impl Kernel {
    fn new(func: &Bound<'_, PyAny>, math: Flags) -> PyResult<Self> {
        let py = func.py();
        let name: String = func.getattr("__name__")?.extract()?;
        let code = func.getattr("__code__")?;
        let file: String = code.getattr("co_filename")?.extract()?;
        let line: u32 = code.getattr("co_firstlineno")?.extract()?;
        let place = format!("{file}:{line}");

        let inspect = py.import("inspect")?;
        let options = PyDict::new(py);
        options.set_item("eval_str", true)?;
        let signature = inspect.call_method("signature", (func,), Some(&options))?;
        let empty = inspect.getattr("Parameter")?.getattr("empty")?;
        let mut params = Vec::new();

        for p in signature
            .getattr("parameters")?
            .call_method0("values")?
            .try_iter()?
        {
            let p = p?;
            let key = p.getattr("name")?.cast_into::<PyString>()?;
            let text: String = key.extract()?;
            let kind: String = p.getattr("kind")?.getattr("name")?.extract()?;
            let note = p.getattr("annotation")?;
            let default = p.getattr("default")?;

            let contract = if kind.starts_with("VAR") || kind == "POSITIONAL_ONLY" {
                None
            } else if let Ok(dtype) = note.extract::<DType>() {
                Some(Contract::Scalar { dtype, range: None })
            } else {
                note.extract::<Contract>().ok()
            };
            let Some(contract) = contract else {
                return Err(PyTypeError::new_err(format!(
                    "kernel `{name}`, {place}: the parameter `{text}` needs an annotation: \
                     yl.ptr(...), a type such as yl.i32, yl.scalar(...) or yl.const"
                )));
            };

            params.push(Param {
                name: text,
                key: key.unbind(),
                contract,
                default: (!default.is(&empty)).then(|| default.unbind()),
            });
        }

        Ok(Self {
            name,
            place,
            func: func.clone().unbind(),
            rewritten: OnceLock::new(),
            params,
            math,
            cache: Mutex::default(),
        })
    }

    fn error(&self, text: impl std::fmt::Display) -> String {
        format!("kernel `{}`, {}: {text}", self.name, self.place)
    }

    fn cache(&self) -> MutexGuard<'_, Cache> {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns the function with run-time loops and conditions rewritten.
    fn rewrite(&self, py: Python<'_>) -> PyResult<&Py<PyAny>> {
        if let Some(func) = self.rewritten.get() {
            return Ok(func);
        }

        let new = py
            .import("yo.flow")?
            .call_method1("rewrite", (&self.func,))?;

        Ok(self.rewritten.get_or_init(|| new.unbind()))
    }

    /// Returns the argument of each parameter in order, with defaults in the gaps.
    fn bind<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        named: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let py = args.py();
        let fail = |text: String| Err(PyTypeError::new_err(self.error(text)));
        if args.len() > self.params.len() {
            return fail(format!(
                "takes {} arguments, not {}",
                self.params.len(),
                args.len()
            ));
        }

        let mut slots: Vec<Option<Bound<'py, PyAny>>> = Vec::with_capacity(self.params.len());
        slots.extend(args.iter().map(Some));
        slots.resize(self.params.len(), None);

        for (name, value) in named.into_iter().flatten() {
            // Python makes equal keywords identical as a rule.
            let known = (self.params.iter()).position(|p| name.is(&p.key));
            let known = match known {
                Some(k) => Some(k),
                None => {
                    let text: String = name.extract()?;
                    self.params.iter().position(|p| p.name == text)
                }
            };

            let Some(k) = known else {
                return fail(format!("there is no parameter `{name}`"));
            };
            if slots[k].replace(value).is_some() {
                return fail(format!("`{name}` is given twice"));
            }
        }

        let mut out = Vec::with_capacity(slots.len());
        for (slot, param) in slots.into_iter().zip(&self.params) {
            let default = || param.default.as_ref().map(|v| v.bind(py).clone());
            let Some(v) = slot.or_else(default) else {
                return fail(format!("the argument `{}` is missing", param.name));
            };
            out.push(v);
        }

        Ok(out)
    }

    /// Returns the bits of a number that a launch gives.
    fn number(&self, param: &Param, v: &Bound<'_, PyAny>) -> PyResult<u64> {
        let Contract::Scalar { dtype, range } = param.contract else {
            unreachable!("only numbers get here");
        };
        let wrong = |text: String| self.error(format_args!("`{}`: {text}", param.name));

        let Some(num) = Num::read(v)? else {
            return Err(PyTypeError::new_err(wrong(format!(
                "{} is no number",
                v.get_type()
            ))));
        };
        if let (Num::Int(v), Some((min, max))) = (num, range)
            && !(i128::from(min)..=i128::from(max)).contains(&v)
        {
            return Err(PyValueError::new_err(wrong(format!(
                "{v} is not from {min} to {max}"
            ))));
        }

        dtype.bits(num).map_err(|text| match num {
            Num::Real(_) => PyTypeError::new_err(wrong(text)),
            _ => PyOverflowError::new_err(wrong(text)),
        })
    }

    /// Runs the kernel. Everything that the device could trip over is checked here
    /// and in [`yo::Kernel::launch`].
    fn launch(
        &self,
        py: Python<'_>,
        grid: [u32; 3],
        args: &Bound<'_, PyTuple>,
        named: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let given = self.bind(args, named)?;

        // Each array is held until the launch is over, even if another thread frees it.
        let mut arrays: Vec<yo::Array> = Vec::with_capacity(given.len());
        let mut dtypes = Vec::with_capacity(given.len());
        let mut constants = Vec::new();
        let mut device: Option<yo::Device> = None;
        let mut aligned = true;
        let mut hasher = FxHasher::default();

        for (param, v) in self.params.iter().zip(&given) {
            match &param.contract {
                Contract::Ptr { dtypes: known, .. } => {
                    let array = self.array(param, known, v)?;
                    let data = array.data().map_err(|e| self.about(py, param, &e))?;

                    if !device
                        .get_or_insert_with(|| array.device.clone())
                        .is(&array.device)
                    {
                        return Err(PyValueError::new_err(
                            self.error(format_args!("`{}` is on another device", param.name)),
                        ));
                    }

                    aligned &= data.addr().is_multiple_of(ALIGN);
                    dtypes.push(array.dtype);
                    arrays.push(data);
                }

                Contract::Const {} => {
                    hasher.write_isize(v.hash()?);
                    constants.push(v.clone());
                }

                Contract::Scalar { .. } => {}
            }
        }

        let device = device.ok_or_else(|| {
            PyTypeError::new_err(self.error("a launch needs an array, which tells the device"))
        })?;
        let key = Key {
            dtypes,
            overlap: overlaps(arrays.iter()),
            aligned,
        };
        key.hash(&mut hasher);

        let asked = Asked {
            key: &key,
            constants: &constants,
            device: &device,
        };
        let variant = self.variant(py, hasher.finish(), &asked)?;

        for (n, span) in grid.into_iter().zip(variant.spans) {
            if u64::from(n) * u64::from(span) > i32::MAX as u64 {
                return Err(PyValueError::new_err(self.error(format_args!(
                    "{n} groups with {span} indices each have more than 2^31 - 1"
                ))));
            }
        }

        let mut rest = arrays.iter();
        let mut words = Vec::with_capacity(given.len() + variant.extents.len());

        for (param, v) in self.params.iter().zip(&given) {
            match param.contract {
                Contract::Ptr { .. } => {
                    words.push(Arg::Array(rest.next().expect("one for each pointer")));
                }
                Contract::Scalar { .. } => words.push(Arg::Bits(self.number(param, v)?)),
                Contract::Const {} => {}
            }
        }
        for &k in &variant.extents {
            words.push(Arg::Bits(arrays[k].len() as u64));
        }

        py.detach(|| variant.kernel.launch(grid, &words))
            .map_err(|e| raise(yo::Error(self.error(e))))
    }

    fn array<'a>(
        &self,
        param: &Param,
        known: &[DType],
        v: &'a Bound<'_, PyAny>,
    ) -> PyResult<&'a Array> {
        let wrong = |text: String| PyTypeError::new_err(self.error(text));

        let array = v.cast::<Array>().map_err(|_| {
            let kind = v.get_type();
            wrong(format!("`{}` takes a yo.Array, not {kind}", param.name))
        })?;
        let array = array.get();

        if !known.is_empty() && !known.contains(&array.dtype) {
            let names: Vec<&str> = known.iter().map(|d| d.name()).collect();
            return Err(wrong(format!(
                "`{}` takes {}, not {}",
                param.name,
                names.join(" or "),
                array.dtype.name()
            )));
        }

        Ok(array)
    }

    /// Adds the kernel and parameter to an error.
    #[cold]
    fn about(&self, py: Python<'_>, param: &Param, e: &PyErr) -> PyErr {
        PyValueError::new_err(self.error(format_args!("`{}`: {}", param.name, e.value(py))))
    }

    /// Finds or compiles a variant.
    fn variant(&self, py: Python<'_>, hash: u64, asked: &Asked<'_, '_>) -> PyResult<Arc<Variant>> {
        let mut cache = self.cache();
        if let Some(found) = find(py, &cache, hash, asked)? {
            cache.hits += 1;
            return Ok(found);
        }
        cache.misses += 1;
        drop(cache);

        let start = Instant::now();
        let new = Arc::new(self.compile_for(py, asked)?);

        let mut cache = self.cache();
        cache.seconds += start.elapsed().as_secs_f64();
        // Another thread may have been faster.
        if let Some(found) = find(py, &cache, hash, asked)? {
            return Ok(found);
        }
        cache.variants.entry(hash).or_default().push(new.clone());

        Ok(new)
    }

    /// Traces, optimizes and compiles.
    fn compile_for(&self, py: Python<'_>, asked: &Asked<'_, '_>) -> PyResult<Variant> {
        let mut rewritten = self.rewritten.get().is_some();
        let mut needs = Vec::new();

        // A second trace is needed if the kernel turns out to have loops of its own,
        // or to ask for extents, since parameters come before anything else.
        let trace = loop {
            let func = if rewritten {
                self.rewrite(py)?
            } else {
                &self.func
            };

            match self.trace(py, func, asked, &needs) {
                Err(e) if e.is_instance_of::<Untraceable>(py) && !rewritten => rewritten = true,
                Err(e) if e.is_instance_of::<Untraceable>(py) => {
                    return Err(self.untraceable(py, &e));
                }
                Err(e) => return Err(e),
                Ok(trace) if trace.missing.is_empty() => break trace,
                Ok(trace) => needs.extend(trace.missing),
            }
        };

        let spans = trace.spans;
        let func = self.promise(trace.b.finish(), asked.key);
        let kernel = py.detach(|| asked.device.compile(&func));

        Ok(Variant {
            key: asked.key.clone(),
            constants: asked.constants.iter().map(|v| v.clone().unbind()).collect(),
            device: asked.device.clone(),
            kernel: kernel.map_err(|e| raise(yo::Error(self.error(e))))?,
            spans,
            extents: needs.into_iter().map(|(k, _)| k).collect(),
        })
    }

    /// Runs the function once. `needs` lists the arrays whose extents are parameters,
    /// and their types.
    fn trace(
        &self,
        py: Python<'_>,
        func: &Py<PyAny>,
        asked: &Asked<'_, '_>,
        needs: &[(usize, Scalar)],
    ) -> PyResult<Trace> {
        let mut t = Trace::new(Builder::new(&self.name), self.math);
        let mut args = Vec::with_capacity(self.params.len());
        let mut names = Vec::new();
        let mut dtypes = asked.key.dtypes.iter();
        let mut constants = asked.constants.iter();

        for param in &self.params {
            let name = &param.name;

            args.push(match &param.contract {
                Contract::Ptr { .. } => {
                    let dtype = *dtypes.next().expect("one for each pointer");
                    let new = yo_yl::Param::ptr(name, dtype.elem, Access::ReadWrite);
                    names.push(name);

                    let pointer = Pointer {
                        val: t.b.param(new),
                        scope: t.scope(),
                        dtype,
                        extent: Extent::Param(names.len() - 1),
                    };
                    Bound::new(py, pointer)?.into_any()
                }

                Contract::Scalar { dtype, range } => {
                    let new = match range {
                        Some((min, max)) => yo_yl::Param::ranged(name, dtype.elem, *min, *max),
                        None => yo_yl::Param::scalar(name, dtype.elem),
                    };
                    let v = t.b.param(new);
                    Bound::new(py, t.wrap(v, *dtype))?.into_any()
                }

                Contract::Const {} => constants.next().expect("one for each").clone(),
            });
        }

        for &(k, elem) in needs {
            let max = if elem == Scalar::I32 {
                i64::from(i32::MAX)
            } else {
                i64::MAX
            };
            let name = format!("{}.size", names[k]);
            let v = t.b.param(yo_yl::Param::ranged(&name, elem, 0, max));
            t.extents.push((k, elem, v));
        }

        let args = PyTuple::new(py, args)?;
        let (out, trace) = trace::run(t, || func.bind(py).call1(args))?;
        if !out.is_none() {
            return Err(PyTypeError::new_err(
                self.error("a kernel returns nothing: store the results in an array"),
            ));
        }

        Ok(trace)
    }

    /// Writes into the parameters what the launch guarantees.
    fn promise(&self, mut func: Func, key: &Key) -> Func {
        let uses = access(&func);
        let pointers: Vec<usize> = (0..func.params.len())
            .filter(|&k| matches!(func.params[k].kind, ParamKind::Ptr { .. }))
            .collect();
        let reads = |k: usize| matches!(uses[pointers[k]], None | Some(Access::Read));

        // Pointers that share memory which the kernel writes.
        let mut shares = vec![false; pointers.len()];
        for j in 0..pointers.len() {
            for i in 0..j {
                let bit = j * (j - 1) / 2 + i;
                let overlap = key.overlap == u64::MAX || bit < 64 && key.overlap >> bit & 1 == 1;

                if overlap && !(reads(i) && reads(j)) {
                    shares[i] = true;
                    shares[j] = true;
                }
            }
        }

        let contracts = (self.params.iter()).filter_map(|p| match p.contract {
            Contract::Ptr { noalias, align, .. } => Some((noalias, align)),
            _ => None,
        });

        for (k, (stated, least)) in contracts.enumerate() {
            let at = pointers[k];
            let bits = func.params[at].elem.bits();
            // Elements of less than a byte are read through words.
            let own = if bits < 8 { 4 } else { bits / 8 };

            func.params[at].kind = ParamKind::Ptr {
                access: uses[at].unwrap_or(Access::Read),
                noalias: stated || !shares[k],
                align: if key.aligned {
                    ALIGN as u32
                } else {
                    own.max(least)
                },
            };
        }

        func
    }

    /// Returns the error for control flow that cannot be traced, with its place.
    fn untraceable(&self, py: Python<'_>, e: &PyErr) -> PyErr {
        let line = || -> PyResult<String> {
            let mut at = e.traceback(py).map(Bound::into_any);
            let mut place = self.place.clone();

            while let Some(tb) = at {
                let code = tb.getattr("tb_frame")?.getattr("f_code")?;
                let file: String = code.getattr("co_filename")?.extract()?;
                place = format!("{file}:{}", tb.getattr("tb_lineno")?);

                let next = tb.getattr("tb_next")?;
                at = (!next.is_none()).then_some(next);
            }

            Ok(place)
        };
        let place = line().unwrap_or_else(|_| self.place.clone());

        PyTypeError::new_err(format!("kernel `{}`, {place}: {}", self.name, e.value(py)))
    }
}

fn find(
    py: Python<'_>,
    cache: &Cache,
    hash: u64,
    asked: &Asked<'_, '_>,
) -> PyResult<Option<Arc<Variant>>> {
    for v in cache.variants.get(&hash).into_iter().flatten() {
        if v.fits(py, asked)? {
            return Ok(Some(v.clone()));
        }
    }

    Ok(None)
}

#[pymethods]
impl Kernel {
    /// The name of the function.
    #[getter(__name__)]
    fn name(&self) -> &str {
        &self.name
    }

    /// The function.
    #[getter]
    fn __wrapped__(&self, py: Python<'_>) -> Py<PyAny> {
        self.func.clone_ref(py)
    }

    #[getter]
    fn __doc__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.func.getattr(py, "__doc__")
    }

    /// Returns the kernel with a grid of one to three axes, ready to be launched.
    fn __getitem__(slf: Py<Self>, grid: &Bound<'_, PyAny>) -> PyResult<Launcher> {
        let one = |v: &Bound<'_, PyAny>| {
            v.extract::<u32>()
                .ok()
                .filter(|&n| n <= i32::MAX as u32)
                .ok_or_else(|| {
                    PyValueError::new_err(slf.get().error(format_args!(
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

        Ok(Launcher {
            kernel: slf,
            grid: out,
        })
    }

    /// Puts the body into the kernel that is being compiled.
    #[pyo3(signature = (*args, **named))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        named: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !trace::is_active() {
            return Err(PyTypeError::new_err(self.error(format_args!(
                "say how many groups run: {0}[4](...)",
                self.name
            ))));
        }

        let args = PyTuple::new(py, self.bind(args, named)?)?;

        self.rewrite(py)?.bind(py).call1(args)
    }

    /// Compiles the kernel for a device before its first launch, and returns the result.
    ///
    /// Keywords give the constants, and the types of arrays that the annotations
    /// leave open: `add.compile(dev, x=yl.f32, B=256)`. This is the variant for arrays
    /// that do not overlap, and that start at a multiple of 64 bytes.
    #[pyo3(signature = (device, /, **named))]
    fn compile(
        &self,
        py: Python<'_>,
        device: &Device,
        named: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Compiled> {
        let mut dtypes = Vec::new();
        let mut constants = Vec::new();
        let mut hasher = FxHasher::default();
        let mut used = 0;

        for param in &self.params {
            let v = match named {
                Some(named) => named.get_item(&param.key)?,
                None => None,
            };
            used += usize::from(v.is_some());

            match &param.contract {
                Contract::Ptr { dtypes: known, .. } => {
                    let dtype = match (v, &known[..]) {
                        (Some(v), _) => v.extract::<DType>()?,
                        (None, [one]) => *one,
                        _ => {
                            return Err(PyTypeError::new_err(self.error(format_args!(
                                "give the type of `{0}`: compile(device, {0}=yl.f32)",
                                param.name
                            ))));
                        }
                    };
                    if !known.is_empty() && !known.contains(&dtype) {
                        return Err(PyTypeError::new_err(self.error(format_args!(
                            "`{}` does not take {}",
                            param.name,
                            dtype.name()
                        ))));
                    }

                    dtypes.push(dtype);
                }

                Contract::Const {} => {
                    let default = || param.default.as_ref().map(|v| v.bind(py).clone());
                    let v = v.or_else(default).ok_or_else(|| {
                        PyTypeError::new_err(
                            self.error(format_args!("the constant `{}` is missing", param.name)),
                        )
                    })?;

                    hasher.write_isize(v.hash()?);
                    constants.push(v);
                }

                // Tuning passes all arguments that it has.
                Contract::Scalar { .. } => {}
            }
        }
        if let Some(named) = named
            && used != named.len()
        {
            return Err(PyTypeError::new_err(self.error(format_args!(
                "{} names a parameter that does not exist",
                named.keys()
            ))));
        }

        let key = Key {
            dtypes,
            overlap: 0,
            aligned: true,
        };
        key.hash(&mut hasher);

        let asked = Asked {
            key: &key,
            constants: &constants,
            device: &device.0,
        };

        Ok(self.compiled(py, self.variant(py, hasher.finish(), &asked)?))
    }

    /// All variants that were compiled so far.
    #[getter]
    fn variants(&self, py: Python<'_>) -> Vec<Compiled> {
        let cache = self.cache();
        let all = cache.variants.values().flatten();

        all.map(|v| self.compiled(py, v.clone())).collect()
    }

    /// How often a launch found its variant, and how long compilation took.
    #[getter]
    fn stats(&self) -> Stats {
        let cache = self.cache();

        Stats {
            hits: cache.hits,
            misses: cache.misses,
            variants: cache.variants.values().map(Vec::len).sum(),
            seconds: cache.seconds,
        }
    }

    /// Forgets all variants and the statistics.
    fn clear(&self) {
        let old = std::mem::take(&mut *self.cache());
        drop(old);
    }

    fn __repr__(&self) -> String {
        format!("<yo kernel {} at {}>", self.name, self.place)
    }
}

impl Kernel {
    fn compiled(&self, py: Python<'_>, variant: Arc<Variant>) -> Compiled {
        let names = (self.params.iter())
            .filter(|p| matches!(p.contract, Contract::Const {}))
            .map(|p| p.key.clone_ref(py))
            .collect();

        Compiled { variant, names }
    }
}

/// A kernel with a grid.
#[pyclass(frozen, module = "yo.lang")]
pub struct Launcher {
    kernel: Py<Kernel>,
    grid: [u32; 3],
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
        self.kernel.get().launch(py, self.grid, args, named)
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.grid;

        format!(
            "<yo kernel {} on a grid of {x} x {y} x {z}>",
            self.kernel.get().name
        )
    }
}

/// A variant of a kernel, to look at.
#[pyclass(frozen, module = "yo.lang")]
pub struct Compiled {
    variant: Arc<Variant>,
    /// The names of the constants.
    names: Vec<Py<PyString>>,
}

#[pymethods]
impl Compiled {
    /// The kernel in Yolang, as it was traced.
    #[getter]
    fn yl(&self) -> String {
        self.variant.kernel.source().to_string()
    }

    /// The kernel in Yolang after optimization for the device.
    #[getter]
    fn opt(&self) -> String {
        self.variant.kernel.func().to_string()
    }

    /// The assembly, or what the device has in its place.
    #[getter]
    fn asm(&self, py: Python<'_>) -> String {
        py.detach(|| self.variant.kernel.text())
    }

    /// The size of the code in bytes.
    #[getter]
    fn size(&self) -> usize {
        self.variant.kernel.bytes()
    }

    /// The device.
    #[getter]
    fn device(&self) -> Device {
        Device(self.variant.device.clone())
    }

    /// The constants by name.
    #[getter]
    fn constants<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, v) in self.names.iter().zip(&self.variant.constants) {
            out.set_item(name, v)?;
        }

        Ok(out)
    }

    /// The types of the arrays in order.
    #[getter]
    fn dtypes(&self) -> Vec<DType> {
        self.variant.key.dtypes.clone()
    }

    /// Whether the arrays may share memory that the kernel writes.
    #[getter]
    fn overlap(&self) -> bool {
        self.variant.key.overlap != 0
    }

    /// Whether all arrays start at a multiple of 64 bytes.
    #[getter]
    fn aligned(&self) -> bool {
        self.variant.key.aligned
    }

    /// Whether groups that are inside of all bounds run a version without checks.
    #[getter]
    fn versioned(&self) -> bool {
        self.variant.kernel.report().versioned
    }

    /// Whether elements of less than a byte are computed many at once, in words.
    #[getter]
    fn packed(&self) -> bool {
        self.variant.kernel.report().packed
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "<{} for {} with {}>",
            self.variant.kernel.source().name,
            self.variant.device.name(),
            self.constants(py)?
        ))
    }
}

/// What the cache of a kernel did.
#[pyclass(frozen, get_all, module = "yo.lang")]
pub struct Stats {
    /// Launches that found their variant.
    hits: u64,
    /// Variants that had to be compiled.
    misses: u64,
    /// Variants that exist.
    variants: usize,
    /// The time spent on compilation.
    seconds: f64,
}

#[pymethods]
impl Stats {
    fn __repr__(&self) -> String {
        format!(
            "Stats(hits={}, misses={}, variants={}, seconds={:.3})",
            self.hits, self.misses, self.variants, self.seconds
        )
    }
}
