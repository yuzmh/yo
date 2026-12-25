//! Kernels: their parameters and variants.
//!
//! A kernel is compiled for each combination of types, constants and properties of
//! its arrays: a variant.

use std::{
    hash::{Hash, Hasher},
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError},
    time::Instant,
};

use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use rustc_hash::{FxHashMap, FxHasher};
use yo::access;
use yo_yl::{Access, Builder, Flags, Func, ParamKind, Scalar};

use crate::{
    dev::{Device, raise},
    dtype::DType,
    generic::Generics,
    launch::Launcher,
    mem::{Extent, Pointer},
    param::{self, ALIGN, Kind, Param},
    trace::{self, Trace, Untraceable, same},
    variant::{Compiled, Key, Stats, Variant},
};

/// A variant that is looked for.
pub struct Asked<'a, 'py> {
    pub key: &'a Key,
    pub constants: &'a [Bound<'py, PyAny>],
    pub device: &'a yo::Device,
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
#[pyclass(frozen, dict, weakref, module = "yothon.lang")]
pub struct Kernel {
    pub name: String,
    /// The file and line of the function.
    place: String,
    func: Py<PyAny>,
    /// The function with its control flow rewritten, once it is needed.
    rewritten: OnceLock<Py<PyAny>>,
    pub params: Vec<Param>,
    pub generics: Generics,
    math: Flags,
    cache: Mutex<Cache>,
}

/// Makes a kernel from a function.
///
/// Each parameter has an annotation: `yl.ptr(...)` for an array, a type such as
/// `yl.i32` or `yl.scalar(...)` for a number, or `yl.const` for a constant. Types may be
/// type parameters, as in `def add[T](a: yl.ptr(T), b: T)`, and the kernel is compiled
/// for each type that a launch has in their place.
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
        let this = py.import("yothon.lang")?.getattr("kernel")?;
        let options = PyDict::new(py);
        options.set_item("math", math)?;
        let partial = py.import("functools")?.getattr("partial")?;

        return Ok(partial.call((this,), Some(&options))?.unbind());
    };

    // The kernel takes the name and documentation of the function.
    let new = Py::new(py, Kernel::new(func.bind(py), flags)?)?;
    let new = py
        .import("functools")?
        .call_method1("update_wrapper", (new, func))?;

    Ok(new.unbind())
}

impl Kernel {
    fn new(func: &Bound<'_, PyAny>, math: Flags) -> PyResult<Self> {
        let name: String = func.getattr("__name__")?.extract()?;
        let code = func.getattr("__code__")?;
        let file: String = code.getattr("co_filename")?.extract()?;
        let line: u32 = code.getattr("co_firstlineno")?.extract()?;
        let place = format!("{file}:{line}");

        let title = format!("kernel `{name}`, {place}");
        let (params, generics) = param::read(func, &title)?;

        Ok(Self {
            name,
            place,
            func: func.clone().unbind(),
            rewritten: OnceLock::new(),
            params,
            generics,
            math,
            cache: Mutex::default(),
        })
    }

    /// Returns the name and place, which tell the kernel from others.
    pub fn title(&self) -> String {
        format!("{} {}", self.name, self.place)
    }

    pub fn error(&self, text: impl std::fmt::Display) -> String {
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
            .import("yothon.flow")?
            .call_method1("rewrite", (&self.func,))?;

        Ok(self.rewritten.get_or_init(|| new.unbind()))
    }

    /// Finds a variant in the cache.
    fn find(
        &self,
        py: Python<'_>,
        hash: u64,
        asked: &Asked<'_, '_>,
    ) -> PyResult<Option<Arc<Variant>>> {
        // Constants are compared by Python code, which may switch threads or launch
        // this kernel again. The cache must not be locked then.
        let known = self.cache().variants.get(&hash).cloned();

        for v in known.into_iter().flatten() {
            if v.fits(py, asked)? {
                return Ok(Some(v));
            }
        }

        Ok(None)
    }

    /// Finds or compiles a variant.
    pub fn variant(
        &self,
        py: Python<'_>,
        hash: u64,
        asked: &Asked<'_, '_>,
    ) -> PyResult<Arc<Variant>> {
        if let Some(found) = self.find(py, hash, asked)? {
            self.cache().hits += 1;
            return Ok(found);
        }
        self.cache().misses += 1;

        let start = Instant::now();
        let new = Arc::new(self.compile_for(py, asked)?);
        self.cache().seconds += start.elapsed().as_secs_f64();

        // Another thread may have been faster.
        if let Some(found) = self.find(py, hash, asked)? {
            return Ok(found);
        }
        let mut cache = self.cache();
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
            let func = self.generics.specialize(func.bind(py), &asked.key.types)?;

            match self.trace(py, &func, asked, &needs) {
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
        func: &Bound<'_, PyAny>,
        asked: &Asked<'_, '_>,
        needs: &[(usize, Scalar)],
    ) -> PyResult<Trace> {
        let mut t = Trace::new(Builder::new(&self.name), self.math);
        let mut args = Vec::with_capacity(self.params.len());
        let mut names = Vec::new();
        let mut dtypes = asked.key.dtypes.iter();
        let mut constants = asked.constants.iter();

        let picks = &asked.key.types;
        // Vectors consist of several parameters. These come before anything else.
        let mut lanes = Vec::new();

        for param in &self.params {
            let name = &param.name;

            args.push(match &param.kind {
                Kind::Ptr { elem, .. } => {
                    let dtype = *dtypes.next().expect("one for each pointer");
                    let new = yo_yl::Param::ptr(name, dtype.elem, Access::ReadWrite);
                    let count = elem.count(picks);
                    count.map_or(Ok(()), trace::check_lanes)?;
                    names.push(name);

                    let pointer = Pointer {
                        val: t.b.param(new),
                        scope: t.scope(),
                        dtype,
                        lanes: count,
                        extent: Extent::Param(names.len() - 1),
                    };
                    Bound::new(py, pointer)?.into_any()
                }

                Kind::Scalar { elem, range } => {
                    let dtype = elem.dtype(picks);
                    let mut one = |name: &str| {
                        t.b.param(match range.bounds(dtype) {
                            Some((min, max)) => yo_yl::Param::ranged(name, dtype.elem, min, max),
                            None => yo_yl::Param::scalar(name, dtype.elem),
                        })
                    };

                    if let Some(n) = elem.count(picks) {
                        trace::check_lanes(n)?;
                        let vals: Vec<_> = (0..n).map(|k| one(&format!("{name}.{k}"))).collect();
                        lanes.push((args.len(), vals, dtype));

                        py.None().into_bound(py)
                    } else {
                        let v = one(name);
                        Bound::new(py, t.wrap(v, dtype))?.into_any()
                    }
                }

                Kind::Const => constants.next().expect("one for each").clone(),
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

        for (at, vals, dtype) in lanes {
            args[at] = Bound::new(py, t.pack(&vals, dtype)?)?.into_any();
        }

        let args = PyTuple::new(py, args)?;
        let (out, trace) = trace::run(t, || func.call1(args))?;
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

        let contracts = (self.params.iter()).filter_map(|p| match p.kind {
            Kind::Ptr { noalias, align, .. } => Some((noalias, align)),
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

#[pymethods]
impl Kernel {
    /// Returns the kernel with a grid of one to three axes, ready to be launched.
    fn __getitem__(slf: Py<Self>, grid: &Bound<'_, PyAny>) -> PyResult<Launcher> {
        let grid = slf.get().grid(grid)?;

        Ok(Launcher { kernel: slf, grid })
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

        let given = self.bind(args, named)?;
        let mut types = given.types;

        for (param, v) in self.params.iter().zip(&given.args) {
            if let Some(elem) = param.elem() {
                elem.meet_value(&self.generics, &mut types, &param.name, v)?
                    .map_err(|text| PyTypeError::new_err(self.error(text)))?;
            }
        }

        let types = self.types(&types)?;
        let func = self
            .generics
            .specialize(self.rewrite(py)?.bind(py), &types)?;

        func.call1(PyTuple::new(py, given.args)?)
    }

    /// Compiles the kernel for a device before its first launch, and returns the result.
    ///
    /// Keywords give the constants, and the types that the annotations leave open:
    /// `add.compile(dev, x=yl.f32, B=256)`, or `T=yl.f32` for a type parameter. This is
    /// the variant for arrays that do not overlap, and that start at a multiple of 64
    /// bytes.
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
        let mut types = self.generics.unknown();
        let mut used = 0;

        for (name, v) in named.into_iter().flatten() {
            if let Some(k) = self.generics.find(name.extract()?) {
                let pick = self.generics.read(k, &v);
                types[k] = Some(pick.map_err(|text| PyTypeError::new_err(self.error(text)))?);
                used += 1;
            }
        }

        for param in &self.params {
            let v = match named {
                Some(named) => named.get_item(&param.key)?,
                None => None,
            };
            used += usize::from(v.is_some());

            match &param.kind {
                Kind::Ptr { elem, .. } => {
                    let known = &elem.dtypes;
                    let dtype = match (v, elem.guess(&self.generics, &types)) {
                        (Some(v), _) => v.extract::<DType>()?,
                        (None, Some(one)) => one,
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

                    let done =
                        elem.meet(&self.generics, &mut types, &param.name, Some(dtype), None);
                    done.map_err(|text| PyTypeError::new_err(self.error(text)))?;
                    dtypes.push(dtype);
                }

                Kind::Const => {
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
                Kind::Scalar { .. } => {}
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
            types: self.types(&types)?,
            overlap: 0,
            aligned: true,
        };
        key.hash(&mut hasher);

        let asked = Asked {
            key: &key,
            constants: &constants,
            device: &device.0,
        };

        self.compiled(py, self.variant(py, hasher.finish(), &asked)?)
    }

    /// All variants that were compiled so far.
    #[getter]
    fn variants(&self, py: Python<'_>) -> PyResult<Vec<Compiled>> {
        // Python may switch threads while it makes objects, so the cache is not locked.
        let all: Vec<_> = self.cache().variants.values().flatten().cloned().collect();

        all.into_iter().map(|v| self.compiled(py, v)).collect()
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
    fn compiled(&self, py: Python<'_>, variant: Arc<Variant>) -> PyResult<Compiled> {
        let names = (self.params.iter())
            .filter(|p| matches!(p.kind, Kind::Const))
            .map(|p| p.key.clone_ref(py))
            .collect();

        let types = self.generics.dict(py, &variant.key.types)?.unbind();

        Ok(Compiled {
            variant,
            names,
            types,
        })
    }
}
