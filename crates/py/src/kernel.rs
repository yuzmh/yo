//! Kernels in Python: a function, and the variants that it is compiled to.

use std::{
    fmt,
    sync::{Arc, OnceLock},
};

use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use yo::{Asked, Spec, Variant};
use yo_lang::{Argument, FAST, Fault, Kind, Pick, Trace};
use yo_yl::Flags;

use crate::{
    dev::{self, Device},
    dtype::DType,
    elem::meet,
    generic::{Vars, pick},
    launch::Launcher,
    mem::Pointer,
    param::{self, Slot},
    trace::{self, Res, Untraceable, raise, same},
    val::Value,
    variant::{Compiled, Stats},
};

/// A function that runs on a device. `@yl.kernel` makes one.
///
/// `add[4](a, b, y, B=256)` runs it for a grid of 4 groups, and `add[4, 2]` for one
/// with two axes. A call without a grid, from the body of another kernel, puts the
/// body there.
#[pyclass(frozen, dict, weakref, module = "yothon.lang")]
pub struct Kernel {
    pub spec: Spec<Py<PyAny>>,
    /// One for each parameter.
    pub slots: Vec<Slot>,
    vars: Vars,

    /// The file and line of the function.
    place: String,
    func: Py<PyAny>,
    /// The function with its control flow rewritten, once it is needed.
    rewritten: OnceLock<Py<PyAny>>,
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
        "fast" => FAST,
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
        let found = param::read(func, &title)?;

        Ok(Self {
            spec: Spec::new(&name, title, found.params, found.generics, math),
            slots: found.slots,
            vars: found.vars,
            place,
            func: func.clone().unbind(),
            rewritten: OnceLock::new(),
        })
    }

    /// Returns the name and place, which tell the kernel from others.
    pub fn title(&self) -> String {
        format!("{} {}", self.spec.name, self.place)
    }

    /// Returns a `TypeError` that names the kernel.
    #[cold]
    pub fn wrong(&self, text: impl fmt::Display) -> PyErr {
        PyTypeError::new_err(self.spec.error(text))
    }

    /// Returns the error for what the core refuses.
    #[cold]
    pub fn fail(&self, fault: Fault) -> PyErr {
        raise(fault.map(|text| self.spec.error(text)))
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

    /// Finds or compiles a variant.
    pub fn variant(
        &self,
        py: Python<'_>,
        asked: &Asked,
        constants: &[Bound<'_, PyAny>],
    ) -> PyResult<Arc<Variant<Py<PyAny>>>> {
        let same = |known: &[Py<PyAny>]| {
            for (a, b) in known.iter().zip(constants) {
                // Most are identical, which is fast to see.
                if !a.is(b) && !same(a.bind(py), b)? {
                    return Ok(false);
                }
            }

            Ok(true)
        };

        self.spec
            .variant(asked, same, || self.build(py, asked, constants))
    }

    /// Traces, optimizes and compiles.
    fn build(
        &self,
        py: Python<'_>,
        asked: &Asked,
        constants: &[Bound<'_, PyAny>],
    ) -> PyResult<Variant<Py<PyAny>>> {
        let mut rewritten = self.rewritten.get().is_some();

        // The function runs again if it turns out to have loops of its own.
        let draft = loop {
            let func = if rewritten {
                self.rewrite(py)?
            } else {
                &self.func
            };
            let func = self.vars.specialize(func.bind(py), &asked.key.types)?;

            let draft = self.spec.trace(&asked.key, |t, args| {
                self.run(t, &func, args, constants.iter())
            });
            match draft.map_err(PyErr::from) {
                Err(e) if e.is_instance_of::<Untraceable>(py) && !rewritten => rewritten = true,
                Err(e) if e.is_instance_of::<Untraceable>(py) => {
                    return Err(self.untraceable(py, &e));
                }
                draft => break draft?,
            }
        };

        let kernel = py
            .detach(|| asked.device.compile(&draft.func))
            .map_err(|e| dev::raise(yo::Error(self.spec.error(e))))?;
        let constants = constants.iter().map(|v| v.clone().unbind()).collect();

        Ok(draft.done(asked, constants, kernel))
    }

    /// Runs the function, which adds to a trace.
    fn run<'a, 'py: 'a>(
        &self,
        t: &Trace,
        func: &Bound<'py, PyAny>,
        args: Vec<Argument>,
        mut constants: impl Iterator<Item = &'a Bound<'py, PyAny>>,
    ) -> Res<()> {
        let py = func.py();

        let object = |arg| {
            Ok(match arg {
                Argument::Pointer(p) => Bound::new(py, Pointer(p))?.into_any(),
                Argument::Value(v) => Bound::new(py, Value(v))?.into_any(),
                Argument::Const => constants.next().expect("one for each").clone(),
            })
        };
        let args: Vec<_> = args.into_iter().map(object).collect::<PyResult<_>>()?;

        let args = PyTuple::new(py, args)?;
        let out = trace::run(t, || func.call1(args))?;
        if !out.is_none() {
            let text = "a kernel returns nothing: store the results in an array";
            return Err(self.wrong(text).into());
        }

        Ok(())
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

        PyTypeError::new_err(format!(
            "kernel `{}`, {place}: {}",
            self.spec.name,
            e.value(py)
        ))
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
            return Err(self.wrong(format_args!(
                "say how many groups run: {0}[4](...)",
                self.spec.name
            )));
        }

        let given = self.bind(args, named)?;
        let generics = &self.spec.generics;
        let mut types = given.types;

        for (param, v) in self.spec.params.iter().zip(&given.args) {
            if let Some(elem) = param.kind.elem() {
                meet(elem, generics, &mut types, &param.name, v)?
                    .map_err(|text| self.wrong(text))?;
            }
        }

        let types = generics.finish(&types).map_err(|text| self.wrong(text))?;
        let func = self.vars.specialize(self.rewrite(py)?.bind(py), &types)?;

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
        let generics = &self.spec.generics;
        let mut types = generics.unknown();
        let mut used = 0;

        for (name, v) in named.into_iter().flatten() {
            if let Some(k) = generics.find(name.extract()?) {
                types[k] = Some(self.pick(k, &v)?);
                used += 1;
            }
        }

        let mut reader = self.spec.read(types);
        let mut constants = Vec::new();

        for (param, slot) in self.spec.params.iter().zip(&self.slots) {
            let v = match named {
                Some(named) => named.get_item(&slot.key)?,
                None => None,
            };
            used += usize::from(v.is_some());

            match &param.kind {
                Kind::Ptr { elem, .. } => {
                    let dtype = (v.as_ref())
                        .map(|v| v.extract().map(DType::core))
                        .transpose()?;
                    reader
                        .plan(&param.name, elem, dtype)
                        .map_err(|e| self.fail(e))?;
                }

                Kind::Const => {
                    let default = || slot.default.as_ref().map(|v| v.bind(py).clone());
                    let v = v.or_else(default).ok_or_else(|| {
                        self.wrong(format_args!("the constant `{}` is missing", param.name))
                    })?;

                    reader.constant(v.hash()? as u64);
                    constants.push(v);
                }

                // Tuning passes all arguments that it has.
                Kind::Scalar { .. } => {}
            }
        }

        if let Some(named) = named
            && used != named.len()
        {
            return Err(self.wrong(format_args!(
                "{} names a parameter that does not exist",
                named.keys()
            )));
        }

        let asked = reader.ahead(&device.0).map_err(|e| self.fail(e))?;

        self.compiled(py, self.variant(py, &asked, &constants)?)
    }

    /// All variants that were compiled so far.
    #[getter]
    fn variants(&self, py: Python<'_>) -> PyResult<Vec<Compiled>> {
        let all = self.spec.variants();

        all.into_iter().map(|v| self.compiled(py, v)).collect()
    }

    /// How often a launch found its variant, and how long compilation took.
    #[getter]
    fn stats(&self) -> Stats {
        Stats(self.spec.stats())
    }

    /// Forgets all variants and the statistics.
    fn clear(&self) {
        self.spec.clear();
    }

    fn __repr__(&self) -> String {
        format!("<yo kernel {} at {}>", self.spec.name, self.place)
    }
}

impl Kernel {
    /// Reads what stands for a type parameter.
    pub fn pick(&self, k: usize, v: &Bound<'_, PyAny>) -> PyResult<Pick> {
        pick(&self.spec.generics.0[k], v).map_err(|text| self.wrong(text))
    }

    fn compiled(&self, py: Python<'_>, variant: Arc<Variant<Py<PyAny>>>) -> PyResult<Compiled> {
        let names = (self.spec.params.iter().zip(&self.slots))
            .filter(|(p, _)| matches!(p.kind, Kind::Const))
            .map(|(_, slot)| slot.key.clone_ref(py))
            .collect();

        let types = self.vars.dict(py, &variant.key.types)?.unbind();

        Ok(Compiled {
            variant,
            names,
            types,
        })
    }
}
