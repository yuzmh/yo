//! `yothon.tune`, which hands kernels of Python to [`yo::Tuner`].

use std::{
    cell::{Cell, RefCell},
    fmt,
    sync::Arc,
};

use pyo3::{
    exceptions::{PyException, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use yo::{Num, Pick, Tuner};

use crate::{array::Array, dev::raise, dtype::number, kernel::Kernel};

/// A choice for a constant, with the text that tells it from others on disk.
#[derive(Clone)]
struct Choice {
    value: Arc<Py<PyAny>>,
    text: String,
}

impl fmt::Display for Choice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

/// The result of `yothon.tune`.
#[pyclass(frozen, module = "yothon")]
pub struct Tuned {
    /// The fastest constants by name.
    #[pyo3(get)]
    constants: Py<PyDict>,

    /// The time of one launch with them.
    #[pyo3(get)]
    seconds: f64,

    /// All constants that were tried with their times, the fastest first.
    #[pyo3(get)]
    trials: Vec<(Py<PyDict>, f64)>,

    /// Constants with which the kernel failed, with the reason.
    #[pyo3(get)]
    failed: Vec<(Py<PyDict>, String)>,

    /// Whether the result comes from an earlier search.
    #[pyo3(get)]
    remembered: bool,
}

#[pymethods]
impl Tuned {
    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "Tuned(constants={}, seconds={:.3e}, trials={})",
            self.constants.bind(py),
            self.seconds,
            self.trials.len()
        )
    }
}

/// Launches a kernel with different constants, and returns the fastest ones.
///
/// `constants` has the choices for each name. `grid` may be a function of them, as larger
/// groups mostly need fewer of them, and `only` a function that tells which combinations
/// make sense. Up to 64 combinations are all tried. Of more, a search tries those that look
/// good, until nothing is better or `seconds` are over. Each one is measured `repeat`
/// times, and its least time counts, but slow ones are dropped earlier. The kernel writes
/// its results as always.
///
/// The result is kept on disk, and used again for the same kernel, choices and device, and
/// arrays of a similar size. `remember=False` searches again.
///
///     best = yo.tune(add, lambda B: n // B, (a, b, y), B=[64, 128, 256])
///     add[n // best.constants["B"]](a, b, y, **best.constants)
#[pyfunction]
#[pyo3(signature = (kernel, grid, args, *, repeat=5, seconds=10.0, only=None, remember=true, **constants))]
#[expect(
    clippy::too_many_arguments,
    reason = "all but three are options by name"
)]
pub fn tune(
    py: Python<'_>,
    kernel: PyRef<'_, Kernel>,
    grid: &Bound<'_, PyAny>,
    args: &Bound<'_, PyAny>,
    repeat: usize,
    seconds: f64,
    only: Option<&Bound<'_, PyAny>>,
    remember: bool,
    constants: Option<&Bound<'_, PyDict>>,
) -> PyResult<Tuned> {
    if repeat < 1 {
        return Err(PyValueError::new_err("repeat is at least 1"));
    }

    let args = args.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let mut device = None;
    let mut sizes = Vec::new();

    for v in &args {
        if let Ok(array) = v.cast::<Array>() {
            let array = array.get();
            device.get_or_insert_with(|| array.device.clone());
            sizes.push(array.tensor()?.len());
        } else if let Ok(Some(Num::Int(n))) = number(v) {
            sizes.push(usize::try_from(n).unwrap_or(0));
        }
    }

    let device = device
        .ok_or_else(|| PyTypeError::new_err("a launch needs an array, which tells the device"))?;
    let args = PyTuple::new(py, args)?;

    // An error of Python ends the search, if it is no property of one combination.
    let stop: RefCell<Option<PyErr>> = RefCell::new(None);
    let first: RefCell<Option<PyErr>> = RefCell::new(None);
    let fail = |e: PyErr| {
        let text = e.value(py).to_string();
        let slot = if e.is_instance_of::<PyException>(py) {
            &first
        } else {
            &stop
        };
        slot.borrow_mut().get_or_insert(e);

        yo::Error(text)
    };

    let mut tuner = Tuner::new(kernel.title()).rounds(repeat).seconds(seconds);
    tuner = tuner.remember(remember);

    for (name, list) in constants.into_iter().flatten() {
        let mut choices = Vec::new();
        for value in list.try_iter()? {
            let value = value?;
            choices.push(Choice {
                text: value.repr()?.to_string(),
                value: Arc::new(value.unbind()),
            });
        }
        tuner = tuner.axis(&name.extract::<String>()?, choices);
    }

    if let Some(only) = only {
        let stop = &stop;
        tuner = tuner.only(move |pick| {
            let answer = named(py, pick)
                .and_then(|pick| only.call((), Some(&pick)))
                .and_then(|v| v.is_truthy());

            answer.unwrap_or_else(|e| {
                stop.borrow_mut().get_or_insert(e);
                false
            })
        });
    }

    let any = Cell::new(false);
    let build = |pick: &Pick<Choice>| {
        any.set(true);
        if stop.borrow().is_some() {
            return Err(yo::Error::new("the search was stopped"));
        }

        let build = || {
            py.check_signals()?;
            let pick = named(py, pick)?;
            let grid = if grid.is_callable() {
                grid.call((), Some(&pick))?
            } else {
                grid.clone()
            };

            let call = kernel.bind(&args, Some(&pick))?;
            let launch = kernel.prepare(py, kernel.grid(&grid)?, call)?;

            Ok((launch.variant().kernel.clone(), move || {
                py.detach(|| launch.run_general())
            }))
        };

        build().map_err(fail)
    };

    let found = tuner.run(&device, &sizes, build);

    if let Some(e) = stop.borrow_mut().take() {
        return Err(e);
    }
    let found = match (found, first.borrow_mut().take()) {
        (Ok(found), _) => found,
        (Err(_), Some(e)) => return Err(e),
        // Without a choice, `only` left nothing.
        (Err(e), None) if !any.get() => return Err(PyValueError::new_err(e.0)),
        (Err(e), None) => return Err(raise(e)),
    };

    let dict = |pick: &Pick<Choice>| named(py, pick).map(Bound::unbind);
    let trials: PyResult<Vec<_>> = (found.trials.iter())
        .map(|t| Ok((dict(&t.pick)?, t.seconds)))
        .collect();
    let failed: PyResult<Vec<_>> = (found.failed.iter())
        .map(|(pick, e)| Ok((dict(pick)?, e.0.clone())))
        .collect();

    Ok(Tuned {
        constants: dict(found.best())?,
        seconds: found.seconds(),
        trials: trials?,
        failed: failed?,
        remembered: found.is_old,
    })
}

/// Returns constants by name.
fn named<'py>(py: Python<'py>, pick: &Pick<Choice>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (name, choice) in pick.iter() {
        out.set_item(name, choice.value.bind(py))?;
    }

    Ok(out)
}
