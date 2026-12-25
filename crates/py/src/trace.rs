//! The kernel that is being traced.
//!
//! While Python runs the body of a kernel, each operation on a traced value appends to
//! the [`Trace`] of this thread. What it refuses becomes an error of Python here, with the
//! place in the source.

use std::cell::RefCell;

use pyo3::{
    create_exception,
    exceptions::{PyBaseException, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyFloat, PyTuple},
};
use yo_lang::{Fault, Operand, Trace};

use crate::{dev::Error, dtype::number, flow::Undefined, val::Value};

create_exception!(
    yothon._yo,
    Untraceable,
    PyBaseException,
    "A traced value steers Python. The kernel is traced again with its control flow rewritten."
);

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

/// Why code of a kernel ends.
pub enum Stop {
    /// It breaks a rule of the language. [`with`] adds the place in the source.
    Fault(Fault),
    /// Python raised an error.
    Raised(PyErr),
}

pub type Res<T> = Result<T, Stop>;

impl From<Fault> for Stop {
    fn from(fault: Fault) -> Self {
        Self::Fault(fault)
    }
}

impl From<PyErr> for Stop {
    fn from(e: PyErr) -> Self {
        Self::Raised(e)
    }
}

/// Outside of the code of a kernel, where there is no place to add.
impl From<Stop> for PyErr {
    fn from(stop: Stop) -> Self {
        match stop {
            Stop::Fault(fault) => raise(fault),
            Stop::Raised(e) => e,
        }
    }
}

/// Returns an error of the language as one of Python.
pub fn raise(fault: Fault) -> PyErr {
    match fault {
        Fault::Type(text) => PyTypeError::new_err(text),
        Fault::Value(text) => PyValueError::new_err(text),
        Fault::Device(text) => Error::new_err(text),
    }
}

/// Returns the file and line of the Python code that runs.
fn place(py: Python<'_>) -> String {
    let find = || -> PyResult<String> {
        let frame = py.import("sys")?.getattr("_getframe")?.call0()?;
        let file: String = (frame.getattr("f_code")?.getattr("co_filename")?).extract()?;
        let line: u32 = frame.getattr("f_lineno")?.extract()?;

        Ok(format!("{file}:{line}"))
    };

    find().unwrap_or_else(|_| "unknown line".into())
}

/// Calls `f` with the kernel under construction. It may run Python code that adds to the
/// same kernel.
pub fn with<T>(py: Python<'_>, f: impl FnOnce(&Trace) -> Res<T>) -> PyResult<T> {
    let trace = TRACE.with_borrow(Clone::clone).ok_or_else(|| {
        PyRuntimeError::new_err("this works only while a kernel is compiled, in its body")
    })?;

    f(&trace).map_err(|stop| match stop {
        Stop::Fault(fault) => {
            let at = |text| format!("kernel `{}`, {}: {text}", trace.name(), place(py));
            raise(fault.map(at))
        }
        Stop::Raised(e) => e,
    })
}

/// Returns the error for Python code that needs the value of something traced. It has
/// the kernel traced again, if there is one.
pub fn untraceable(text: &'static str) -> PyErr {
    if is_active() {
        Untraceable::new_err(text)
    } else {
        PyTypeError::new_err(text)
    }
}

/// Returns whether a kernel is being traced on this thread.
pub fn is_active() -> bool {
    TRACE.with_borrow(Option::is_some)
}

/// Runs Python code that adds to `trace`.
pub fn run<T>(trace: &Trace, f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    /// Brings back the kernel that was traced before, even if `f` panics.
    struct Outer(Option<Trace>);

    impl Drop for Outer {
        fn drop(&mut self) {
            TRACE.set(self.0.take());
        }
    }

    let _outer = Outer(TRACE.replace(Some(trace.clone())));

    f()
}

/// Reads a traced value or a number.
pub fn operand(t: &Trace, obj: &Bound<'_, PyAny>) -> Res<Operand> {
    if let Ok(v) = obj.cast::<Value>() {
        let v = v.get().0;
        t.check(v)?;

        return Ok(v.into());
    }

    if let Some(num) = number(obj)? {
        return Ok(Operand::Num(num));
    }

    Err(no_operand(obj)?.into())
}

/// Reads several traced values and numbers.
pub fn operands<'py>(
    t: &Trace,
    list: impl IntoIterator<Item = Bound<'py, PyAny>>,
) -> Res<Vec<Operand>> {
    list.into_iter().map(|x| operand(t, &x)).collect()
}

/// Returns why an object is neither a traced value nor a number.
pub fn no_operand(obj: &Bound<'_, PyAny>) -> PyResult<Fault> {
    if let Ok(v) = obj.cast::<Undefined>() {
        return Ok(Fault::Value(v.get().0.to_string()));
    }

    Ok(Fault::Type(format!(
        "{} is neither a traced value nor a number",
        obj.get_type().name()?
    )))
}

/// Returns whether an object is the same number or thing as another. Unlike `==` in
/// Python, `1`, `1.0` and `True` differ, as do the zeros of both signs.
pub fn same(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    if a.is(b) {
        return Ok(true);
    }
    if !a.get_type().is(b.get_type()) {
        return Ok(false);
    }

    if let (Ok(a), Ok(b)) = (a.cast::<PyFloat>(), b.cast::<PyFloat>()) {
        return Ok(a.value().to_bits() == b.value().to_bits());
    }

    if let (Ok(a), Ok(b)) = (a.cast::<PyTuple>(), b.cast::<PyTuple>()) {
        if a.len() != b.len() {
            return Ok(false);
        }

        for (x, y) in a.iter().zip(b) {
            if !same(&x, &y)? {
                return Ok(false);
            }
        }

        return Ok(true);
    }

    // Traced values are only the same if they are identical.
    if a.is_instance_of::<Value>() || a.is_instance_of::<PyBool>() {
        return Ok(false);
    }

    a.eq(b)
}
