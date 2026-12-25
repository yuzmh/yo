//! Loops and conditions that run with the kernel.
//!
//! Python cannot trace an `if` on a value that only the kernel knows. So
//! `yothon/flow.py` rewrites the statements of such a kernel into calls of the functions
//! here. Each gets the blocks as Python functions, which take the variables that the
//! blocks assign, and return their new values:
//!
//! ```python
//! def body(k, s):          # for k in yl.loop(n):
//!     s = s + a[k]         #     s = s + a[k]
//!     return (k, s)
//!
//! (k, s) = _for(yl.loop(n), body, ("k", "s"), 1, (Undefined, s))
//! ```
//!
//! If the condition or loop is one of plain Python after all, it runs as such.

use pyo3::{
    exceptions::{PyNameError, PyTypeError},
    prelude::*,
    types::{PyBool, PyTuple},
};
use yo_lang::{Content, Fault, Operand, Unset, Var};

use crate::{
    dtype::Num,
    trace::{self, Res, Stop, no_operand, operand, same},
    val::Value,
};

/// A variable without a value.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Undefined(pub Unset);

#[pymethods]
impl Undefined {
    fn __repr__(&self) -> String {
        format!("<{}>", self.0)
    }

    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(self.0.to_string()))
    }
}

type Any<'py> = Bound<'py, PyAny>;

/// A variable of Python.
#[derive(Clone)]
enum Slot<'py> {
    Object(Any<'py>),
    /// A value that has no object yet.
    Traced(yo_lang::Value),
    Unset(Unset),
}

impl Var for Slot<'_> {
    type Error = Stop;

    fn new(v: yo_lang::Value) -> Self {
        Self::Traced(v)
    }

    fn unset(unset: Unset) -> Res<Self> {
        Ok(Self::Unset(unset))
    }

    fn read(&self) -> Res<Content> {
        let object = match self {
            Self::Object(object) => object,
            Self::Traced(v) => return Ok(Content::Operand((*v).into())),
            Self::Unset(unset) => return Ok(Content::Unset(Fault::Value(unset.to_string()))),
        };

        if let Ok(v) = object.cast::<Value>() {
            return Ok(Content::Operand(v.get().0.into()));
        }
        if let Some(num) = Num::read(object)? {
            return Ok(Content::Operand(Operand::Num(num.into())));
        }

        let fault = no_operand(object)?;

        Ok(if object.is_instance_of::<Undefined>() {
            Content::Unset(fault)
        } else {
            Content::Other(fault)
        })
    }

    fn same(&self, other: &Self) -> Res<bool> {
        match (self, other) {
            (Self::Object(a), Self::Object(b)) => Ok(same(a, b)?),
            _ => Ok(false),
        }
    }
}

impl<'py> IntoPyObject<'py> for Slot<'py> {
    type Target = PyAny;
    type Output = Any<'py>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Any<'py>> {
        Ok(match self {
            Self::Object(object) => object,
            Self::Traced(v) => Bound::new(py, Value(v))?.into_any(),
            Self::Unset(unset) => Bound::new(py, Undefined(unset))?.into_any(),
        })
    }
}

fn slots<'py>(objects: &Bound<'py, PyTuple>) -> Vec<Slot<'py>> {
    objects.iter().map(Slot::Object).collect()
}

/// Calls the function of a block, and returns the variables that it gives.
fn call<'py>(f: &Any<'py>, args: Vec<Slot<'py>>) -> Res<Vec<Slot<'py>>> {
    let out = f.call1(PyTuple::new(f.py(), args)?)?;

    Ok(slots(out.cast().map_err(PyErr::from)?))
}

/// Returns a condition that the kernel decides, or `None` if Python knows the answer.
fn condition(x: &Any<'_>) -> Option<Operand> {
    x.cast::<Value>().ok().map(|v| v.get().0.into())
}

/// The numbers of a loop that runs with the kernel. See `yl.loop`.
#[pyclass(frozen, module = "yothon.lang")]
pub struct Loop {
    pub start: Py<PyAny>,
    pub stop: Py<PyAny>,
    pub step: i64,
    pub parallel: bool,
}

#[pymethods]
impl Loop {
    fn __iter__(&self) -> PyResult<()> {
        Err(trace::untraceable(
            "yl.loop works in a `for` of the kernel itself, or of a helper with @yl.func, \
             unless the loop contains `return`, `break` or `continue`",
        ))
    }
}

/// `for`: runs `body(item, *state)` for each item.
#[pyfunction]
#[pyo3(name = "_for")]
pub fn for_<'py>(
    py: Python<'py>,
    items: Any<'py>,
    body: Any<'py>,
    names: Vec<String>,
    targets: usize,
    state: Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyTuple>> {
    let body = |item: Slot<'py>, state: Vec<Slot<'py>>| {
        call(&body, std::iter::once(item).chain(state).collect())
    };
    let mut state = slots(&state);

    if let Ok(l) = items.cast::<Loop>() {
        let l = l.get();
        state = trace::with(py, |t| {
            let (start, stop) = (operand(t, l.start.bind(py))?, operand(t, l.stop.bind(py))?);
            let l = yo_lang::Loop::new(start, stop)
                .step(l.step)
                .parallel(l.parallel);

            t.count(&l, &names, targets, &state, body)
        })?;
    } else {
        for item in items.try_iter()? {
            state = body(Slot::Object(item?), state)?;
        }
    }

    PyTuple::new(py, state)
}

/// `while`: runs `body(*state)` as long as `test(*state)` holds.
#[pyfunction]
#[pyo3(name = "_while")]
pub fn while_<'py>(
    py: Python<'py>,
    test: Any<'py>,
    body: Any<'py>,
    names: Vec<String>,
    state: Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut state = state;

    // Python runs the loop until its condition depends on the kernel.
    loop {
        let go = test.call1(state.clone())?;

        if let Some(cond) = condition(&go) {
            let test = |state| {
                let go = test.call1(PyTuple::new(py, state)?)?;

                Ok(match condition(&go) {
                    Some(go) => go,
                    None => go.is_truthy()?.into(),
                })
            };
            let state = slots(&state);
            let out = trace::with(py, |t| {
                t.repeat(cond, &names, &state, test, |state| call(&body, state))
            })?;

            return PyTuple::new(py, out);
        }

        if !go.is_truthy()? {
            return Ok(state);
        }

        state = PyTuple::new(py, call(&body, slots(&state))?)?;
    }
}

/// `if`: runs `then(*state)` or `other(*state)`.
#[pyfunction]
#[pyo3(name = "_if")]
pub fn if_<'py>(
    py: Python<'py>,
    cond: Any<'py>,
    then: Any<'py>,
    other: Any<'py>,
    names: Vec<String>,
    state: Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyTuple>> {
    let then = || call(&then, slots(&state));
    let other = || call(&other, slots(&state));

    let out = match condition(&cond) {
        Some(cond) => trace::with(py, |t| t.choose(cond, &names, then, other))?,
        None if cond.is_truthy()? => then()?,
        None => other()?,
    };

    PyTuple::new(py, out)
}

/// `a and b`, where `b` is computed only if `a` holds.
#[pyfunction]
#[pyo3(name = "_and")]
pub fn and_<'py>(py: Python<'py>, a: Any<'py>, b: Any<'py>) -> PyResult<Any<'py>> {
    let first = a.call0()?;

    match condition(&first) {
        Some(cond) => choose(py, cond, || b.call0(), || Ok(boolean(py, false))),
        None if first.is_truthy()? => b.call0(),
        None => Ok(first),
    }
}

/// `a or b`, where `b` is computed only if `a` does not hold.
#[pyfunction]
#[pyo3(name = "_or")]
pub fn or_<'py>(py: Python<'py>, a: Any<'py>, b: Any<'py>) -> PyResult<Any<'py>> {
    let first = a.call0()?;

    match condition(&first) {
        Some(cond) => choose(py, cond, || Ok(boolean(py, true)), || b.call0()),
        None if first.is_truthy()? => Ok(first),
        None => b.call0(),
    }
}

/// `not x`.
#[pyfunction]
#[pyo3(name = "_not")]
pub fn not_<'py>(py: Python<'py>, x: Any<'py>) -> PyResult<Any<'py>> {
    let Some(cond) = condition(&x) else {
        return Ok(boolean(py, !x.is_truthy()?));
    };
    let out = trace::with(py, |t| Ok(t.not(t.condition(cond)?)?))?;

    Slot::new(out).into_pyobject(py)
}

/// `a if cond else b`.
#[pyfunction]
#[pyo3(name = "_choose")]
pub fn choose_<'py>(
    py: Python<'py>,
    cond: Any<'py>,
    a: Any<'py>,
    b: Any<'py>,
) -> PyResult<Any<'py>> {
    match condition(&cond) {
        Some(cond) => choose(py, cond, || a.call0(), || b.call0()),
        None if cond.is_truthy()? => a.call0(),
        None => b.call0(),
    }
}

/// Returns the value of a variable, given by a function that reads it, or a stand-in
/// if it has none yet.
#[pyfunction]
#[pyo3(name = "_get")]
pub fn get_<'py>(py: Python<'py>, read: Any<'py>, name: String) -> PyResult<Any<'py>> {
    match read.call0() {
        Err(e) if e.is_instance_of::<PyNameError>(py) => {
            let why = "nothing has assigned it yet";
            Slot::Unset(Unset { name, why }).into_pyobject(py)
        }
        out => out,
    }
}

fn boolean(py: Python<'_>, value: bool) -> Any<'_> {
    PyBool::new(py, value).to_owned().into_any()
}

/// Traces a condition with one result.
fn choose<'py>(
    py: Python<'py>,
    cond: Operand,
    a: impl FnOnce() -> PyResult<Any<'py>>,
    b: impl FnOnce() -> PyResult<Any<'py>>,
) -> PyResult<Any<'py>> {
    let a = || Ok(vec![Slot::Object(a()?)]);
    let b = || Ok(vec![Slot::Object(b()?)]);
    let mut out = trace::with(py, |t| t.choose(cond, &["the result".into()], a, b))?;

    out.remove(0).into_pyobject(py)
}
