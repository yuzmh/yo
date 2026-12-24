//! Loops and conditions that run with the kernel.
//!
//! Python cannot trace an `if` on a value that only the kernel knows. So
//! `yo/flow.py` rewrites the statements of such a kernel into calls of the functions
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
//!
//! A loop has to know what it carries before its body exists. The body is traced
//! with the types that variables have at the start. If it gives others, everything
//! is undone, and it is traced again with these.

use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyBool, PyTuple},
};
use yo_yl::{Blk, Builder, Flags, Op, Ty, Val};

use crate::{
    dtype::{DType, Num},
    trace::{self, Fault, Operand, Res, Trace, Untraceable, fits, same},
    val::Value,
};

/// How often a body is traced to find the types of what it carries.
const TRIALS: usize = 8;

/// A variable without a value.
#[pyclass(frozen, module = "yo.lang")]
pub struct Undefined {
    name: String,
    why: &'static str,
}

impl Undefined {
    pub fn text(&self) -> String {
        format!("`{}` has no value here: {}", self.name, self.why)
    }

    /// Returns a stand-in as an object.
    fn object<'py>(py: Python<'py>, name: &str, why: &'static str) -> PyResult<Any<'py>> {
        let new = Self {
            name: name.into(),
            why,
        };

        Ok(Bound::new(py, new)?.into_any())
    }
}

#[pymethods]
impl Undefined {
    fn __repr__(&self) -> String {
        format!("<{}>", self.text())
    }

    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(self.text()))
    }
}

type Any<'py> = Bound<'py, PyAny>;

/// The numbers of a loop that runs with the kernel. See `yl.loop`.
#[pyclass(frozen, module = "yo.lang")]
pub struct Loop {
    pub start: Py<PyAny>,
    pub stop: Py<PyAny>,
    pub step: i64,
    pub parallel: bool,
}

#[pymethods]
impl Loop {
    fn __iter__(&self) -> PyResult<()> {
        Err(Untraceable::new_err(
            "yl.loop works in a `for` of the kernel itself, or of a helper with @yl.func, \
             unless the loop contains `return`, `break` or `continue`",
        ))
    }
}

/// What becomes of a variable that a loop assigns.
enum Slot {
    /// It has no value before the loop, and loses the one from an iteration.
    Local,
    /// It has the same number or object all the time.
    Fixed(Py<PyAny>),
    /// The iterations hand it on.
    Carried(DType, Ty),
}

/// The variables that a loop assigns.
struct Carry<'a> {
    names: &'a [String],
    slots: Vec<Slot>,
}

impl<'a> Carry<'a> {
    /// Guesses the slots from the values before the loop. The first `targets` ones
    /// are those of the loop itself.
    fn new(
        t: &Trace,
        names: &'a [String],
        targets: usize,
        state: &Bound<'_, PyTuple>,
    ) -> Res<Self> {
        let slot = |(k, v): (usize, Any<'_>)| {
            if k < targets || v.is_instance_of::<Undefined>() {
                return Ok(Slot::Local);
            }

            Ok(match v.cast::<Value>() {
                Ok(v) => {
                    let v = v.get();
                    t.check_scope(v.scope)?;
                    Slot::Carried(v.dtype, t.ty(v.val))
                }
                Err(_) => Slot::Fixed(v.unbind()),
            })
        };
        let slots: Res<Vec<Slot>> = state.iter().enumerate().map(slot).collect();

        Ok(Self {
            names,
            slots: slots?,
        })
    }

    /// Returns the carried values before the loop.
    fn init(&self, t: &mut Trace, state: &Bound<'_, PyTuple>) -> Res<Vec<Val>> {
        let mut out = Vec::new();

        for (slot, v) in self.slots.iter().zip(state) {
            if let Slot::Carried(dtype, ty) = slot {
                let v = t.operand(&v)?;
                let v = t.convert(v, *dtype)?;
                out.push(t.b.broadcast(v, *ty));
            }
        }

        Ok(out)
    }

    /// Returns the types of what the loop carries.
    fn types(&self) -> Vec<Ty> {
        let ty = |s: &Slot| match s {
            Slot::Carried(_, ty) => Some(*ty),
            _ => None,
        };

        self.slots.iter().filter_map(ty).collect()
    }

    /// Returns the variables, given the carried values. `why` tells what happened to
    /// those that have none.
    fn objects<'py>(
        &self,
        py: Python<'py>,
        t: &Trace,
        vals: &[Val],
        why: &'static str,
    ) -> PyResult<Vec<Any<'py>>> {
        let mut vals = vals.iter();

        (self.slots.iter().zip(self.names))
            .map(|(slot, name)| match slot {
                Slot::Local => Undefined::object(py, name, why),
                Slot::Fixed(v) => Ok(v.bind(py).clone()),
                Slot::Carried(dtype, _) => {
                    let v = *vals.next().expect("one value for each carried slot");
                    Ok(Bound::new(py, t.wrap(v, *dtype))?.into_any())
                }
            })
            .collect()
    }

    /// Returns the values that a body hands on, or `None` if the types were wrong
    /// and have changed.
    fn settle(&mut self, t: &mut Trace, out: &[Any<'_>]) -> Res<Option<Vec<Val>>> {
        let mut vals = Vec::new();
        let mut done = true;

        for ((slot, name), new) in self.slots.iter_mut().zip(self.names).zip(out) {
            let old = match slot {
                Slot::Local => continue,

                Slot::Fixed(old) => {
                    let old = old.bind(new.py());
                    if same(old, new)? {
                        continue;
                    }

                    // A number that changes needs a type.
                    let Some(num) = Num::read(old)? else {
                        return Fault::ty(format!(
                            "the loop changes `{name}`, which is neither a number nor traced"
                        ));
                    };
                    let new = t.operand(new).map_err(|e| in_loop(name, e))?;
                    let dtype = t.join(&[Operand::Num(num), new])?;
                    let ty = match new {
                        Operand::Traced(v, _) => t.ty(v).with(dtype.elem),
                        Operand::Num(_) => Ty::scalar(dtype.elem),
                    };

                    *slot = Slot::Carried(dtype, ty);
                    done = false;
                    continue;
                }

                Slot::Carried(dtype, ty) => (*dtype, *ty),
            };

            let new = t.operand(new).map_err(|e| in_loop(name, e))?;
            let v = t.convert(new, old.0).map_err(|e| in_loop(name, e))?;
            let ty = t.common(old.1, t.ty(v)).map_err(|e| in_loop(name, e))?;

            if !fits(ty, old.1) {
                *slot = Slot::Carried(old.0, ty);
                done = false;
                continue;
            }

            vals.push(t.b.broadcast(v, ty));
        }

        Ok(done.then_some(vals))
    }
}

/// Adds the variable to an error about what a loop hands on.
fn in_loop(name: &str, e: Fault) -> Fault {
    match e {
        Fault::Type(text) => Fault::Type(format!("`{name}` changes its type in a loop: {text}")),
        Fault::Value(text) => Fault::Value(format!("`{name}` in a loop: {text}")),
        Fault::Raised(e) => Fault::Raised(e),
    }
}

/// Calls the function of a block, and returns the variables that it gives.
fn call<'py>(f: &Any<'py>, args: Vec<Any<'py>>) -> PyResult<Vec<Any<'py>>> {
    let out = f.call1(PyTuple::new(f.py(), args)?)?;

    Ok(out.cast::<PyTuple>()?.iter().collect())
}

/// Returns a scalar Boolean, or `None` if Python knows the answer.
fn condition(x: &Any<'_>) -> PyResult<Option<Val>> {
    if !x.is_instance_of::<Value>() {
        return Ok(None);
    }

    trace::with(x.py(), |t| {
        let v = t.operand(x)?;
        let v = t.boolean(v)?;

        if !t.ty(v).is_scalar() {
            return Fault::ty(format!(
                "a condition is one Boolean, not {}: for elements use yl.select, &, | and ~, \
                 or combine them with any() or all()",
                t.shape_text(t.ty(v))
            ));
        }

        Ok(Some(v))
    })
}

const AFTER: &str = "it is assigned only inside of a loop, or by the loop itself";
const FIRST: &str = "no iteration has assigned it before";
const BRANCH: &str = "only one side of a condition assigns it";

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
    if let Ok(l) = items.cast::<Loop>() {
        return counted(py, l.get(), &body, &names, targets, &state);
    }

    let mut state = state;
    for item in items.try_iter()? {
        let args = std::iter::once(item).chain(state.iter().map(Ok));
        let args: PyResult<Vec<Any<'_>>> = args.collect();
        state = PyTuple::new(py, call(&body, args?)?)?;
    }

    Ok(state)
}

/// Traces a loop that counts.
fn counted<'py>(
    py: Python<'py>,
    l: &Loop,
    body: &Any<'py>,
    names: &[String],
    targets: usize,
    state: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyTuple>> {
    let (dtype, bounds, mut carry) = trace::with(py, |t| {
        let (start, stop) = (t.operand(l.start.bind(py))?, t.operand(l.stop.bind(py))?);
        let step = Operand::Num(Num::Int(i128::from(l.step)));

        let mut dtype = t.join(&[start, stop])?;
        if !dtype.is_float() && dtype != DType::I64 && DType::I32.holds(dtype) {
            dtype = DType::I32;
        }
        if dtype != DType::I32 && dtype != DType::I64 {
            return Fault::ty(format!(
                "a loop counts with i32 or i64, not with {}",
                dtype.name()
            ));
        }

        let mut bounds = [Val::NONE; 3];
        for (slot, x) in bounds.iter_mut().zip([start, stop, step]) {
            *slot = t.convert(x, dtype)?;
        }
        if bounds.iter().any(|&v| !t.ty(v).is_scalar()) {
            return Fault::ty("a loop has scalar bounds");
        }

        Ok((dtype, bounds, Carry::new(t, names, targets, state)?))
    })?;

    for _ in 0..TRIALS {
        let (before, outer, inner, init, args) = trace::with(py, |t| {
            let before = t.func().clone();
            let init = carry.init(t, state)?;

            let mut types = vec![Ty::scalar(dtype.elem)];
            types.extend(carry.types());

            let inner = t.b.func_mut().add_block(&types);
            let outer = t.enter(inner);
            let params: Vec<Val> = t.func().block(inner).params().collect();

            let counter = Bound::new(py, t.wrap(params[0], dtype))?.into_any();
            let mut args = vec![counter];
            args.extend(carry.objects(py, t, &params[1..], FIRST)?);

            Ok((before, outer, inner, init, args))
        })?;

        let out = call(body, args)?;

        let result = trace::with(py, |t| {
            let Some(next) = carry.settle(t, &out)? else {
                t.leave(outer);
                t.b = Builder::on(before, outer);
                return Ok(None);
            };
            t.b.ret(&next);
            t.leave(outer);

            let mut args = bounds.to_vec();
            args.extend(init);

            let f = t.b.func_mut();
            let v = f.push_flow(outer, Op::Loop, &args, &[inner], &carry.types());
            if l.parallel {
                f.inst_mut(v).flags = Flags::PARALLEL;
            }

            let results: Vec<Val> = f.results(v).collect();
            Ok(Some(carry.objects(py, t, &results, AFTER)?))
        })?;

        if let Some(out) = result {
            return PyTuple::new(py, out);
        }
    }

    trace::with(py, |_| unsettled())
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
        if let Some(cond) = condition(&go)? {
            return repeated(py, cond, &test, &body, &names, &state);
        }
        if !go.is_truthy()? {
            return Ok(state);
        }

        state = PyTuple::new(py, call(&body, state.iter().collect())?)?;
    }
}

/// Traces `if cond { do { body } while (test) }`, where `cond` is the first test.
fn repeated<'py>(
    py: Python<'py>,
    cond: Val,
    test: &Any<'py>,
    body: &Any<'py>,
    names: &[String],
    state: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut carry = trace::with(py, |t| Carry::new(t, names, 0, state))?;

    for _ in 0..TRIALS {
        let (before, outer, arms, inner, init, args) = trace::with(py, |t| {
            let before = t.func().clone();
            let init = carry.init(t, state)?;

            let f = t.b.func_mut();
            let arms = [f.add_block(&[]), f.add_block(&[])];
            let inner = f.add_block(&carry.types());
            let outer = t.enter(arms[0]);
            t.enter(inner);

            let params: Vec<Val> = t.func().block(inner).params().collect();
            let args = carry.objects(py, t, &params, FIRST)?;

            Ok((before, outer, arms, inner, init, args))
        })?;

        let out = call(body, args)?;

        let next = trace::with(py, |t| {
            let Some(next) = carry.settle(t, &out)? else {
                t.leave(arms[0]);
                t.leave(outer);
                t.b = Builder::on(before, outer);
                return Ok(None);
            };
            let args = carry.objects(py, t, &next, AFTER)?;

            Ok(Some((next, args)))
        })?;
        let Some((next, args)) = next else { continue };

        let go = test.call1(PyTuple::new(py, args)?)?;
        let go = match condition(&go)? {
            Some(v) => v,
            None => {
                let go = go.is_truthy()?;
                trace::with(py, |t| Ok(t.b.bits(Ty::BOOL, u64::from(go))))?
            }
        };

        let out = trace::with(py, |t| {
            let types = carry.types();
            let mut end = vec![go];
            end.extend(next);
            t.b.ret(&end);
            t.leave(arms[0]);

            let f = t.b.func_mut();
            let v = f.push_flow(arms[0], Op::Repeat, &init, &[inner], &types);
            let results: Vec<Val> = f.results(v).collect();
            t.b.ret(&results);
            t.leave(outer);

            t.b.enter(arms[1]);
            t.b.ret(&init);
            t.b.enter(outer);

            let f = t.b.func_mut();
            let v = f.push_flow(outer, Op::If, &[cond], &arms, &types);
            let results: Vec<Val> = f.results(v).collect();

            Ok(carry.objects(py, t, &results, AFTER)?)
        })?;

        return PyTuple::new(py, out);
    }

    trace::with(py, |_| unsettled())
}

fn unsettled<T>() -> Res<T> {
    Fault::ty("the types of the variables that the loop changes do not settle: convert them before")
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
    let args = || state.iter().collect::<Vec<_>>();

    let out = match condition(&cond)? {
        Some(cond) => branch(
            py,
            cond,
            [&|| call(&then, args()), &|| call(&other, args())],
            &names,
        )?,
        None if cond.is_truthy()? => call(&then, args())?,
        None => call(&other, args())?,
    };

    PyTuple::new(py, out)
}

/// `a and b`, where `b` is computed only if `a` holds.
#[pyfunction]
#[pyo3(name = "_and")]
pub fn and_<'py>(py: Python<'py>, a: Any<'py>, b: Any<'py>) -> PyResult<Any<'py>> {
    let first = a.call0()?;

    match condition(&first)? {
        Some(cond) => choose(py, cond, &|| b.call0(), &|| boolean(py, false)),
        None if first.is_truthy()? => b.call0(),
        None => Ok(first),
    }
}

/// `a or b`, where `b` is computed only if `a` does not hold.
#[pyfunction]
#[pyo3(name = "_or")]
pub fn or_<'py>(py: Python<'py>, a: Any<'py>, b: Any<'py>) -> PyResult<Any<'py>> {
    let first = a.call0()?;

    match condition(&first)? {
        Some(cond) => choose(py, cond, &|| boolean(py, true), &|| b.call0()),
        None if first.is_truthy()? => Ok(first),
        None => b.call0(),
    }
}

fn boolean(py: Python<'_>, value: bool) -> PyResult<Any<'_>> {
    Ok(PyBool::new(py, value).to_owned().into_any())
}

/// `not x`.
#[pyfunction]
#[pyo3(name = "_not")]
pub fn not_<'py>(py: Python<'py>, x: Any<'py>) -> PyResult<Any<'py>> {
    let Some(v) = condition(&x)? else {
        return boolean(py, !x.is_truthy()?);
    };

    let out = trace::with(py, |t| {
        let one = t.b.bits(Ty::BOOL, 1);
        let v = t.b.binary(Op::Xor, v, one);

        Ok(t.wrap(v, DType::U1))
    })?;

    Ok(Bound::new(py, out)?.into_any())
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
    match condition(&cond)? {
        Some(cond) => choose(py, cond, &|| a.call0(), &|| b.call0()),
        None if cond.is_truthy()? => a.call0(),
        None => b.call0(),
    }
}

/// Returns the value of a variable, given by a function that reads it, or a stand-in
/// if it has none yet.
#[pyfunction]
#[pyo3(name = "_get")]
pub fn get_<'py>(py: Python<'py>, read: Any<'py>, name: &str) -> PyResult<Any<'py>> {
    match read.call0() {
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyNameError>(py) => {
            Undefined::object(py, name, "nothing has assigned it yet")
        }
        out => out,
    }
}

type Arm<'a, 'py> = &'a dyn Fn() -> PyResult<Vec<Any<'py>>>;

/// Traces a condition with one result.
fn choose<'py>(
    py: Python<'py>,
    cond: Val,
    a: &dyn Fn() -> PyResult<Any<'py>>,
    b: &dyn Fn() -> PyResult<Any<'py>>,
) -> PyResult<Any<'py>> {
    let a = || Ok(vec![a()?]);
    let b = || Ok(vec![b()?]);

    let mut out = branch(py, cond, [&a, &b], &["the result".into()])?;

    Ok(out.remove(0))
}

/// Traces both arms of a condition, and returns the variables after it.
fn branch<'py>(
    py: Python<'py>,
    cond: Val,
    arms: [Arm<'_, 'py>; 2],
    names: &[String],
) -> PyResult<Vec<Any<'py>>> {
    let blocks = trace::with(py, |t| {
        let f = t.b.func_mut();
        Ok([f.add_block(&[]), f.add_block(&[])])
    })?;

    let mut ends = Vec::new();
    for (arm, block) in arms.into_iter().zip(blocks) {
        let outer = trace::with(py, |t| Ok(t.enter(block)))?;
        let out = arm()?;

        ends.push(trace::with(py, |t| {
            let ends: Res<Vec<End<'_>>> = out.into_iter().map(|v| End::new(t, v)).collect();
            t.leave(outer);
            ends
        })?);
    }

    let [b, a] = [ends.pop(), ends.pop()].map(|e| e.expect("there are two arms"));

    trace::with(py, |t| {
        merge(py, t, cond, blocks, a.into_iter().zip(b), names)
    })
}

/// A variable at the end of an arm.
struct End<'py> {
    object: Any<'py>,
    /// What it is as an operand, if it can be one.
    operand: Option<Operand>,
}

impl<'py> End<'py> {
    fn new(t: &Trace, object: Any<'py>) -> Res<Self> {
        let known = object.is_instance_of::<Value>() || Num::read(&object)?.is_some();
        let operand = known.then(|| t.operand(&object)).transpose()?;

        Ok(Self { object, operand })
    }
}

/// Ends both arms with the values of the variables that differ, and returns the
/// variables after the condition.
fn merge<'py>(
    py: Python<'py>,
    t: &mut Trace,
    cond: Val,
    blocks: [Blk; 2],
    ends: impl Iterator<Item = (End<'py>, End<'py>)>,
    names: &[String],
) -> Res<Vec<Any<'py>>> {
    let outer = t.b.block();
    let mut vals = [Vec::new(), Vec::new()];
    let mut out = Vec::new();
    // The variables that need a result, and their types.
    let mut merged = Vec::new();

    for (k, (a, b)) in ends.enumerate() {
        let name = &names[k];

        if same(&a.object, &b.object)? {
            out.push(a.object);
            continue;
        }
        if [&a, &b]
            .iter()
            .any(|e| e.object.is_instance_of::<Undefined>())
        {
            out.push(Undefined::object(py, name, BRANCH)?);
            continue;
        }
        let (Some(x), Some(y)) = (a.operand, b.operand) else {
            return Fault::ty(format!(
                "a condition assigns different objects to `{name}`, which is no number"
            ));
        };

        let dtype = t.join(&[x, y])?;
        let mut pair = [Val::NONE; 2];
        for (slot, (x, block)) in pair.iter_mut().zip([x, y].into_iter().zip(blocks)) {
            t.b.enter(block);
            *slot = t.convert(x, dtype)?;
        }

        let ty = t.common(t.ty(pair[0]), t.ty(pair[1]))?;
        for (j, v) in pair.into_iter().enumerate() {
            t.b.enter(blocks[j]);
            vals[j].push(t.b.broadcast(v, ty));
        }

        merged.push((k, dtype));
        out.push(a.object);
    }

    let types: Vec<Ty> = vals[0].iter().map(|&v| t.ty(v)).collect();
    for (vals, block) in vals.iter().zip(blocks) {
        t.b.enter(block);
        t.b.ret(vals);
    }
    t.b.enter(outer);

    let f = t.b.func_mut();
    let v = f.push_flow(outer, Op::If, &[cond], &blocks, &types);
    let results: Vec<Val> = f.results(v).collect();

    for ((k, dtype), v) in merged.into_iter().zip(results) {
        out[k] = Bound::new(py, t.wrap(v, dtype))?.into_any();
    }

    Ok(out)
}
