//! Loops and conditions that run with the kernel.
//!
//! A loop has to know what it carries before its body exists. The body is traced with the
//! types that variables have at the start. If it gives others, everything is undone, and
//! it is traced again with these.
//!
//! Blocks are functions that take the variables which they assign, and return their new
//! values. [`Trace::for_loop`], [`Trace::while_loop`] and [`Trace::branch`] do so for
//! operands. [`Trace::count`], [`Trace::repeat`] and [`Trace::choose`] are the same for
//! whatever the host has as [`Var`]iables.

use std::fmt;

use yo_yl::{Blk, Builder, Flags, Func, Op, Ty, Val};

use crate::{DType, Fault, Num, Operand, Res, Trace, Value, trace::fits};

/// How often a body is traced to find the types of what it carries.
const TRIALS: usize = 8;

const AFTER: &str = "it is assigned only inside of a loop, or by the loop itself";
const FIRST: &str = "no iteration has assigned it before";
const BRANCH: &str = "only one side of a condition assigns it";

/// A variable without a value.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Unset {
    /// The name of the variable.
    pub name: String,
    /// Why it has no value.
    pub why: &'static str,
}

impl fmt::Display for Unset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}` has no value here: {}", self.name, self.why)
    }
}

/// What is in a variable.
pub enum Content {
    /// A value of the kernel or a number.
    Operand(Operand),
    /// Nothing, for this reason.
    Unset(Fault),
    /// Something that kernels do not compute with, as this says.
    Other(Fault),
}

/// A variable as the host has it, which a loop or condition can assign.
pub trait Var: Clone {
    /// What the code of a block fails with.
    type Error: From<Fault>;

    /// Returns a variable with a value of the kernel.
    fn new(v: Value) -> Self;

    /// Returns a variable without a value.
    fn unset(unset: Unset) -> Result<Self, Self::Error>;

    /// Returns what is in the variable.
    fn read(&self) -> Result<Content, Self::Error>;

    /// Returns whether both are the same number or thing, so that nothing has to choose.
    fn same(&self, other: &Self) -> Result<bool, Self::Error>;
}

impl Var for Operand {
    type Error = Fault;

    fn new(v: Value) -> Self {
        Self::Traced(v)
    }

    fn unset(unset: Unset) -> Res<Self> {
        Fault::value(unset)
    }

    fn read(&self) -> Res<Content> {
        Ok(Content::Operand(*self))
    }

    fn same(&self, other: &Self) -> Res<bool> {
        Ok(match (self, other) {
            (Self::Traced(a), Self::Traced(b)) => a == b,
            (Self::Num(a), Self::Num(b)) => a.same(*b),
            _ => false,
        })
    }
}

/// The numbers of a loop.
#[derive(Clone, Copy, Debug)]
pub struct Loop {
    start: Operand,
    stop: Operand,
    step: i64,
    parallel: bool,
}

impl Loop {
    /// Counts from `start` up to `stop`, exclusive.
    pub fn new(start: impl Into<Operand>, stop: impl Into<Operand>) -> Self {
        Self {
            start: start.into(),
            stop: stop.into(),
            step: 1,
            parallel: false,
        }
    }

    /// Counts in steps, which are positive.
    pub fn step(self, step: i64) -> Self {
        Self { step, ..self }
    }

    /// States that no iteration needs another.
    pub fn parallel(self, parallel: bool) -> Self {
        Self { parallel, ..self }
    }
}

/// Fails if a loop cannot have a step.
pub fn check_step(step: i64) -> Res<()> {
    if step <= 0 {
        return Fault::value("a loop has a positive step");
    }

    Ok(())
}

/// What becomes of a variable that a loop assigns.
enum Slot<V> {
    /// It has no value before the loop, and loses the one from an iteration.
    Local,
    /// It has the same number or object all the time.
    Fixed(V),
    /// The iterations hand it on.
    Carried(DType, Ty),
}

/// The variables that a loop assigns.
struct Carry<'a, V> {
    names: &'a [String],
    slots: Vec<Slot<V>>,
}

impl<'a, V: Var> Carry<'a, V> {
    /// Guesses the slots from the values before the loop. The first `targets` ones
    /// are those of the loop itself.
    fn new(t: &Trace, names: &'a [String], targets: usize, state: &[V]) -> Result<Self, V::Error> {
        let slot = |(k, v): (usize, &V)| {
            if k < targets {
                return Ok(Slot::Local);
            }

            Ok(match v.read() {
                Ok(Content::Unset(_)) => Slot::Local,
                Ok(Content::Operand(Operand::Traced(v))) => {
                    t.see(v.scope)?;
                    Slot::Carried(v.dtype, t.ty(v.val))
                }
                // What cannot be read is no problem as long as it stays the same.
                _ => Slot::Fixed(v.clone()),
            })
        };
        let slots: Res<Vec<_>> = state.iter().enumerate().map(slot).collect();

        Ok(Self {
            names,
            slots: slots?,
        })
    }

    /// Returns the carried values before the loop.
    fn init(&self, t: &Trace, state: &[V]) -> Result<Vec<Val>, V::Error> {
        let mut out = Vec::new();

        for (slot, v) in self.slots.iter().zip(state) {
            if let &Slot::Carried(dtype, ty) = slot {
                let v = t.convert(operand(v)??, dtype)?;
                out.push(t.emit(|b| b.broadcast(v, ty)));
            }
        }

        Ok(out)
    }

    /// Returns the types of what the loop carries.
    fn types(&self) -> Vec<Ty> {
        let ty = |s: &Slot<V>| match s {
            Slot::Carried(_, ty) => Some(*ty),
            _ => None,
        };

        self.slots.iter().filter_map(ty).collect()
    }

    /// Returns the variables, given the carried values. `why` tells what happened to
    /// those that have none.
    fn vars(&self, t: &Trace, vals: &[Val], why: &'static str) -> Result<Vec<V>, V::Error> {
        let mut vals = vals.iter();

        (self.slots.iter().zip(self.names))
            .map(|(slot, name)| match slot {
                Slot::Local => unset(name, why),
                Slot::Fixed(v) => Ok(v.clone()),
                Slot::Carried(dtype, _) => {
                    let v = *vals.next().expect("one value for each carried slot");
                    Ok(V::new(t.wrap(v, *dtype)))
                }
            })
            .collect()
    }

    /// Returns the values that a body hands on, or `None` if the types were wrong
    /// and have changed.
    fn settle(&mut self, t: &Trace, out: &[V]) -> Result<Option<Vec<Val>>, V::Error> {
        let mut vals = Vec::new();
        let mut done = true;

        for ((slot, name), new) in self.slots.iter_mut().zip(self.names).zip(out) {
            let read = || -> Result<Operand, V::Error> {
                let new = operand(new)?.and_then(|x| t.check(x).map(|()| x));
                Ok(new.map_err(|e| in_loop(name, e))?)
            };

            let (dtype, ty) = match slot {
                Slot::Local => continue,

                Slot::Fixed(old) => {
                    if old.same(new)? {
                        continue;
                    }

                    // A number that changes needs a type.
                    let Content::Operand(old) = old.read()? else {
                        return Err(Fault::Type(format!(
                            "the loop changes `{name}`, which is neither a number nor traced"
                        ))
                        .into());
                    };
                    let new = read()?;
                    let dtype = t.join(&[old, new])?;
                    let ty = match new {
                        Operand::Traced(v) => t.ty(v.val).with(dtype.elem),
                        Operand::Num(_) => Ty::scalar(dtype.elem),
                    };

                    *slot = Slot::Carried(dtype, ty);
                    done = false;
                    continue;
                }

                Slot::Carried(dtype, ty) => (*dtype, *ty),
            };

            let v = t.convert(read()?, dtype).map_err(|e| in_loop(name, e))?;
            let common = t.common(ty, t.ty(v)).map_err(|e| in_loop(name, e))?;

            if !fits(common, ty) {
                *slot = Slot::Carried(dtype, common);
                done = false;
                continue;
            }

            vals.push(t.emit(|b| b.broadcast(v, common)));
        }

        Ok(done.then_some(vals))
    }
}

/// Adds the variable to an error about what a loop hands on.
fn in_loop(name: &str, e: Fault) -> Fault {
    let is_type = matches!(e, Fault::Type(_));

    e.map(|text| {
        if is_type {
            format!("`{name}` changes its type in a loop: {text}")
        } else {
            format!("`{name}` in a loop: {text}")
        }
    })
}

/// Reads a variable as an operand, or says why it is none.
fn operand<V: Var>(v: &V) -> Result<Res<Operand>, V::Error> {
    Ok(match v.read()? {
        Content::Operand(x) => Ok(x),
        Content::Unset(e) | Content::Other(e) => Err(e),
    })
}

fn unset<V: Var>(name: &str, why: &'static str) -> Result<V, V::Error> {
    V::unset(Unset {
        name: name.into(),
        why,
    })
}

fn unsettled() -> Fault {
    Fault::Type(
        "the types of the variables that the loop changes do not settle: convert them before"
            .into(),
    )
}

/// The kernel before a trial, to which it goes back if the types were wrong.
struct Before {
    func: Func,
    at: Blk,
}

impl Before {
    fn new(t: &Trace) -> Self {
        t.emit(|b| Self {
            func: b.func().clone(),
            at: b.block(),
        })
    }

    fn undo(self, t: &Trace) {
        t.emit(|b| *b = Builder::on(self.func, self.at));
    }
}

/// Appends an instruction with blocks, and returns it with its results.
fn push(b: &mut Builder, op: Op, args: &[Val], blocks: &[Blk], types: &[Ty]) -> (Val, Vec<Val>) {
    let at = b.block();
    let f = b.func_mut();
    let v = f.push_flow(at, op, args, blocks, types);

    (v, f.results(v).collect())
}

/// Returns names for variables that have none.
fn numbered(count: usize) -> Vec<String> {
    (0..count).map(|k| format!("variable {k}")).collect()
}

fn array<const N: usize>(list: Vec<Operand>) -> [Operand; N] {
    list.try_into()
        .expect("a block has as many results as variables")
}

/// Loops and conditions on operands.
impl Trace {
    /// Appends a loop that counts. `body` gets the counter and the variables, which start
    /// as `init`, and returns their next values. Returns the final ones.
    ///
    /// A number becomes a value of the kernel if the body changes it, and takes the type
    /// that the body gives. The body may run several times to find the types.
    pub fn for_loop<const N: usize>(
        &self,
        l: Loop,
        init: [Operand; N],
        mut body: impl FnMut(Operand, [Operand; N]) -> Res<[Operand; N]>,
    ) -> Res<[Operand; N]> {
        let body = |k, vars| body(k, array(vars)).map(Vec::from);

        self.count(&l, &numbered(N), 0, &init, body).map(array)
    }

    /// Appends a loop that runs `body` as long as `test` holds. Both get the variables, as
    /// in [`for_loop`](Self::for_loop).
    pub fn while_loop<const N: usize>(
        &self,
        init: [Operand; N],
        test: impl Fn([Operand; N]) -> Res<Value>,
        mut body: impl FnMut([Operand; N]) -> Res<[Operand; N]>,
    ) -> Res<[Operand; N]> {
        let first = test(init)?.into();
        let test = |vars| test(array(vars)).map(Operand::Traced);
        let body = |vars| body(array(vars)).map(Vec::from);

        self.repeat(first, &numbered(N), &init, test, body)
            .map(array)
    }

    /// Appends a condition. Each side returns the values that it gives, which get one type
    /// and shape.
    pub fn branch<const N: usize>(
        &self,
        cond: impl Into<Operand>,
        then: impl FnOnce() -> Res<[Operand; N]>,
        other: impl FnOnce() -> Res<[Operand; N]>,
    ) -> Res<[Operand; N]> {
        let then = || then().map(Vec::from);
        let other = || other().map(Vec::from);

        self.choose(cond.into(), &numbered(N), then, other)
            .map(array)
    }
}

/// Loops and conditions on variables of the host.
impl Trace {
    /// Returns an operand that has to be one Boolean.
    pub fn condition(&self, x: impl Into<Operand>) -> Res<Value> {
        let v = self.boolean(x.into())?;
        let ty = self.ty(v);

        if !ty.is_scalar() {
            return Fault::ty(format!(
                "a condition is one Boolean, not {}: for elements use yl.select, &, | and ~, \
                 or combine them with any() or all()",
                self.describe(ty)
            ));
        }

        Ok(self.wrap(v, DType::U1))
    }

    /// Traces a loop that counts. `body` takes the counter and the variables `state`, and
    /// returns their new values. The first `targets` of them are assigned by the loop
    /// itself, and errors have the `names`.
    pub fn count<V: Var>(
        &self,
        l: &Loop,
        names: &[String],
        targets: usize,
        state: &[V],
        mut body: impl FnMut(V, Vec<V>) -> Result<Vec<V>, V::Error>,
    ) -> Result<Vec<V>, V::Error> {
        let (dtype, bounds) = self.bounds(l)?;
        let mut carry = Carry::new(self, names, targets, state)?;

        for _ in 0..TRIALS {
            let before = Before::new(self);
            let init = carry.init(self, state)?;

            let mut types = vec![Ty::scalar(dtype.elem)];
            types.extend(carry.types());

            let inner = self.emit(|b| b.func_mut().add_block(&types));
            let outer = self.enter(inner);
            let params = self.params_of(inner);

            let counter = V::new(self.wrap(params[0], dtype));
            let out = body(counter, carry.vars(self, &params[1..], FIRST)?)?;

            let Some(next) = carry.settle(self, &out)? else {
                self.leave(outer);
                before.undo(self);
                continue;
            };
            self.emit(|b| b.ret(&next));
            self.leave(outer);

            let args = [&bounds[..], &init].concat();
            let results = self.emit(|b| {
                let (v, results) = push(b, Op::Loop, &args, &[inner], &carry.types());
                if l.parallel {
                    b.func_mut().inst_mut(v).flags = Flags::PARALLEL;
                }

                results
            });

            return carry.vars(self, &results, AFTER);
        }

        Err(unsettled().into())
    }

    /// Returns the type of the counter, and the bounds and step of a loop.
    fn bounds(&self, l: &Loop) -> Res<(DType, [Val; 3])> {
        check_step(l.step)?;
        self.check(l.start)?;
        self.check(l.stop)?;

        let mut dtype = self.join(&[l.start, l.stop])?;
        if !dtype.is_float() && dtype != DType::I64 && DType::I32.holds(dtype) {
            dtype = DType::I32;
        }
        if dtype != DType::I32 && dtype != DType::I64 {
            return Fault::ty(format!("a loop counts with i32 or i64, not with {dtype}"));
        }

        let step = Operand::Num(Num::Int(i128::from(l.step)));
        let mut out = [Val::NONE; 3];
        for (slot, x) in out.iter_mut().zip([l.start, l.stop, step]) {
            *slot = self.convert(x, dtype)?;
        }
        if out.iter().any(|&v| !self.ty(v).is_scalar()) {
            return Fault::ty("a loop has scalar bounds");
        }

        Ok((dtype, out))
    }

    fn params_of(&self, block: Blk) -> Vec<Val> {
        self.emit(|b| b.func().block(block).params().collect())
    }

    /// Traces `if cond { do { state = body(state) } while test(state) }`, which is a
    /// `while` whose first test is `cond` already.
    pub fn repeat<V: Var>(
        &self,
        cond: Operand,
        names: &[String],
        state: &[V],
        mut test: impl FnMut(Vec<V>) -> Result<Operand, V::Error>,
        mut body: impl FnMut(Vec<V>) -> Result<Vec<V>, V::Error>,
    ) -> Result<Vec<V>, V::Error> {
        let cond = self.condition(cond)?.val;
        let mut carry = Carry::new(self, names, 0, state)?;

        for _ in 0..TRIALS {
            let before = Before::new(self);
            let init = carry.init(self, state)?;

            let (arms, inner) = self.emit(|b| {
                let f = b.func_mut();
                let arms = [f.add_block(&[]), f.add_block(&[])];

                (arms, f.add_block(&carry.types()))
            });
            let outer = self.enter(arms[0]);
            self.enter(inner);

            let out = body(carry.vars(self, &self.params_of(inner), FIRST)?)?;

            let Some(next) = carry.settle(self, &out)? else {
                self.leave(arms[0]);
                self.leave(outer);
                before.undo(self);
                continue;
            };
            let go = test(carry.vars(self, &next, AFTER)?)?;
            let go = self.condition(go)?.val;

            let types = carry.types();
            self.emit(|b| b.ret(&[&[go], &next[..]].concat()));
            self.leave(arms[0]);

            self.emit(|b| {
                let (_, results) = push(b, Op::Repeat, &init, &[inner], &types);
                b.ret(&results);
            });
            self.leave(outer);

            let results = self.emit(|b| {
                b.enter(arms[1]);
                b.ret(&init);
                b.enter(outer);

                push(b, Op::If, &[cond], &arms, &types).1
            });

            return carry.vars(self, &results, AFTER);
        }

        Err(unsettled().into())
    }

    /// Traces both sides of a condition, and returns the variables after it, which have the
    /// `names`.
    pub fn choose<V: Var>(
        &self,
        cond: Operand,
        names: &[String],
        then: impl FnOnce() -> Result<Vec<V>, V::Error>,
        other: impl FnOnce() -> Result<Vec<V>, V::Error>,
    ) -> Result<Vec<V>, V::Error> {
        let cond = self.condition(cond)?.val;
        let blocks = self.emit(|b| {
            let f = b.func_mut();
            [f.add_block(&[]), f.add_block(&[])]
        });

        let a = self.arm(blocks[0], then)?;
        let b = self.arm(blocks[1], other)?;

        self.merge(cond, blocks, a.into_iter().zip(b), names)
    }

    /// Traces one side of a condition. Returns the variables at its end, and what they are
    /// as operands, if they can be some.
    fn arm<V: Var>(
        &self,
        block: Blk,
        f: impl FnOnce() -> Result<Vec<V>, V::Error>,
    ) -> Result<Vec<(V, Content)>, V::Error> {
        let scope = self.scope();
        let outer = self.enter(block);
        let mut ends = Vec::new();

        for v in f()? {
            let mut content = v.read()?;

            if let Content::Operand(Operand::Traced(x)) = &mut content {
                self.see(x.scope)?;
                // The end of the block still sees it when the scope is closed.
                x.scope = scope;
            }

            ends.push((v, content));
        }
        self.leave(outer);

        Ok(ends)
    }

    /// Ends both sides with the values of the variables that differ, and returns the
    /// variables after the condition.
    fn merge<V: Var>(
        &self,
        cond: Val,
        blocks: [Blk; 2],
        ends: impl Iterator<Item = ((V, Content), (V, Content))>,
        names: &[String],
    ) -> Result<Vec<V>, V::Error> {
        let mut vals = [Vec::new(), Vec::new()];
        let mut out = Vec::new();
        // The variables that need a result, and their types.
        let mut merged = Vec::new();

        for (((a, x), (b, y)), name) in ends.zip(names) {
            if a.same(&b)? {
                out.push(a);
                continue;
            }

            let (x, y) = match (x, y) {
                (Content::Operand(x), Content::Operand(y)) => (x, y),

                (Content::Unset(_), _) | (_, Content::Unset(_)) => {
                    out.push(unset::<V>(name, BRANCH)?);
                    continue;
                }

                _ => {
                    return Err(Fault::Type(format!(
                        "a condition assigns different objects to `{name}`, which is no number"
                    ))
                    .into());
                }
            };

            let (dtype, pair) = self.meet(blocks, [x, y])?;
            for (vals, v) in vals.iter_mut().zip(pair) {
                vals.push(v);
            }

            merged.push((out.len(), dtype));
            out.push(a);
        }

        let results = self.emit(|b| {
            let types: Vec<Ty> = vals[0].iter().map(|&v| b.ty(v)).collect();
            let outer = b.block();

            for (vals, block) in vals.iter().zip(blocks) {
                b.enter(block);
                b.ret(vals);
            }
            b.enter(outer);

            push(b, Op::If, &[cond], &blocks, &types).1
        });

        for ((k, dtype), v) in merged.into_iter().zip(results) {
            out[k] = V::new(self.wrap(v, dtype));
        }

        Ok(out)
    }

    /// Converts two operands to one type and shape, each at the end of its block.
    fn meet(&self, blocks: [Blk; 2], pair: [Operand; 2]) -> Res<(DType, [Val; 2])> {
        let dtype = self.join(&pair)?;
        let outer = self.emit(|b| b.block());

        let mut vals = [Val::NONE; 2];
        for ((slot, x), block) in vals.iter_mut().zip(pair).zip(blocks) {
            self.emit(|b| b.enter(block));
            *slot = self.convert(x, dtype)?;
        }

        let ty = self.common(self.ty(vals[0]), self.ty(vals[1]))?;
        self.emit(|b| {
            for (v, block) in vals.iter_mut().zip(blocks) {
                b.enter(block);
                *v = b.broadcast(*v, ty);
            }
            b.enter(outer);
        });

        Ok((dtype, vals))
    }
}
