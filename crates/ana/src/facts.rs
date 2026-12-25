//! Facts about all values of a kernel.

use yo_yl::{Blk, Class, Func, Inst, Op, ParamKind, Scalar, Ty, Val};

use crate::{Fact, Real, xfer::low};

/// A fact for each value, computed in one pass over the program.
///
/// ```
/// use yo_ana::Facts;
/// use yo_yl::{Builder, Op, Ty};
///
/// let mut b = Builder::new("f");
/// let i = b.group_id(0);
/// let mask = b.int(Ty::I32, 0b1100);
/// let v = b.binary(Op::And, i, mask);
///
/// let facts = Facts::new(&b.finish());
/// let fact = facts.get(v);
///
/// assert_eq!((fact.max, fact.trailing()), (12, 2));
/// ```
#[derive(Clone, Debug)]
pub struct Facts(Vec<Fact>);

impl Facts {
    /// Returns what is known without running the kernel.
    pub fn new(f: &Func) -> Self {
        // Constants and parameters stand in no block, so `block` does not see them.
        let first = (0..f.len() as u32).map(|v| {
            let inst = f.inst(Val(v));

            match inst.op {
                Op::Const | Op::Param => leaf(f, inst),
                _ => Fact::any(inst.ty.elem()),
            }
        });

        let mut out = Self(first.collect());
        out.block(f, Blk::ENTRY);

        out
    }

    /// Returns what is known about a value.
    pub fn get(&self, v: Val) -> &Fact {
        &self.0[v.idx()]
    }

    /// Finds the facts of a block and of the blocks inside.
    fn block(&mut self, f: &Func, b: Blk) {
        for &v in &f.block(b).insts {
            let inst = f.inst(v);

            match inst.op {
                Op::Loop | Op::Repeat => self.cycle(f, v),

                Op::If => {
                    let [then, other] = inst.arms();
                    self.block(f, then);
                    self.block(f, other);

                    let ends = yields(f, then).iter().zip(yields(f, other));

                    for (r, (&a, &b)) in f.results(v).zip(ends) {
                        self.0[r.idx()] = self.get(a).join(self.get(b));
                    }
                }

                _ => self.0[v.idx()] = Self::of(f, inst, |a| self.0[a.idx()]),
            }
        }
    }

    /// Finds what stays true of the carried values of a loop.
    ///
    /// Assumes that the first values describe all of them. Where the body proves
    /// that wrong, it gives up on the value, and tries again.
    fn cycle(&mut self, f: &Func, v: Val) {
        let inst = f.inst(v);
        let body = inst.body();

        // Parameters are the counter, if there is one, and then the carried values.
        let mut params = f.block(body).params();
        let mut init = f.args(v);
        let mut next = yields(f, body);

        if inst.op == Op::Loop {
            let [lo, hi, step] = [0, 1, 2].map(|k| self.get(init[k]));
            let count = params.next().expect("a loop has a counter");

            self.0[count.idx()] = counter(lo, hi, step);
            init = &init[3..];
        } else {
            // The condition of a `Repeat` stands before the values.
            next = &next[1..];
        }

        let params: Vec<Val> = params.collect();
        let mut state: Vec<Fact> = init.iter().map(|&a| *self.get(a)).collect();
        let mut first = true;
        let mut stable = false;

        // A round is right only if it changes nothing. Each one after the first
        // gives up on a value or is the last, so this ends.
        while !stable {
            for (p, s) in params.iter().zip(&state) {
                self.0[p.idx()] = *s;
            }

            self.block(f, body);
            stable = true;

            for (s, &a) in state.iter_mut().zip(next) {
                let both = s.join(self.get(a));

                if both == *s {
                    continue;
                }

                // The class of a number settles quickly, a range does not.
                *s = if first && both.elem.is_float() {
                    both
                } else {
                    Fact::any(s.elem)
                };

                stable = false;
            }

            first = false;
        }

        for (r, s) in f.results(v).zip(state) {
            self.0[r.idx()] = s;
        }
    }

    /// Returns what is known about the result of an instruction, where `get` tells
    /// about its operands. Loops and conditions are not instructions of this kind.
    pub fn of(f: &Func, inst: &Inst, get: impl Fn(Val) -> Fact) -> Fact {
        let elem = inst.ty.elem();
        let args = f.inst_args(inst);

        if inst.op.has(Class::ELEM) {
            let mut facts = [Fact::any(elem); 3];

            for (slot, &a) in facts.iter_mut().zip(args) {
                *slot = get(a);
            }

            // Equal operands say more than equal facts.
            if let [a, b] = args
                && a == b
                && let Some(truth) = reflexive(inst.op, facts[0].real)
            {
                return Fact::truth(Some(truth));
            }

            return Fact::transfer(inst.op, inst.flags, elem, &facts[..args.len()]);
        }

        match inst.op {
            Op::Const | Op::Param => leaf(f, inst),

            Op::Splat | Op::Reshape | Op::Broadcast | Op::Permute | Op::Extract | Op::Lookup => {
                get(args[0])
            }

            Op::Insert => get(args[0]).join(&get(args[1])),
            Op::Compress => get(args[0]).join(&Fact::exact(elem, 0)),

            Op::Iota => below(elem, f.count(inst.ty)),

            Op::GroupId => Fact::srange(elem, 0, i64::from(i32::MAX) - 1),
            Op::Grid => Fact::srange(elem, 1, i64::from(i32::MAX)),
            Op::LocalId => below(elem, f.threads),
            Op::SubId => below(elem, (f.threads / f.subgroup.max(1)).max(1)),

            Op::Reduce | Op::Scan | Op::SubReduce | Op::SubScan => {
                combined(inst.monoid(), get(args[0]))
            }

            _ => Fact::any(elem),
        }
    }
}

/// Returns the values that the block of a loop or condition gives.
pub(crate) fn yields(f: &Func, b: Blk) -> &[Val] {
    let end = f.terminator(b).expect("verified");

    f.args(end)
}

/// Returns what is known about a constant or a parameter.
fn leaf(f: &Func, inst: &Inst) -> Fact {
    let elem = inst.ty.elem();

    if let Some(bits) = inst.bits() {
        return Fact::exact(elem, bits);
    }

    match f.params[inst.imm() as usize].kind {
        ParamKind::Scalar {
            range: Some((min, max)),
        } if elem.is_int() => Fact::srange(elem, min, max),
        _ => Fact::any(elem),
    }
}

/// Returns what is known about the counter of a loop from its first value, its end and
/// its step.
///
/// ```
/// use yo_ana::{Fact, counter};
/// use yo_yl::Scalar;
///
/// let [lo, hi, step] = [0, 100, 8].map(|v| Fact::exact(Scalar::I32, v));
/// let i = counter(&lo, &hi, &step);
///
/// assert_eq!((i.min, i.max, i.trailing()), (0, 99, 3));
/// ```
pub fn counter(lo: &Fact, hi: &Fact, step: &Fact) -> Fact {
    // The body runs only if the counter is below the end.
    let max = hi.smax.saturating_sub(1).max(lo.smin);

    // It never wraps, so it is a sum of the first value and whole steps.
    let zeros = lo.trailing().min(step.trailing());

    Fact::srange(lo.elem, lo.smin, max).meet(&Fact::bits(lo.elem, low(zeros), 0))
}

/// Returns that an index is less than `count`, which is not zero.
fn below(elem: Scalar, count: u32) -> Fact {
    Fact::range(elem, 0, u64::from(count) - 1)
}

/// Compares a value with itself, if `op` is a comparison. `real` has its classes.
fn reflexive(op: Op, real: Real) -> Option<bool> {
    match op {
        Op::Eq | Op::Ule | Op::Sle => Some(true),
        Op::Ne | Op::Ult | Op::Slt | Op::FLt => Some(false),
        Op::FEq | Op::FLe if !real.may(Real::NAN) => Some(true),
        Op::FNe if !real.may(Real::NAN) => Some(false),
        _ => None,
    }
}

/// Returns what is known after `op` combined any number of elements in some order,
/// where `from` holds for each.
fn combined(op: Op, from: Fact) -> Fact {
    let elem = from.elem;

    match op {
        // The result has the bits that the elements have in common.
        Op::And | Op::Or => Fact::bits(elem, from.zero, from.one),

        // The result is one of the elements.
        Op::UMin | Op::UMax | Op::SMin | Op::SMax => from,

        _ if elem.is_float() => {
            let mut out = Fact::any(elem);
            out.real = from.real;

            // Results become operands: `inf - inf` needs two overflows first.
            loop {
                let next = out.real.join(Real::transfer(op, out.real, out.real));

                if next == out.real {
                    return out;
                }

                out.real = next;
            }
        }

        _ => Fact::any(elem),
    }
}

/// Returns what a true or false condition tells about a value that it compares.
/// The result is the value and what else is known about it.
pub fn refine(f: &Func, cond: Val, truth: bool, get: impl Fn(Val) -> Fact) -> Vec<(Val, Fact)> {
    let mut out = Vec::new();
    let mut work = vec![(cond, truth)];

    while let Some((cond, truth)) = work.pop() {
        let op = f.inst(cond).op;
        let args = f.args(cond);

        match op {
            // Both sides of a true `and` hold, both of a false `or` do not.
            Op::And if truth => work.extend(args.iter().map(|&a| (a, true))),
            Op::Or if !truth => work.extend(args.iter().map(|&a| (a, false))),

            Op::Eq | Op::Ne if truth == (op == Op::Eq) => {
                out.push((args[0], get(args[1])));
                out.push((args[1], get(args[0])));
            }

            // One value is ruled out, which tells something at the end of a range.
            Op::Eq | Op::Ne => {
                for (v, other) in [(args[0], args[1]), (args[1], args[0])] {
                    if let Some(c) = get(other).known() {
                        out.push((v, except(&get(v), c)));
                    }
                }
            }

            // The opposite of a Boolean.
            Op::Xor if f.bits(args[1]) == Some(1) && f.ty(cond) == Ty::BOOL => {
                work.push((args[0], !truth));
            }

            Op::Ult | Op::Ule | Op::Slt | Op::Sle => {
                // A false comparison is a true one of the exchanged operands.
                let (low, high) = if truth {
                    (args[0], args[1])
                } else {
                    (args[1], args[0])
                };
                let (l, h) = (get(low), get(high));

                // How far the operands are apart at least.
                let gap = matches!(op, Op::Ult | Op::Slt) == truth;

                if matches!(op, Op::Slt | Op::Sle) {
                    let max = h.smax.saturating_sub(i64::from(gap));
                    let min = l.smin.saturating_add(i64::from(gap));

                    out.push((low, Fact::srange(l.elem, i64::MIN, max)));
                    out.push((high, Fact::srange(l.elem, min, i64::MAX)));
                } else {
                    let max = h.max.saturating_sub(u64::from(gap));
                    let min = l.min.saturating_add(u64::from(gap));

                    out.push((low, Fact::range(l.elem, 0, max)));
                    out.push((high, Fact::range(l.elem, min, u64::MAX)));
                }
            }

            _ => {}
        }
    }

    out.retain(|(v, fact)| f.inst(*v).op != Op::Const && !fact.is_empty());

    out
}

/// Returns what is known about an integer that is not `c`.
fn except(fact: &Fact, c: u64) -> Fact {
    let mut out = *fact;
    let signed = fact.elem.signed(c);

    out.min = out.min.saturating_add(u64::from(out.min == c));
    out.max = out.max.saturating_sub(u64::from(out.max == c));
    out.smin = out.smin.saturating_add(i64::from(out.smin == signed));
    out.smax = out.smax.saturating_sub(i64::from(out.smax == signed));

    out.tighten()
}

/// Returns how often the body of a counted loop runs, if that is known.
pub fn trips(f: &Func, v: Val) -> Option<u64> {
    let args = f.args(v);
    let elem = f.ty(args[0]).elem();

    let bound = |k: usize| f.bits(args[k]).map(|b| elem.signed(b));
    let (lo, hi, step) = (bound(0)?, bound(1)?, bound(2)?);

    if step <= 0 {
        return None;
    }

    if hi <= lo {
        return Some(0);
    }

    Some(hi.abs_diff(lo).div_ceil(step as u64))
}
