//! Facts about all values of a kernel.

use yo_yl::{Blk, Class, Func, Inst, Op, ParamKind, Val};

use crate::Fact;

/// A fact for each value, computed in one pass over the program.
#[derive(Clone, Debug)]
pub struct Facts(Vec<Fact>);

impl Facts {
    /// Returns what is known without running the kernel.
    pub fn new(f: &Func) -> Self {
        let mut out = Self(Vec::with_capacity(f.len()));
        for v in (0..f.len() as u32).map(Val) {
            let inst = f.inst(v);
            out.0.push(match inst.op {
                Op::Const | Op::Param => leaf(f, inst),
                _ => Fact::any(inst.ty.elem()),
            });
        }
        out.block(f, Blk::ENTRY);

        out
    }

    /// Returns what is known about a value.
    pub fn get(&self, v: Val) -> &Fact {
        &self.0[v.idx()]
    }

    fn block(&mut self, f: &Func, b: Blk) {
        for &v in &f.block(b).insts {
            let inst = f.inst(v);
            match inst.op {
                Op::Loop => {
                    let args = f.args(v);
                    let counter = counter([0, 1, 2].map(|k| self.0[args[k].idx()]));
                    let init = args[3..].iter().map(|a| self.0[a.idx()]).collect();
                    self.carry(f, v, 0, Some(counter), init);
                }
                Op::Repeat => {
                    let init = f.args(v).iter().map(|a| self.0[a.idx()]).collect();
                    self.carry(f, v, 1, None, init);
                }
                Op::If => {
                    let [then, other] = inst.arms();
                    self.block(f, then);
                    self.block(f, other);
                    let ends = [then, other].map(|b| f.terminator(b).expect("verified"));
                    for (k, r) in f.results(v).enumerate() {
                        let [a, b] = ends.map(|e| self.0[f.args(e)[k].idx()]);
                        self.0[r.idx()] = a.join(&b);
                    }
                }
                _ => self.0[v.idx()] = Self::of(f, inst, |a| self.0[a.idx()]),
            }
        }
    }

    /// Finds what stays true of the carried values of a loop.
    fn carry(&mut self, f: &Func, v: Val, skip: usize, counter: Option<Fact>, init: Vec<Fact>) {
        let body = f.inst(v).body();
        let mut state = init;
        // Assume that the first values describe all of them. Where the body proves
        // that wrong, give up on the value, and try again.
        for round in 0..3 {
            let mut params = f.block(body).params();
            if let Some(counter) = counter {
                let p = params.next().expect("a loop has a counter");
                self.0[p.idx()] = counter;
            }
            for (p, s) in params.zip(&state) {
                self.0[p.idx()] = *s;
            }
            self.block(f, body);

            let end = f.terminator(body).expect("verified");
            let mut stable = true;
            for (s, a) in state.iter_mut().zip(&f.args(end)[skip..]) {
                let next = s.join(&self.0[a.idx()]);
                if next != *s {
                    stable = false;
                    // The class of a number settles quickly, a range does not.
                    *s = if round == 0 && next.elem.is_float() {
                        next
                    } else {
                        Fact::any(s.elem)
                    };
                }
            }
            if stable {
                break;
            }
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
            if args.len() == 2 && args[0] == args[1] {
                match inst.op {
                    Op::Eq | Op::Ule | Op::Sle => return Fact::truth(Some(true)),
                    Op::Ne | Op::Ult | Op::Slt | Op::FLt => return Fact::truth(Some(false)),
                    Op::FEq | Op::FNe | Op::FLe if !facts[0].real.may(crate::Real::NAN) => {
                        return Fact::truth(Some(inst.op != Op::FNe));
                    }
                    _ => {}
                }
            }
            return Fact::transfer(inst.op, inst.flags, elem, &facts[..args.len()]);
        }

        match inst.op {
            Op::Const | Op::Param => leaf(f, inst),
            Op::Splat | Op::Reshape | Op::Broadcast | Op::Permute | Op::Extract => get(args[0]),
            Op::Insert => get(args[0]).join(&get(args[1])),
            Op::Iota => Fact::range(elem, 0, u64::from(f.count(inst.ty)) - 1),
            Op::GroupId => Fact::srange(elem, 0, i64::from(i32::MAX) - 1),
            Op::Grid => Fact::srange(elem, 1, i64::from(i32::MAX)),
            Op::LocalId => Fact::range(elem, 0, u64::from(f.threads) - 1),
            Op::SubId => Fact::range(elem, 0, u64::from(f.threads / f.subgroup.max(1)).max(1) - 1),
            Op::Reduce | Op::Scan | Op::SubReduce | Op::SubScan => match inst.monoid() {
                Op::And | Op::Or | Op::UMin | Op::UMax | Op::SMin | Op::SMax => {
                    // The result is one of the elements, or has their common bits.
                    let from = get(args[0]);
                    if matches!(inst.monoid(), Op::And | Op::Or) {
                        Fact::bits(elem, from.zero, from.one)
                    } else {
                        from
                    }
                }
                op => {
                    let from = get(args[0]);
                    let mut out = Fact::any(elem);
                    if elem.is_float() {
                        out.real = crate::Real::transfer(op, &[from.real, from.real]);
                        out.real = out.real.join(from.real);
                    }
                    out
                }
            },
            _ => Fact::any(elem),
        }
    }
}

/// Returns what is known about the counter of a loop with the given bounds.
fn counter([lo, hi, _]: [Fact; 3]) -> Fact {
    // The body runs only if the counter is below the end.
    let max = hi.smax.saturating_sub(1).max(lo.smin);

    Fact::srange(lo.elem, lo.smin, max)
}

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

/// Returns what a true or false condition tells about a value that it compares.
/// The result is the value and what else is known about it.
pub fn refine(f: &Func, cond: Val, truth: bool, get: impl Fn(Val) -> Fact) -> Vec<(Val, Fact)> {
    let mut out = Vec::new();
    let mut work = vec![(cond, truth)];
    while let Some((cond, truth)) = work.pop() {
        let inst = f.inst(cond);
        let args = f.args(cond);
        match inst.op {
            // Both sides of a true `and` hold, both of a false `or` do not.
            Op::And if truth => work.extend(args.iter().map(|&a| (a, true))),
            Op::Or if !truth => work.extend(args.iter().map(|&a| (a, false))),
            Op::Eq | Op::Ne if truth == (inst.op == Op::Eq) => {
                out.push((args[0], get(args[1])));
                out.push((args[1], get(args[0])));
            }
            Op::Ult | Op::Ule | Op::Slt | Op::Sle => {
                let signed = matches!(inst.op, Op::Slt | Op::Sle);
                let strict = matches!(inst.op, Op::Ult | Op::Slt) == truth;
                // The least and the greatest of the two operands.
                let (l, g) = if truth {
                    (args[0], args[1])
                } else {
                    (args[1], args[0])
                };
                let (fl, fg) = (get(l), get(g));
                let one = u64::from(strict);
                if signed {
                    let top = fg.smax.saturating_sub(one as i64);
                    let low = fl.smin.saturating_add(one as i64);
                    out.push((l, Fact::srange(fl.elem, i64::MIN, top)));
                    out.push((g, Fact::srange(fl.elem, low, i64::MAX)));
                } else {
                    let top = fg.max.saturating_sub(one);
                    let low = fl.min.saturating_add(one);
                    out.push((l, Fact::range(fl.elem, 0, top)));
                    out.push((g, Fact::range(fl.elem, low, u64::MAX)));
                }
            }
            _ => {}
        }
    }
    out.retain(|(v, fact)| f.inst(*v).op != Op::Const && !fact.is_empty());

    out
}

/// Returns how often the body of a counted loop runs, if that is known.
pub fn trips(f: &Func, v: Val) -> Option<u64> {
    let args = f.args(v);
    let elem = f.ty(args[0]).elem();
    let at = |k: usize| {
        let shift = 64 - elem.bits();
        f.bits(args[k]).map(|b| (b as i64) << shift >> shift)
    };
    let (lo, hi, step) = (at(0)?, at(1)?, at(2)?);
    if step <= 0 {
        return None;
    }

    Some(
        hi.saturating_sub(lo)
            .max(0)
            .unsigned_abs()
            .div_ceil(step as u64),
    )
}
