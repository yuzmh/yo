//! Sums of products with constants.
//!
//! Rules see two or three operations at once. Address arithmetic cancels over longer
//! distances, so this collects a whole sum as `c1 * x1 + c2 * x2 + .. + c`, merges
//! equal terms, and builds it again if that saves work.

use yo_yl::{Flags, Func, Inst, Op, Scalar, Ty, Val};

use crate::{cost, simp::Rewriter};

/// The most terms of a sum.
const TERMS: usize = 12;

/// A sum that is being collected. Every addition and subtraction comes by here, so it
/// lives on the stack.
struct Sum<'a> {
    func: &'a Func,
    uses: &'a [u32],

    /// Values and their factors, of which `len` are in use.
    terms: [(Val, u64); TERMS],
    len: usize,

    constant: u64,

    /// Whether every operation is a sum or product that promises not to wrap without
    /// sign. Then no part of the sum wraps, in whatever order it is built.
    nuw: bool,

    /// The cost of the operations that nothing else uses.
    old: u32,

    /// Whether a part has another user.
    blocked: bool,
}

impl Sum<'_> {
    /// Adds `v * by`, or returns `false` if there is too much.
    fn add(&mut self, v: Val, by: u64, root: bool) -> bool {
        let f = self.func;

        if let Some(bits) = f.bits(v) {
            self.constant = self.constant.wrapping_add(bits.wrapping_mul(by));
            return true;
        }

        // What has another user stays, so looking into it saves nothing.
        if !root && self.uses[v.idx()] > 1 {
            self.blocked |= matches!(f.inst(v).op, Op::Add | Op::Sub | Op::Mul | Op::Shl);

            return self.term(v, by);
        }

        let inst = f.inst(v);
        let args = f.args(v);
        let nuw = self.nuw;
        self.nuw &= inst.flags.has(Flags::NUW) && inst.op != Op::Sub;

        match inst.op {
            Op::Add => {
                self.old += cost(inst.op);

                self.add(args[0], by, false) && self.add(args[1], by, false)
            }

            Op::Sub => {
                self.old += cost(inst.op);

                self.add(args[0], by, false) && self.add(args[1], by.wrapping_neg(), false)
            }

            Op::Mul | Op::Shl => {
                let Some(c) = f.bits(args[1]) else {
                    self.nuw = nuw;
                    return self.term(v, by);
                };
                self.old += cost(inst.op);

                match inst.op {
                    Op::Mul => self.add(args[0], by.wrapping_mul(c), false),
                    _ if c < 64 => self.add(args[0], by << c, false),
                    _ => self.term(v, by),
                }
            }

            _ => {
                self.nuw = nuw;

                self.term(v, by)
            }
        }
    }

    /// Adds `v * by` without looking into `v`.
    fn term(&mut self, v: Val, by: u64) -> bool {
        if let Some((_, c)) = self.terms[..self.len].iter_mut().find(|(t, _)| *t == v) {
            *c = c.wrapping_add(by);
            return true;
        }

        if self.len == TERMS {
            return false;
        }

        self.terms[self.len] = (v, by);
        self.len += 1;

        true
    }
}

/// Splits a factor into whether it is negative, and its magnitude.
fn signed(elem: Scalar, c: u64) -> (bool, u64) {
    let mask = elem.mask();

    if c > mask >> 1 {
        (true, c.wrapping_neg() & mask)
    } else {
        (false, c)
    }
}

/// Returns a cheaper sum that equals the sum or difference `v`.
pub(crate) fn combine(rw: &mut Rewriter<'_>, v: Val, depth: u32) -> Option<Val> {
    let inst = *rw.dst.inst(v);

    if !matches!(inst.op, Op::Add | Op::Sub) {
        return None;
    }

    let mut sum = Sum {
        func: &rw.dst,
        uses: &rw.uses,
        terms: [(Val::NONE, 0); TERMS],
        len: 0,
        constant: 0,
        nuw: true,
        old: 0,
        blocked: false,
    };

    let fits = sum.add(v, 1, true);

    let Sum {
        mut terms,
        len,
        constant,
        nuw,
        old,
        blocked,
        ..
    } = sum;

    rw.blocked |= blocked;

    if !fits {
        return None;
    }

    let elem = inst.ty.elem();
    let constant = constant & elem.mask();

    // Terms that are added come first, so that the others need no negation. Those
    // that cancelled go to the end.
    for (_, c) in &mut terms[..len] {
        *c &= elem.mask();
    }

    terms[..len].sort_unstable_by_key(|&(v, c)| (c == 0, signed(elem, c).0, v));

    let count = terms[..len].iter().take_while(|(_, c)| *c != 0).count();
    let terms = &terms[..count];

    let scale = |c: u64| match signed(elem, c).1 {
        1 => 0,
        c if c.is_power_of_two() => cost(Op::Shl),
        _ => cost(Op::Mul),
    };
    let products: u32 = terms.iter().map(|&(_, c)| scale(c)).sum();

    // Without anything to subtract from, the first term needs a negation.
    let parts = count as u32 + u32::from(constant != 0);
    let negate = constant == 0 && terms.first().is_some_and(|&(_, c)| signed(elem, c).0);
    let new = products + parts.saturating_sub(1) + u32::from(negate);

    if new >= old {
        return None;
    }

    let positive = |&(_, c): &(Val, u64)| !signed(elem, c).0;
    let flags = if nuw && terms.iter().all(positive) {
        Flags::NUW
    } else {
        Flags::NONE
    };

    Some(build(rw, inst.ty, terms, constant, flags, depth))
}

/// Emits a sum whose negative terms come last.
fn build(
    rw: &mut Rewriter<'_>,
    ty: Ty,
    terms: &[(Val, u64)],
    mut constant: u64,
    flags: Flags,
    depth: u32,
) -> Val {
    let mut out: Option<Val> = None;
    let inst = |op, a, b| Inst::new(op, ty, &[a, b]).with_flags(flags);

    for &(x, c) in terms {
        let (negative, c) = signed(ty.elem(), c);
        let c = rw.constant(ty, c);
        let x = rw.emit(inst(Op::Mul, x, c), depth + 1);
        rw.uses[x.idx()] += 1;

        let new = match (out, negative) {
            (None, false) => x,

            (None, true) => {
                // Nothing is positive, so the constant takes the first place.
                let base = rw.constant(ty, std::mem::take(&mut constant));
                rw.emit(inst(Op::Sub, base, x), depth + 1)
            }

            (Some(sum), false) => rw.emit(inst(Op::Add, sum, x), depth + 1),
            (Some(sum), true) => rw.emit(inst(Op::Sub, sum, x), depth + 1),
        };

        rw.uses[new.idx()] += 1;
        out = Some(new);
    }

    let c = rw.constant(ty, constant);

    match out {
        Some(sum) if constant != 0 => rw.emit(inst(Op::Add, sum, c), depth + 1),
        Some(sum) => sum,
        None => c,
    }
}
