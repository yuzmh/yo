//! Sums of products with constants.
//!
//! Rules see two or three operations at once. Address arithmetic cancels over longer
//! distances, so this collects a whole sum as `c1 * x1 + c2 * x2 + .. + c`, merges
//! equal terms, and builds it again if that saves work.

use yo_yl::{Inst, Op, Ty, Val};

use crate::{cost, simplify::Rewriter};

/// The most terms of a sum.
const TERMS: usize = 12;

struct Sum<'a, 'b> {
    rw: &'a Rewriter<'b>,
    terms: Vec<(Val, u64)>,
    constant: u64,
    /// The cost of the operations that nothing else uses.
    old: u32,
}

impl Sum<'_, '_> {
    /// Adds `v * by`, or returns `false` if there is too much.
    fn add(&mut self, v: Val, by: u64, root: bool) -> bool {
        let f = &self.rw.dst;
        if let Some(bits) = f.bits(v) {
            self.constant = self.constant.wrapping_add(bits.wrapping_mul(by));
            return true;
        }
        let inst = f.inst(v);
        let args = f.args(v);
        let once = root || self.rw.uses[v.idx()] <= 1;
        if once {
            let spent = match inst.op {
                Op::Add | Op::Sub => cost(inst.op),
                Op::Mul | Op::Shl if f.bits(args[1]).is_some() => cost(inst.op),
                _ => 0,
            };
            self.old += spent;
            match inst.op {
                Op::Add => return self.add(args[0], by, false) && self.add(args[1], by, false),
                Op::Sub => {
                    return self.add(args[0], by, false)
                        && self.add(args[1], by.wrapping_neg(), false);
                }
                Op::Mul => {
                    if let Some(c) = f.bits(args[1]) {
                        return self.add(args[0], by.wrapping_mul(c), false);
                    }
                }
                Op::Shl => {
                    if let Some(c) = f.bits(args[1]).filter(|&c| c < 64) {
                        return self.add(args[0], by << c, false);
                    }
                }
                _ => {}
            }
        }
        match self.terms.iter_mut().find(|(t, _)| *t == v) {
            Some((_, c)) => *c = c.wrapping_add(by),
            None => self.terms.push((v, by)),
        }

        self.terms.len() <= TERMS
    }
}

/// Returns a cheaper sum that equals the sum or difference `v`.
pub(crate) fn combine(rw: &mut Rewriter<'_>, v: Val, depth: u32) -> Option<Val> {
    let inst = *rw.dst.inst(v);
    if !matches!(inst.op, Op::Add | Op::Sub) {
        return None;
    }
    let mut sum = Sum {
        rw,
        terms: Vec::new(),
        constant: 0,
        old: 0,
    };
    if !sum.add(v, 1, true) {
        return None;
    }
    let mask = inst.ty.elem().mask();
    let (old, constant) = (sum.old, sum.constant & mask);
    let mut terms: Vec<(Val, u64)> = (sum.terms.into_iter())
        .map(|(v, c)| (v, c & mask))
        .filter(|(_, c)| *c != 0)
        .collect();
    // Terms that are added come first, so that the others need no negation.
    let negative = |c: u64| c > mask >> 1;
    terms.sort_by_key(|&(v, c)| (negative(c), v));

    let minus = |c: u64| c.wrapping_neg() & mask;
    let scale = |c: u64| {
        let c = if negative(c) { minus(c) } else { c };
        match c {
            1 => 0,
            c if c.is_power_of_two() => cost(Op::Shl),
            _ => cost(Op::Mul),
        }
    };
    let parts = terms.len() as u32 + u32::from(constant != 0);
    let new: u32 = terms.iter().map(|&(_, c)| scale(c)).sum::<u32>() + parts.saturating_sub(1);
    let lead = terms.first().is_some_and(|&(_, c)| negative(c)) && constant == 0;
    if new + u32::from(lead) >= old {
        return None;
    }

    build(rw, inst.ty, &terms, constant, depth)
}

fn build(
    rw: &mut Rewriter<'_>,
    ty: Ty,
    terms: &[(Val, u64)],
    mut constant: u64,
    depth: u32,
) -> Option<Val> {
    let mask = ty.elem().mask();
    let mut out: Option<Val> = None;
    for &(x, c) in terms {
        let negative = c > mask >> 1;
        let c = if negative { c.wrapping_neg() & mask } else { c };
        let c = rw.constant(ty, c);
        let x = rw.emit(Inst::new(Op::Mul, ty, &[x, c]), depth + 1);
        rw.uses[x.idx()] += 1;
        let new = match (out, negative) {
            (None, false) => x,
            (None, true) => {
                let base = rw.constant(ty, std::mem::take(&mut constant));
                rw.emit(Inst::new(Op::Sub, ty, &[base, x]), depth + 1)
            }
            (Some(sum), false) => rw.emit(Inst::new(Op::Add, ty, &[sum, x]), depth + 1),
            (Some(sum), true) => rw.emit(Inst::new(Op::Sub, ty, &[sum, x]), depth + 1),
        };
        rw.uses[new.idx()] += 1;
        out = Some(new);
    }
    let c = rw.constant(ty, constant);

    Some(match out {
        Some(sum) if constant != 0 => rw.emit(Inst::new(Op::Add, ty, &[sum, c]), depth + 1),
        Some(sum) => sum,
        None => c,
    })
}
