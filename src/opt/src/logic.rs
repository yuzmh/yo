//! Minimal logic for functions of up to three values.
//!
//! A bitwise expression of three values is one of 256 functions. The cheapest way to
//! compute each from `and`, `or`, `xor` and `not` is found once, by search.

use std::sync::LazyLock;

use yo_yl::{Inst, Op, Ty, Val};

use crate::simp::Rewriter;

/// The truth tables of the three values.
const LEAF: [u8; 3] = [0xF0, 0xCC, 0xAA];

/// The most operations of an expression that is looked at.
const LIMIT: u8 = 12;

/// How to compute a function: its cost, and the last operation.
#[derive(Clone, Copy)]
struct Way {
    cost: u8,
    op: Op,

    /// The truth tables of the operands.
    args: [u8; 2],
}

/// The best way for each truth table.
static TABLE: LazyLock<[Way; 256]> = LazyLock::new(|| {
    let unknown = Way {
        cost: u8::MAX,
        op: Op::Const,
        args: [0; 2],
    };
    let mut out = [unknown; 256];

    // Constants and the values themselves are free.
    for table in [0, 0xFF, LEAF[0], LEAF[1], LEAF[2]] {
        out[table as usize].cost = 0;
    }

    // Every function needs at most six operations. In each round, all functions of
    // a lower cost are known, so the first way that is found is the best.
    for cost in 1..=6 {
        for a in 0..=255u8 {
            for b in a..=255 {
                let (x, y) = (out[a as usize].cost, out[b as usize].cost);

                if x == u8::MAX || y == u8::MAX || x + y + 1 != cost {
                    continue;
                }

                for (op, table) in [(Op::And, a & b), (Op::Or, a | b), (Op::Xor, a ^ b)] {
                    let way = &mut out[table as usize];

                    if way.cost > cost {
                        let args = [a, b];
                        *way = Way { cost, op, args };
                    }
                }
            }
        }
    }

    out
});

/// The logic below a value.
struct Logic<'a, 'b> {
    rw: &'a Rewriter<'b>,

    /// The values that it combines, of which `len` are known.
    leaves: [Val; 3],
    len: usize,

    /// The operations that nothing else uses.
    old: u8,

    /// Whether one of the values is logic with another user.
    blocked: bool,
}

impl Logic<'_, '_> {
    /// Returns the truth table of `v`, or `None` if it has more than three values.
    fn table(&mut self, v: Val, root: bool) -> Option<u8> {
        let f = &self.rw.dst;
        let inst = f.inst(v);

        match inst.bits() {
            Some(0) => return Some(0),
            Some(bits) if bits == inst.ty.elem().mask() => return Some(0xFF),
            _ => {}
        }

        let is_logic = matches!(inst.op, Op::And | Op::Or | Op::Xor);
        let once = root || self.rw.uses[v.idx()] <= 1;
        self.blocked |= is_logic && !once;

        if is_logic && once && self.old < LIMIT {
            self.old += 1;

            let args = f.args(v);
            let a = self.table(args[0], false)?;
            let b = self.table(args[1], false)?;

            return Some(match inst.op {
                Op::And => a & b,
                Op::Or => a | b,
                _ => a ^ b,
            });
        }

        if let Some(at) = self.leaves[..self.len].iter().position(|&l| l == v) {
            return Some(LEAF[at]);
        }

        *self.leaves.get_mut(self.len)? = v;
        self.len += 1;

        Some(LEAF[self.len - 1])
    }
}

/// Returns cheaper logic that equals `v`.
pub(crate) fn minimize(rw: &mut Rewriter<'_>, v: Val, depth: u32) -> Option<Val> {
    let inst = *rw.dst.inst(v);

    if !matches!(inst.op, Op::And | Op::Or | Op::Xor) {
        return None;
    }

    let mut logic = Logic {
        rw,
        leaves: [Val::NONE; 3],
        len: 0,
        old: 0,
        blocked: false,
    };

    let table = logic.table(v, true);
    let Logic {
        leaves,
        len,
        old,
        blocked,
        ..
    } = logic;

    rw.blocked |= blocked;
    let table = table?;

    if TABLE[table as usize].cost >= old {
        return None;
    }

    Some(build(rw, table, inst.ty, &leaves[..len], depth))
}

/// Emits the best way to compute a truth table.
fn build(rw: &mut Rewriter<'_>, table: u8, ty: Ty, leaves: &[Val], depth: u32) -> Val {
    if let Some(k) = LEAF[..leaves.len()].iter().position(|&l| l == table) {
        return leaves[k];
    }

    if table == 0 || table == 0xFF {
        return rw.constant(ty, if table == 0 { 0 } else { u64::MAX });
    }

    let way = TABLE[table as usize];
    let args = way.args.map(|a| build(rw, a, ty, leaves, depth));
    let new = rw.emit(Inst::new(way.op, ty, &args), depth + 1);

    for a in args {
        rw.uses[a.idx()] += 1;
    }

    new
}
