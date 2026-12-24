//! Minimal logic for functions of up to three values.
//!
//! A bitwise expression of three values is one of 256 functions. The cheapest way to
//! compute each from `and`, `or`, `xor` and `not` is found once, by search.

use std::sync::LazyLock;

use yo_yl::{Inst, Op, Val};

use crate::simplify::Rewriter;

/// The truth tables of the three values.
const LEAF: [u8; 3] = [0xF0, 0xCC, 0xAA];

/// How to compute a function: its cost, and the last operation.
#[derive(Clone, Copy)]
struct Way {
    cost: u8,
    op: Op,
    args: [u8; 2],
}

/// The best way for each truth table.
static TABLE: LazyLock<[Way; 256]> = LazyLock::new(|| {
    let mut out = [Way {
        cost: u8::MAX,
        op: Op::Const,
        args: [0; 2],
    }; 256];
    for t in [0, 0xFF, LEAF[0], LEAF[1], LEAF[2]] {
        out[t as usize].cost = 0;
    }

    // Every function needs at most six operations. In each round, all functions of
    // the current cost are known, so the first way that is found is the best.
    for cost in 1..=8u8 {
        for a in 0..=255u8 {
            for b in a..=255 {
                let (ca, cb) = (out[a as usize].cost, out[b as usize].cost);
                if ca == u8::MAX || cb == u8::MAX || ca + cb + 1 != cost {
                    continue;
                }
                for (op, t) in [(Op::And, a & b), (Op::Or, a | b), (Op::Xor, a ^ b)] {
                    if out[t as usize].cost > cost {
                        out[t as usize] = Way {
                            cost,
                            op,
                            args: [a, b],
                        };
                    }
                }
            }
        }
    }

    out
});

/// Collects the logic below `v`. Returns its truth table, or `None` if it has more
/// than three values.
fn collect(
    rw: &Rewriter<'_>,
    v: Val,
    root: bool,
    leaves: &mut Vec<Val>,
    old: &mut u8,
) -> Option<u8> {
    let f = &rw.dst;
    let inst = f.inst(v);
    match inst.bits() {
        Some(0) => return Some(0),
        Some(bits) if bits == inst.ty.elem().mask() => return Some(0xFF),
        _ => {}
    }
    let logic = matches!(inst.op, Op::And | Op::Or | Op::Xor);
    if logic && (root || rw.uses[v.idx()] <= 1) && *old < 12 {
        *old += 1;
        let args = f.args(v);
        let a = collect(rw, args[0], false, leaves, old)?;
        let b = collect(rw, args[1], false, leaves, old)?;
        return Some(match inst.op {
            Op::And => a & b,
            Op::Or => a | b,
            _ => a ^ b,
        });
    }

    let at = leaves.iter().position(|&l| l == v).unwrap_or_else(|| {
        leaves.push(v);
        leaves.len() - 1
    });

    LEAF.get(at).copied()
}

/// Returns cheaper logic that equals `v`.
pub(crate) fn minimize(rw: &mut Rewriter<'_>, v: Val, depth: u32) -> Option<Val> {
    let inst = *rw.dst.inst(v);
    if !matches!(inst.op, Op::And | Op::Or | Op::Xor) {
        return None;
    }
    let (mut leaves, mut old) = (Vec::with_capacity(4), 0);
    let table = collect(rw, v, true, &mut leaves, &mut old)?;
    if TABLE[table as usize].cost >= old {
        return None;
    }

    Some(build(rw, table, inst, &leaves, depth))
}

fn build(rw: &mut Rewriter<'_>, table: u8, like: Inst, leaves: &[Val], depth: u32) -> Val {
    if let Some(k) = LEAF[..leaves.len()].iter().position(|&l| l == table) {
        return leaves[k];
    }
    if matches!(table, 0 | 0xFF) {
        let bits = if table == 0 { 0 } else { u64::MAX };
        return rw.constant(like.ty, bits);
    }
    let way = TABLE[table as usize];
    let args = way.args.map(|a| build(rw, a, like, leaves, depth));
    let new = rw.emit(Inst::new(way.op, like.ty, &args), depth + 1);
    for a in args {
        rw.uses[a.idx()] += 1;
    }

    new
}
