//! A fast version of kernels that check bounds.
//!
//! An access with `boundary=True` compares every element with the extent. Only the
//! last groups of a grid ever reach past it. This pass tests once for each group
//! whether all elements are inside, and runs a copy without masks if they are.

use yo_ana::strides;
use yo_yl::{Blk, Class, Func, MAX_RANK, Op, Val};

use crate::copy::Copier;

/// The largest kernel that is worth a second copy.
const SIZE: usize = 400;

/// A tile of indices, and the extent that each of them is compared with.
type Check = (Val, Val);

/// Returns a kernel with a version for groups that are inside of all bounds, or
/// `None` if there is nothing to gain.
pub fn version(f: &Func) -> Option<Func> {
    if f.len() > SIZE {
        return None;
    }

    // The masks that only check bounds, and all of their checks.
    let mut masks = Vec::new();
    let mut checks = Vec::new();

    f.walk(Blk::ENTRY, &mut |v| {
        if !matches!(f.inst(v).op, Op::LoadMask | Op::StoreMask) {
            return;
        }

        let mask = *f.args(v).last().expect("a mask");

        if masks.contains(&mask) || !f.ty(mask).is_tile() {
            return;
        }

        let old = checks.len();

        if bounds(f, mask, &mut checks) {
            masks.push(mask);
        } else {
            checks.truncate(old);
        }
    });

    if checks.is_empty() {
        return None;
    }

    // The test runs first, so it may only use what the start of the kernel gives.
    let mut ready: Vec<bool> = (0..f.len() as u32)
        .map(|v| matches!(f.inst(Val(v)).op, Op::Const | Op::Param))
        .collect();

    for &v in &f.block(Blk::ENTRY).insts {
        let op = f.inst(v).op;
        let pure = op.has(Class::PURE) && !op.has(Class::TRAP);

        ready[v.idx()] = pure && f.args(v).iter().all(|a| ready[a.idx()]);
    }

    if !checks.iter().all(|(i, n)| ready[i.idx()] && ready[n.idx()]) {
        return None;
    }

    let mut c = Copier::new(f);
    let mut cond = inside(&mut c, checks[0]);

    for &check in &checks[1..] {
        let ok = inside(&mut c, check);
        cond = c.b.binary(Op::And, cond, ok);
    }

    // Two copies of the kernel. In the first all masks are true.
    let func = c.b.func_mut();
    let arms = [func.add_block(&[]), func.add_block(&[])];
    let outer = c.b.block();

    for (arm, fast) in arms.into_iter().zip([true, false]) {
        c.b.enter(arm);

        c.block(Blk::ENTRY, &mut |c, v| {
            (fast && masks.contains(&v)).then(|| c.b.bits(c.src.ty(v), 1))
        });
        c.b.ret(&[]);
    }

    c.b.enter(outer);
    c.b.func_mut().push_flow(outer, Op::If, &[cond], &arms, &[]);

    Some(c.b.finish())
}

/// Adds the checks that a mask consists of, or returns false if it is more than
/// that. Signed comparisons count as well, since the test makes sure that the extent
/// is not negative.
fn bounds(f: &Func, mask: Val, out: &mut Vec<Check>) -> bool {
    let args = f.args(mask);

    match f.inst(mask).op {
        Op::And => bounds(f, args[0], out) && bounds(f, args[1], out),

        Op::Ult | Op::Slt => {
            let check = (args[0], args[1]);
            let grows = strides(f, check.0)
                .iter()
                .all(|s| s.is_some_and(|s| s >= 0));
            let flat = strides(f, check.1) == [Some(0); MAX_RANK];

            if grows && flat && !out.contains(&check) {
                out.push(check);
            }

            grows && flat
        }

        _ => false,
    }
}

/// Returns whether all elements of an index are inside of the extent.
fn inside(c: &mut Copier<'_>, (index, extent): Check) -> Val {
    let src = c.src;
    let dims = src.shape(src.ty(index)).dims();
    let steps = strides(src, index).map(|s| s.expect("checked before"));
    let reach = dims.iter().zip(steps).map(|(&d, s)| i64::from(d - 1) * s);

    let first = c.first(index);
    let n = c.first(extent);
    let ty = c.b.ty(first);

    // Neither comparison can wrap: the second only matters if the first holds.
    let reach = c.b.int(ty, reach.sum());
    let starts = c.b.binary(Op::Ult, first, n);
    let room = c.b.binary(Op::Sub, n, first);
    let fits = c.b.binary(Op::Ult, reach, room);
    let ok = c.b.binary(Op::And, starts, fits);

    let zero = c.b.int(ty, 0);
    let sane = c.b.binary(Op::Sle, zero, n);

    c.b.binary(Op::And, ok, sane)
}
