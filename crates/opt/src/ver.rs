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

/// A comparison of a tile of indices with an extent.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Check {
    index: Val,
    extent: Val,

    /// How far the last index is from the first one, which is the least.
    reach: i64,
}

/// Returns a kernel with a version for groups that are inside of all bounds, or
/// `None` if there is nothing to gain.
pub(crate) fn version(f: &Func) -> Option<Func> {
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

    // The test runs first, so it may only use what the start of the kernel gives. It takes
    // the first elements of tiles, so [`Copier::first`] has to know the operations.
    let mut ready: Vec<bool> = (0..f.len() as u32)
        .map(|v| matches!(f.inst(Val(v)).op, Op::Const | Op::Param))
        .collect();

    for &v in &f.block(Blk::ENTRY).insts {
        let op = f.inst(v).op;
        let pure = op.has(Class::PURE) && !op.has(Class::TRAP);
        let known = f.ty(v).is_scalar()
            || op.has(Class::ELEM)
            || matches!(
                op,
                Op::Iota | Op::Splat | Op::Broadcast | Op::Permute | Op::Reshape
            );

        ready[v.idx()] = pure && known && f.args(v).iter().all(|a| ready[a.idx()]);
    }

    if !checks
        .iter()
        .all(|c| ready[c.index.idx()] && ready[c.extent.idx()])
    {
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
            let [index, extent] = [args[0], args[1]];
            let flat = strides(f, extent) == [Some(0); MAX_RANK];

            let Some(reach) = reach(f, index).filter(|_| flat) else {
                return false;
            };

            let check = Check {
                index,
                extent,
                reach,
            };

            if !out.contains(&check) {
                out.push(check);
            }

            true
        }

        _ => false,
    }
}

/// Returns how far the last element of an index is from the first one. There is no answer if
/// another one is less than the first, or if the distance is no positive number of the type,
/// as the elements between may wrap then.
fn reach(f: &Func, index: Val) -> Option<i64> {
    let ty = f.ty(index);
    let mut out = 0i64;

    for (&d, step) in f.shape(ty).dims().iter().zip(strides(f, index)) {
        let step = step.filter(|&s| s >= 0)?;
        out = out.checked_add(step.checked_mul(i64::from(d - 1))?)?;
    }

    (out as u64 <= ty.elem().mask() >> 1).then_some(out)
}

/// Returns whether all elements of an index are inside of the extent.
fn inside(c: &mut Copier<'_>, check: Check) -> Val {
    let first = c.first(check.index);
    let n = c.first(check.extent);
    let ty = c.b.ty(first);

    // Neither comparison can wrap: the second only matters if the first holds.
    let reach = c.b.int(ty, check.reach);
    let starts = c.b.binary(Op::Ult, first, n);
    let room = c.b.binary(Op::Sub, n, first);
    let fits = c.b.binary(Op::Ult, reach, room);
    let ok = c.b.binary(Op::And, starts, fits);

    let zero = c.b.int(ty, 0);
    let sane = c.b.binary(Op::Sle, zero, n);

    c.b.binary(Op::And, ok, sane)
}
