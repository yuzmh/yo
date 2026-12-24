//! A fast version of kernels that check bounds.
//!
//! An access with `boundary=True` compares every element with the extent. Only the
//! last groups of a grid ever reach past it. This pass tests once for each group
//! whether all elements are inside, and runs a copy without masks if they are.

use yo_ana::strides;
use yo_yl::{Blk, Class, Func, Op, Ty, Val};

use crate::rebuild::Copier;

/// The largest kernel that is worth a second copy.
const SIZE: usize = 400;

/// Returns the bounds check that a mask consists of: pairs of an index tile and
/// the extent that each element is compared with. Signed comparisons count as well,
/// since the test makes sure that the extent is not negative.
fn bounds(f: &Func, mask: Val, out: &mut Vec<(Val, Val)>) -> bool {
    let args = f.args(mask);
    match f.inst(mask).op {
        Op::And => bounds(f, args[0], out) && bounds(f, args[1], out),
        Op::Ult | Op::Slt => {
            let flat = strides(f, args[1]).is_some_and(|s| s.iter().all(|&s| s == 0));
            let ok = flat && strides(f, args[0]).is_some_and(|s| s.iter().all(|&s| s >= 0));
            if ok && !out.contains(&(args[0], args[1])) {
                out.push((args[0], args[1]));
            }
            ok
        }
        _ => false,
    }
}

/// Returns a kernel with a version for groups that are inside of all bounds, or
/// `None` if there is nothing to gain.
pub fn version(f: &Func) -> Option<Func> {
    let entry = &f.block(Blk::ENTRY).insts;
    if f.len() > SIZE {
        return None;
    }
    let mut checks = Vec::new();
    let mut masks = Vec::new();
    f.walk(Blk::ENTRY, &mut |v| {
        if matches!(f.inst(v).op, Op::LoadMask | Op::StoreMask) {
            let mask = *f.args(v).last().expect("a mask");
            let mut found = Vec::new();
            if f.ty(mask).is_tile() && bounds(f, mask, &mut found) {
                masks.push(mask);
                for c in found {
                    if !checks.contains(&c) {
                        checks.push(c);
                    }
                }
            }
        }
    });
    // The test runs first, so it may only use what the start of the kernel gives.
    let mut ready = vec![false; f.len()];
    for v in 0..f.len() {
        let op = f.inst(Val(v as u32)).op;
        ready[v] = matches!(op, Op::Const | Op::Param);
    }
    for &v in entry {
        let pure = f.inst(v).op.has(Class::PURE) && !f.inst(v).op.has(Class::TRAP);
        ready[v.idx()] = pure && f.args(v).iter().all(|a| ready[a.idx()]);
    }
    if checks.is_empty() || !checks.iter().all(|(i, n)| ready[i.idx()] && ready[n.idx()]) {
        return None;
    }

    let mut c = Copier::new(f);
    let mut all: Option<Val> = None;
    for (index, extent) in checks {
        let first = corner(&mut c, index);
        let n = corner(&mut c, extent);
        let shape = f.shape(f.ty(index));
        let steps = strides(f, index).expect("checked before");
        let reach: i64 = (shape.dims().iter().zip(steps))
            .map(|(&d, s)| i64::from(d - 1) * s)
            .sum();
        // Neither comparison can wrap: the second only matters if the first holds.
        let ty = c.b.ty(first);
        let reach = c.b.int(ty, reach);
        let inside = c.b.binary(Op::Ult, first, n);
        let room = c.b.binary(Op::Sub, n, first);
        let fits = c.b.binary(Op::Ult, reach, room);
        let ok = c.b.binary(Op::And, inside, fits);
        let zero = c.b.int(ty, 0);
        let sane = c.b.binary(Op::Sle, zero, n);
        let ok = c.b.binary(Op::And, ok, sane);
        all = Some(match all {
            Some(all) => c.b.binary(Op::And, all, ok),
            None => ok,
        });
    }
    let cond = all.expect("there are checks");

    let func = c.b.func_mut();
    let arms = [func.add_block(&[]), func.add_block(&[])];
    let outer = c.b.block();
    for (k, arm) in arms.into_iter().enumerate() {
        c.b.enter(arm);
        c.block(Blk::ENTRY, &mut |c, v| {
            (k == 0 && masks.contains(&v)).then(|| {
                let ty = c.src.ty(v);
                c.b.bits(ty, 1)
            })
        });
        c.b.ret(&[]);
    }
    c.b.enter(outer);
    c.b.func_mut().push_flow(outer, Op::If, &[cond], &arms, &[]);

    Some(c.b.finish())
}

/// Returns the first element of a tile that is affine in the position.
fn corner(c: &mut Copier<'_>, v: Val) -> Val {
    let src = c.src;
    let inst = src.inst(v);
    let ty = Ty::scalar(inst.ty.elem());
    if let Some(bits) = inst.bits() {
        return c.b.bits(ty, bits);
    }
    if inst.ty.is_scalar() {
        return scalar(c, v);
    }
    let args = src.args(v);
    match inst.op {
        Op::Iota => c.b.bits(ty, 0),
        Op::Splat => scalar(c, args[0]),
        Op::Broadcast | Op::Permute | Op::Reshape => corner(c, args[0]),
        op => {
            let args: Vec<Val> = args.iter().map(|&a| corner(c, a)).collect();
            c.b.elem(op, &args, inst.flags)
        }
    }
}

/// Copies a pure scalar and what it needs.
fn scalar(c: &mut Copier<'_>, v: Val) -> Val {
    let src = c.src;
    let known = matches!(src.inst(v).op, Op::Const | Op::Param);
    if known {
        return c.get(v);
    }
    let args: Vec<Val> = src.args(v).iter().map(|&a| scalar(c, a)).collect();

    c.copy(v, &args)
}
