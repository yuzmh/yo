//! What instructions do with memory, and whether two of them meet there.

use yo_ana::{Alias, alias, strides};
use yo_yl::{Class, Flags, Func, Op, Ty, Val};

/// Returns the pointer that an instruction reads or writes through, and whether it
/// writes. A barrier and a promise go through none.
pub(crate) fn access(f: &Func, v: Val) -> Option<(Val, bool)> {
    let op = f.inst(v).op;
    let writes = op.has(Class::WRITE);

    if !writes && !op.has(Class::READ) || matches!(op, Op::Assume | Op::Barrier) {
        return None;
    }

    Some((f.args(v)[0], writes))
}

/// Returns the pointer that an instruction writes through.
pub(crate) fn written(f: &Func, v: Val) -> Option<Val> {
    access(f, v)
        .filter(|&(_, writes)| writes)
        .map(|(ptr, _)| ptr)
}

/// Returns the type of what an instruction computes, or of what it writes.
pub(crate) fn data(f: &Func, v: Val) -> Ty {
    match f.inst(v).op {
        Op::Store | Op::StoreMask | Op::Atomic | Op::Cas => f.ty(f.args(v)[2]),
        _ => f.ty(v),
    }
}

/// Returns whether no two elements of an index are equal.
pub(crate) fn is_distinct(f: &Func, index: Val) -> bool {
    let ty = f.ty(index);

    if ty.is_scalar() {
        return true;
    }

    let lanes = [ty.lanes()];
    let dims = if ty.is_tile() {
        f.shape(ty).dims()
    } else {
        &lanes
    };

    // Each dimension has to step over all that the inner ones reach.
    let steps = strides(f, index);
    let mut reach = 0;

    for (&d, step) in dims.iter().zip(steps).rev().filter(|(d, _)| **d > 1) {
        let Some(step) = step.map(i64::abs).filter(|&s| s > reach) else {
            return false;
        };

        reach += step * i64::from(d - 1);
    }

    true
}

/// Returns whether two accesses of a kernel certainly lead to different elements.
pub(crate) fn is_apart(f: &Func, a: Val, b: Val) -> bool {
    let (p, q) = (f.args(a), f.args(b));

    match alias(f, p[0], q[0]) {
        Alias::No => true,
        Alias::May => false,
        Alias::Must => are_apart(f, (p[1], data(f, a)), (q[1], data(f, b)), |_| None),
    }
}

/// Returns whether two accesses through one pointer lead to different elements. Each is
/// an index and the type of the data. `range` tells the least and greatest value of an
/// index, if it is known.
///
/// Indices that differ by a constant lead to different places even if their sums wrap,
/// since an index that is used is not negative, and the constants are small.
pub(crate) fn are_apart(
    f: &Func,
    a: (Val, Ty),
    b: (Val, Ty),
    range: impl Fn(Val) -> Option<(i64, i64)>,
) -> bool {
    if a.1.elem().bits() != b.1.elem().bits() || a.1.is_scalable() || b.1.is_scalable() {
        return false;
    }

    // How many elements follow the index.
    let more = |(index, ty): (Val, Ty)| {
        if f.ty(index).is_scalar() {
            i64::from(ty.lanes()) - 1
        } else {
            0
        }
    };
    let (more_a, more_b) = (more(a), more(b));

    let (base_a, at_a) = split(f, a.0);
    let (base_b, at_b) = split(f, b.0);
    let scalar = f.ty(a.0).is_scalar() && f.ty(b.0).is_scalar();

    if scalar && base_a == base_b {
        let gap = at_a.saturating_sub(at_b);

        return gap.abs() < 1 << 30 && (gap > more_b || -gap > more_a);
    }

    match (range(a.0), range(b.0)) {
        (Some(a), Some(b)) => a.1 + more_a < b.0 || b.1 + more_b < a.0,
        _ => false,
    }
}

/// Splits an index into a value and a constant that is added to it.
fn split(f: &Func, mut v: Val) -> (Val, i64) {
    let elem = f.ty(v).elem();
    let shift = 64 - elem.bits();
    let signed = |bits: u64| (bits as i64) << shift >> shift;
    let mut sum = 0i64;

    loop {
        if let Some(bits) = f.bits(v) {
            return (Val::NONE, sum.wrapping_add(signed(bits)));
        }

        let inst = f.inst(v);
        let adds = inst.op == Op::Add || inst.op == Op::Or && inst.flags.has(Flags::DISJOINT);

        let Some(bits) = adds.then(|| f.bits(f.args(v)[1])).flatten() else {
            return (v, sum);
        };

        sum = sum.wrapping_add(signed(bits));
        v = f.args(v)[0];
    }
}
