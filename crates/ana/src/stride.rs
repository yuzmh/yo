//! Tiles whose elements are affine in their position.

use std::array::from_fn;

use yo_yl::{Class, Flags, Func, MAX_RANK, Op, Shape, Val};

/// By how much a value grows with each step along a dimension. It is `None` where that
/// is unknown or not the same everywhere. A vector has one dimension.
pub type Strides = [Option<i64>; MAX_RANK];

/// The strides of a value whose elements are all equal.
const FLAT: Strides = [Some(0); MAX_RANK];

/// The strides of a value that nothing is known about.
const ANY: Strides = [None; MAX_RANK];

/// How many values a search visits at most. Shared operands are visited again, which
/// would take exponential time in a chain such as `v + v`.
const FUEL: u32 = 256;

/// Returns by how much a tile or vector of integers grows along each dimension. Other
/// values have strides, too, which are zero along dimensions that repeat the elements.
///
/// Sums may wrap. An index that wraps is negative, and so out of bounds or masked,
/// which is why addresses may still use the first index and the distance.
pub fn strides(f: &Func, v: Val) -> Strides {
    visit(f, v, &mut { FUEL }).unwrap_or(ANY)
}

/// Finds the strides of a value from those of its operands, or gives up without fuel.
fn visit(f: &Func, v: Val, fuel: &mut u32) -> Option<Strides> {
    *fuel = fuel.checked_sub(1)?;

    let inst = f.inst(v);
    let args = f.args(v);
    let ty = inst.ty;

    if ty.is_scalar() {
        return Some(FLAT);
    }

    Some(match inst.op {
        Op::Const | Op::Splat => FLAT,
        Op::Iota if ty.is_vector() => [Some(1), Some(0), Some(0), Some(0)],
        Op::Iota => f.shape(ty).strides().map(|s| Some(i64::from(s))),

        Op::Add | Op::Sub => {
            let (a, b) = (visit(f, args[0], fuel)?, visit(f, args[1], fuel)?);
            let sign = if inst.op == Op::Add { 1 } else { -1 };

            from_fn(|k| Some(a[k]?.wrapping_add(b[k]?.wrapping_mul(sign))))
        }

        // Without common bits this is a sum.
        Op::Or if inst.flags.has(Flags::DISJOINT) => {
            let (a, b) = (visit(f, args[0], fuel)?, visit(f, args[1], fuel)?);

            from_fn(|k| Some(a[k]?.wrapping_add(b[k]?)))
        }

        Op::Mul | Op::Shl if args.iter().any(|&a| f.bits(a).is_some()) => {
            let (x, by) = match (f.bits(args[0]), f.bits(args[1])) {
                (_, Some(c)) => (args[0], c),
                (Some(c), _) if inst.op == Op::Mul => (args[1], c),
                _ => return repeated(f, args, fuel),
            };

            let factor = if inst.op == Op::Mul {
                let shift = 64 - ty.elem().bits();
                (by as i64) << shift >> shift
            } else {
                1i64.checked_shl(by as u32)?
            };

            visit(f, x, fuel)?.map(|s| s.map(|s| s.wrapping_mul(factor)))
        }

        Op::Broadcast => {
            let inner = visit(f, args[0], fuel)?;
            let from = f.shape(f.ty(args[0])).dims();
            let skip = f.shape(ty).dims().len() - from.len();
            let mut out = FLAT;

            for (k, &d) in from.iter().enumerate() {
                out[k + skip] = if d == 1 { Some(0) } else { inner[k] };
            }

            out
        }

        Op::Permute => {
            let inner = visit(f, args[0], fuel)?;
            let rank = f.shape(ty).dims().len();
            let mut out = FLAT;

            for (k, slot) in out[..rank].iter_mut().enumerate() {
                let from = inst.imm() >> (4 * k) & 15;
                *slot = inner[from as usize];
            }

            out
        }

        Op::Reshape => {
            let inner = visit(f, args[0], fuel)?;

            reshaped(&inner, f.shape(f.ty(args[0])), f.shape(ty))
        }

        // Equal indices lead to one element, and equal operands to one result.
        Op::Load | Op::LoadMask => repeated(f, &args[1..], fuel)?,
        op if op.has(Class::ELEM) => repeated(f, args, fuel)?,

        _ => ANY,
    })
}

/// Returns zero for each dimension along which all operands repeat their elements.
fn repeated(f: &Func, args: &[Val], fuel: &mut u32) -> Option<Strides> {
    let mut out = FLAT;

    for &a in args {
        let one = visit(f, a, fuel)?;

        for (slot, s) in out.iter_mut().zip(one) {
            *slot = slot.filter(|_| s == Some(0));
        }
    }

    Some(out)
}

/// Returns the strides of a tile that has the elements of another in the same order.
///
/// A new dimension moves through the flat positions `step * k` for `k < d`. This runs
/// through some of the old dimensions. They have to continue each other, and no other
/// new dimension may carry into them, unless these continue them as well.
fn reshaped(inner: &Strides, from: &Shape, to: &Shape) -> Strides {
    // The old dimensions from the innermost on, as the first flat distance, the one
    // beyond the end, and what the elements grow by.
    let old = || {
        let dims = from.dims().iter().zip(from.strides()).zip(inner).rev();

        dims.filter(|((n, _), _)| **n > 1)
            .map(|((&n, by), &grows)| (by, by * n, grows))
    };

    // The distances and growth of dimensions that continue each other.
    let run = |low: u32, high: u32| {
        let mut parts = old().filter(|&(by, end, _)| end > low && by < high);
        let (first, mut top, slope) = parts.next()?;
        let slope = slope?;

        for (by, end, grows) in parts {
            if grows != Some(slope.wrapping_mul(i64::from(by / first))) {
                return None;
            }

            top = end;
        }

        Some((first, top, slope))
    };

    let all = run(0, u32::MAX);
    let mut out = FLAT;

    for ((slot, &d), step) in out.iter_mut().zip(to.dims()).zip(to.strides()) {
        if d == 1 {
            continue;
        }

        let part = run(step, step * d).filter(|(_, top, _)| top.is_multiple_of(step * d));

        *slot = all
            .or(part)
            .filter(|(first, ..)| step.is_multiple_of(*first))
            .map(|(first, _, slope)| slope.wrapping_mul(i64::from(step / first)));
    }

    out
}
