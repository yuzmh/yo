//! Tiles whose elements are affine in their position.

use std::array::from_fn;

use yo_yl::{Class, Func, MAX_RANK, Op, Val};

/// The strides of a value whose elements are all equal.
const FLAT: [i64; MAX_RANK] = [0; MAX_RANK];

/// How many values a search visits at most. Shared operands are visited again, which
/// would take exponential time in a chain such as `v + v`.
const FUEL: u32 = 256;

/// Returns by how much a tile or vector of integers grows along each dimension, or
/// `None` if that is not the same everywhere, or takes too long to find out. A tile of
/// equal elements has zeros.
///
/// Sums may wrap. An index that wraps is negative, and so out of bounds or masked,
/// which is why addresses may still use the first index and the distance.
pub fn strides(f: &Func, v: Val) -> Option<[i64; MAX_RANK]> {
    visit(f, v, &mut { FUEL })
}

/// Finds the strides of a value from those of its operands.
fn visit(f: &Func, v: Val, fuel: &mut u32) -> Option<[i64; MAX_RANK]> {
    *fuel = fuel.checked_sub(1)?;

    let inst = f.inst(v);
    let args = f.args(v);
    let ty = inst.ty;

    if ty.is_scalar() {
        return Some(FLAT);
    }

    match inst.op {
        Op::Const | Op::Splat => Some(FLAT),
        Op::Iota if ty.is_vector() => Some([1, 0, 0, 0]),
        Op::Iota => Some(f.shape(ty).strides().map(i64::from)),

        Op::Add => {
            let (a, b) = (visit(f, args[0], fuel)?, visit(f, args[1], fuel)?);

            Some(from_fn(|k| a[k].wrapping_add(b[k])))
        }

        Op::Sub => {
            let (a, b) = (visit(f, args[0], fuel)?, visit(f, args[1], fuel)?);

            Some(from_fn(|k| a[k].wrapping_sub(b[k])))
        }

        Op::Mul | Op::Shl => {
            let (x, by) = match (f.bits(args[0]), f.bits(args[1])) {
                (_, Some(c)) => (args[0], c),
                (Some(c), _) if inst.op == Op::Mul => (args[1], c),
                _ => {
                    return (is_flat(f, args[0], fuel) && is_flat(f, args[1], fuel))
                        .then_some(FLAT);
                }
            };

            let factor = if inst.op == Op::Mul {
                let shift = 64 - ty.elem().bits();
                (by as i64) << shift >> shift
            } else {
                1i64.checked_shl(by as u32)?
            };

            Some(visit(f, x, fuel)?.map(|s| s.wrapping_mul(factor)))
        }

        Op::Broadcast => {
            let inner = visit(f, args[0], fuel)?;
            let from = f.shape(f.ty(args[0])).dims();
            let skip = f.shape(ty).dims().len() - from.len();
            let mut out = FLAT;

            for (k, &d) in from.iter().enumerate() {
                out[k + skip] = if d == 1 { 0 } else { inner[k] };
            }

            Some(out)
        }

        Op::Permute => {
            let inner = visit(f, args[0], fuel)?;
            let rank = f.shape(ty).dims().len();
            let mut out = FLAT;

            for (k, slot) in out[..rank].iter_mut().enumerate() {
                let from = inst.imm() >> (4 * k) & 15;
                *slot = inner[from as usize];
            }

            Some(out)
        }

        Op::Reshape => {
            let inner = visit(f, args[0], fuel)?;
            let from = f.shape(f.ty(args[0]));
            let last = from.dims().len() - 1;

            // Only a tile that is affine in the flat position stays so.
            let step = |by: u32| inner[last].wrapping_mul(i64::from(by));
            let flat = from.strides();
            let even = (0..=last).all(|k| from.dims()[k] == 1 || inner[k] == step(flat[k]));

            even.then(|| f.shape(ty).strides().map(step))
        }

        // An operation on equal elements gives equal elements.
        op if op.has(Class::ELEM) => args.iter().all(|&a| is_flat(f, a, fuel)).then_some(FLAT),

        _ => None,
    }
}

/// Returns whether all elements of a value are certainly equal.
fn is_flat(f: &Func, v: Val, fuel: &mut u32) -> bool {
    visit(f, v, fuel) == Some(FLAT)
}
