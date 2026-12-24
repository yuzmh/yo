//! Tiles whose elements are affine in their position.

use yo_yl::{Func, MAX_RANK, Op, Val};

/// Returns by how much a tile or vector of integers grows along each dimension, or
/// `None` if that is not the same everywhere. A tile of equal elements has zeros.
///
/// Sums may wrap. An index that wraps is negative, and so out of bounds or masked,
/// which is why addresses may still use the first index and the distance.
pub fn strides(f: &Func, v: Val) -> Option<[i64; MAX_RANK]> {
    let inst = f.inst(v);
    let ty = inst.ty;
    if ty.is_scalar() {
        return Some([0; MAX_RANK]);
    }
    let args = f.args(v);

    match inst.op {
        Op::Const | Op::Splat => Some([0; MAX_RANK]),
        Op::Iota if ty.is_vector() => Some([1, 0, 0, 0]),
        Op::Iota => Some(f.shape(ty).strides().map(i64::from)),
        Op::Add | Op::Sub => {
            let (a, b) = (strides(f, args[0])?, strides(f, args[1])?);
            let sign = if inst.op == Op::Add { 1 } else { -1 };
            Some(std::array::from_fn(|k| a[k] + sign * b[k]))
        }
        Op::Mul | Op::Shl => {
            let (x, c) = match (f.bits(args[0]), f.bits(args[1])) {
                (_, Some(c)) => (args[0], c),
                (Some(c), _) if inst.op == Op::Mul => (args[1], c),
                _ => {
                    let flat = |v| strides(f, v).is_some_and(|s| s == [0; MAX_RANK]);
                    return (flat(args[0]) && flat(args[1])).then_some([0; MAX_RANK]);
                }
            };
            let shift = 64 - ty.elem().bits();
            let c = match inst.op {
                Op::Mul => (c as i64) << shift >> shift,
                _ => 1i64.checked_shl(c as u32)?,
            };
            Some(strides(f, x)?.map(|s| s.wrapping_mul(c)))
        }
        Op::Broadcast => {
            let from = f.shape(f.ty(args[0]));
            let inner = strides(f, args[0])?;
            let to = f.shape(ty).dims();
            let skip = to.len() - from.dims().len();
            let mut out = [0; MAX_RANK];
            for (k, &d) in from.dims().iter().enumerate() {
                out[k + skip] = if d == 1 { 0 } else { inner[k] };
            }
            Some(out)
        }
        Op::Permute => {
            let inner = strides(f, args[0])?;
            let mut out = [0; MAX_RANK];
            for (k, slot) in out.iter_mut().enumerate().take(f.shape(ty).dims().len()) {
                *slot = inner[(inst.imm() >> (4 * k) & 15) as usize];
            }
            Some(out)
        }
        Op::Reshape => {
            // Only a tile that is affine in the flat position stays so.
            let from = f.shape(f.ty(args[0]));
            let inner = strides(f, args[0])?;
            let last = from.dims().len() - 1;
            let step = inner[last];
            let flat = from.strides();
            let even =
                (0..=last).all(|k| from.dims()[k] == 1 || inner[k] == step * i64::from(flat[k]));
            even.then(|| f.shape(ty).strides().map(|s| i64::from(s) * step))
        }
        // An operation on equal elements gives equal elements.
        op if op.has(yo_yl::Class::ELEM) => args
            .iter()
            .all(|&a| strides(f, a).is_some_and(|s| s == [0; MAX_RANK]))
            .then_some([0; MAX_RANK]),
        _ => None,
    }
}
