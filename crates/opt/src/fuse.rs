//! Products that stay apart from the sums which use them.
//!
//! The simplifier joins a product and a sum if their flags allow it. That is worse if the
//! product is the same for a whole row, as the mean in `x - sum * (1 / n)`: computed once,
//! it leaves each element an addition. Many processors have units that only add, besides
//! those that multiply, so half of the work would wait for the others.

use yo_yl::{Blk, Class, Flags, Func, Op, Val};

/// The least elements of a row that share a product. In the benchmark `level`, a row of one
/// vector is faster with a joined operation, and one of four vectors is as fast.
const ROW: u32 = 32;

/// Returns a kernel where products that are the same for a whole row are not joined with
/// sums, or `None` if it has none.
pub(crate) fn apart(f: &Func) -> Option<Func> {
    // Whether each value is the same for all elements of a row.
    let mut flat = vec![false; f.len()];
    let mut found = Vec::new();

    for v in (0..f.params.len() as u32).map(Val) {
        flat[v.idx()] = true;
    }

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        let args = f.args(v);
        let all = args.iter().all(|a| f.bits(*a).is_some() || flat[a.idx()]);

        flat[v.idx()] = match inst.op {
            Op::Splat => true,
            Op::Broadcast => all || f.shape(f.ty(args[0])).dims().last() == Some(&1),
            op => op.has(Class::ELEM) && all,
        };

        let row = f.shape(inst.ty).dims().last();
        let is_long = row.is_none_or(|&n| n >= ROW);

        if inst.op == Op::FMul && is_long && flat[v.idx()] && inst.flags.has(Flags::CONTRACT) {
            found.push(v);
        }
    });

    if found.is_empty() {
        return None;
    }

    let mut out = f.clone();

    for v in found {
        let flags = &mut out.inst_mut(v).flags;
        *flags = Flags(flags.0 & !Flags::CONTRACT.0);
    }

    Some(out)
}
