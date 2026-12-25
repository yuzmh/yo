//! Loops on GPUs that run several iterations at once.
//!
//! Neighbors in memory are read together, but only if one block of code asks for all of
//! them. So a loop that walks along memory gets copies of its body, one after another. What
//! does not fill a whole group of iterations is left to a second loop.
//!
//! LLVM does the same on AMDGPU with 8 iterations of a small body, and with fewer of a
//! larger one. A thread with 16 elements of a product of matrices gets two iterations from
//! it, with 6 reads for 32 products. After this pass, 8 reads are enough for 64.

use std::ops::RangeInclusive;

use yo_ana::trips;
use yo_yl::{Blk, Class, Flags, Func, Op, Val};

use crate::{
    copy::{Copier, rebuild},
    near::{JOINED, follows},
};

/// How many instructions a body has that is copied. LLVM joins as many iterations of a
/// smaller one, and more code would only take longer to compile.
const BODY: RangeInclusive<usize> = 32..=160;

/// Returns a kernel whose loops along memory run [`JOINED`] iterations at once, or `None`
/// if it has none.
pub(crate) fn unroll(f: &Func) -> Option<Func> {
    let mut loops = Vec::new();

    f.walk(Blk::ENTRY, &mut |v| {
        if f.inst(v).op == Op::Loop && is_along_memory(f, v) {
            loops.push(v);
        }
    });

    if loops.is_empty() {
        return None;
    }

    Some(rebuild(f, &mut |c, v| {
        loops.contains(&v).then(|| {
            join(c, v);
            Val::NONE
        })
    }))
}

/// Returns whether each iteration reads the element after that of the last one.
fn is_along_memory(f: &Func, v: Val) -> bool {
    let body = f.block(f.inst(v).body());
    let counter = body.params().next().expect("a loop has a counter");
    let few = trips(f, v).is_some_and(|n| n < 2 * u64::from(JOINED));

    if f.bits(f.args(v)[2]) != Some(1) || few || !BODY.contains(&body.insts.len()) {
        return false;
    }

    // Accesses on both sides of a barrier are never one. The terminator is the only one
    // of its class that a body without loops and conditions has.
    let is_flat = |v: Val| match f.inst(v).op {
        Op::Yield => true,
        op => op != Op::Barrier && !op.has(Class::FLOW),
    };
    let flat = body.insts.iter().all(|&v| is_flat(v));
    let near = |&v: &Val| f.inst(v).op == Op::Load && follows(f, f.args(v)[1], counter);

    flat && body.insts.iter().any(near)
}

fn is_end(f: &Func, v: Val) -> bool {
    f.inst(v).op == Op::Yield
}

/// Copies a loop, so that each iteration does what [`JOINED`] did before.
fn join(c: &mut Copier<'_>, v: Val) {
    let src = c.src;
    let args = c.args(v);
    let (lo, hi, one) = (args[0], args[1], args[2]);
    let ty = c.b.ty(lo);
    let flags = src.inst(v).flags;

    let whole = trips(src, v).is_some_and(|n| n.is_multiple_of(u64::from(JOINED)));
    let step = c.b.int(ty, i64::from(JOINED));

    // The end of the last whole group. A distance that is too large for a number counts as
    // none, which leaves everything to the second loop.
    let middle = if whole {
        hi
    } else {
        let mask = c.b.int(ty, -i64::from(JOINED));
        let zero = c.b.int(ty, 0);
        let count = c.b.binary(Op::Sub, hi, lo);
        let count = c.b.binary(Op::And, count, mask);
        let count = c.b.binary(Op::SMax, count, zero);

        c.b.binary(Op::Add, lo, count)
    };

    let mut state = args[3..].to_vec();

    for (bounds, copies) in [([lo, middle, step], JOINED), ([middle, hi, one], 1)] {
        if copies == 1 && whole {
            break;
        }

        let (open, i, mut now) = c.b.open(bounds, &state);

        for k in 0..copies {
            let ahead = c.b.int(ty, i64::from(k));
            let at = c.b.elem(Op::Add, &[i, ahead], Flags::NSW);

            now = iteration(c, v, at, &now);
        }

        state = c.b.end(open, &now, flags);
    }

    for (old, new) in src.results(v).zip(state) {
        c.set(old, new);
    }
}

/// Copies the body of a loop for one value of the counter, and returns what it gives.
fn iteration(c: &mut Copier<'_>, v: Val, at: Val, carried: &[Val]) -> Vec<Val> {
    let src = c.src;
    let body = src.inst(v).body();
    let end = src.terminator(body).expect("verified");

    let params = src.block(body).params();
    for (old, &new) in params.zip([at].iter().chain(carried)) {
        c.set(old, new);
    }

    c.block(body, &mut |c, v| is_end(c.src, v).then_some(Val::NONE));

    c.args(end)
}
