//! Analyses of Yolang.
//!
//! - [`Fact`] is what is known about each element of a value: bits, ranges and
//!   classes of floating-point numbers. [`Facts`] holds one for each value.
//! - [`uses`] counts users, [`live`] finds what a kernel needs.
//! - [`strides`] describes tiles of indices that are affine in the position.
//! - [`access`] finds how parameters are used, [`alias`] relates pointers.
//! - [`trips`] counts the iterations of a loop.
//!
//! Facts are proven, never guessed: rewriting relies on them for correctness.
//! Every analysis keeps one entry for each value in an array, since values are
//! dense numbers and passes ask about most of them.

mod fact;
mod facts;
mod mem;
mod real;
mod shape;
mod transfer;

pub use fact::Fact;
pub use facts::{Facts, refine, trips};
pub use mem::{Alias, access, alias};
pub use real::Real;
pub use shape::strides;

use yo_yl::{Blk, Class, Func, Op, Val};

/// Returns how many operands name each value.
pub fn uses(f: &Func) -> Vec<u32> {
    let mut out = vec![0; f.len()];
    f.walk(Blk::ENTRY, &mut |v| {
        for a in f.args(v) {
            out[a.idx()] += 1;
        }
    });

    out
}

/// Returns which values the effects of a kernel depend on.
///
/// A carried value of a loop is needed only if something other than its own next
/// value needs it.
pub fn live(f: &Func) -> Vec<bool> {
    let mut out = vec![false; f.len()];
    let mut work = Vec::new();
    // The instruction that owns each block.
    let mut owner = vec![Val::NONE; f.block_count()];
    let mut mark = |v: Val, work: &mut Vec<Val>| {
        if !std::mem::replace(&mut out[v.idx()], true) {
            work.push(v);
        }
    };

    f.walk(Blk::ENTRY, &mut |v| {
        let inst = f.inst(v);
        for b in inst.blocks() {
            owner[b.idx()] = v;
        }
        if inst.op.has(Class::WRITE) {
            mark(v, &mut work);
        }
    });
    // A block with an effect needs the instructions that own it.
    let mut blocks = vec![false; f.block_count()];
    let homes = homes(f);

    while let Some(v) = work.pop() {
        let inst = f.inst(v);
        if !inst.op.has(Class::FREE) {
            let home = homes[v.idx()];
            let own = owner[home.idx()];
            if !std::mem::replace(&mut blocks[home.idx()], true) && own != Val::NONE {
                mark(own, &mut work);
            }
        }
        match inst.op {
            Op::Loop => {
                // Bounds decide how often the body runs. Carried values wait until
                // something asks for them.
                for &a in &f.args(v)[..3] {
                    mark(a, &mut work);
                }
            }
            Op::Repeat => {
                let end = f.terminator(inst.body()).expect("verified");
                mark(f.args(end)[0], &mut work);
            }
            Op::Result => {
                let from = f.owner(v);
                mark(from, &mut work);
                let k = inst.sub as usize;
                let own = f.inst(from);
                let skip = usize::from(own.op == Op::Repeat);
                for b in own.blocks() {
                    let end = f.terminator(b).expect("verified");
                    mark(f.args(end)[k + skip], &mut work);
                }
                match own.op {
                    Op::Loop => mark(f.args(from)[k + 3], &mut work),
                    Op::Repeat => mark(f.args(from)[k], &mut work),
                    _ => {}
                }
            }
            Op::Arg => {
                let from = owner[f.arg_block(v).idx()];
                mark(from, &mut work);
                let k = inst.sub as usize;
                match f.inst(from).op {
                    Op::Loop if k > 0 => {
                        let end = f.terminator(f.arg_block(v)).expect("verified");
                        mark(f.args(end)[k - 1], &mut work);
                        mark(f.args(from)[k + 2], &mut work);
                    }
                    Op::Repeat => {
                        let end = f.terminator(f.arg_block(v)).expect("verified");
                        mark(f.args(end)[k + 1], &mut work);
                        mark(f.args(from)[k], &mut work);
                    }
                    _ => {}
                }
            }
            _ => {
                for &a in f.args(v) {
                    mark(a, &mut work);
                }
            }
        }
    }

    out
}

/// Returns the block of each instruction.
fn homes(f: &Func) -> Vec<Blk> {
    let mut out = vec![Blk::ENTRY; f.len()];
    for b in (0..f.block_count() as u32).map(Blk) {
        for &v in &f.block(b).insts {
            out[v.idx()] = b;
        }
    }

    out
}
