//! Which tiles are computed again wherever they are needed.
//!
//! A tile has no memory if each user computes the elements it needs. That works at any
//! place of the tile, also for a user that transposes or repeats it. Nothing else is
//! needed for tiles that follow from the position, as indices do.
//!
//! It works as well for elements that a kernel reads from memory which nothing in it
//! writes. Another grid point does not write them either, since that would be a race. So
//! the user finds what the program would have read before. The access is no new one, as
//! only elements of the tile are read, all of which the program reads. The same is true
//! for a division: it only happens for elements that the program divides.

use yo_ana::{Alias, alias, strides};
use yo_yl::{Blk, Class, Flags, Func, Op, Val};

use crate::{
    access::written,
    cost,
    split::{Fold, Plan, last},
};

/// The highest cost of an operation that users repeat.
const CHEAP: u32 = 3;

/// The cost of an element in memory.
const ACCESS: u32 = 4;

/// The most that an element may cost on a CPU if several users compute it: what its way
/// through memory would cost, a store and a load.
const CPU: u32 = 2 * ACCESS;

/// The same for threads, which have to wait for each other after they wrote memory.
const GPU: u32 = 24;

/// The most if there is only one user, which needs each element once.
const ONCE: u32 = 64;

/// What each value costs that is computed again, or `None` for others. Tiles that follow
/// from the position cost nothing.
pub(crate) struct Lazy {
    pub(crate) cost: Vec<Option<u32>>,

    /// The loops and conditions around each value, as their number.
    depth: Vec<u16>,

    /// Pointers that the kernel writes through.
    written: Vec<Val>,
}

impl Lazy {
    /// Finds the tiles to compute again. `users` has the readers of each value. The plan
    /// needs its lanes, and if it has threads, their sums of rows count as well.
    pub(crate) fn new(f: &Func, plan: &Plan, users: &[Vec<Val>]) -> Self {
        let mut out = Self {
            cost: vec![None; f.len()],
            depth: vec![0; f.len()],
            written: Vec::new(),
        };

        f.walk(Blk::ENTRY, &mut |v| out.written.extend(written(f, v)));
        out.nest(f, Blk::ENTRY, 0);

        f.walk(Blk::ENTRY, &mut |v| {
            if !f.ty(v).is_tile() || out.has_blocks(f, plan, users, v) {
                return;
            }

            let Some(cost) = out.price(f, plan, v) else {
                return;
            };

            let most = if out.is_once(f, users, v) {
                ONCE
            } else if plan.lanes == 1 {
                GPU
            } else if out.is_inner(v, &users[v.idx()]) {
                ACCESS
            } else {
                CPU
            };

            if cost <= most {
                out.cost[v.idx()] = Some(cost);
            }
        });

        out
    }

    /// Returns whether a tile is computed again.
    pub(crate) fn has(&self, v: Val) -> bool {
        self.cost[v.idx()].is_some()
    }

    /// Returns whether vectors along a dimension of a tile are neighbors in memory
    /// wherever they come from.
    pub(crate) fn is_smooth(&self, f: &Func, plan: &Plan, v: Val, along: usize) -> bool {
        let inst = f.inst(v);
        let args = f.args(v);
        let shape = f.shape(inst.ty);
        let is_smooth = |v, along| self.is_smooth(f, plan, v, along);

        if !self.has(v) {
            return inst.op == Op::Const || along == last(shape);
        }

        match inst.op {
            Op::Splat | Op::Iota => true,
            Op::Load | Op::LoadMask => matches!(strides(f, args[1])[along], Some(0 | 1)),
            Op::Permute => is_smooth(args[0], inst.source(along)),

            Op::Broadcast => {
                let inner = f.shape(f.ty(args[0])).dims();
                let skip = shape.dims().len() - inner.len();

                along < skip || inner[along - skip] == 1 || is_smooth(args[0], along - skip)
            }

            Op::Reshape => {
                let along = plan.turn(shape, along, f.shape(f.ty(args[0])));

                along.is_some_and(|k| is_smooth(args[0], k))
            }

            _ => args.iter().all(|&a| is_smooth(a, along)),
        }
    }

    /// Returns whether a loop inside of the block of a value uses it.
    pub(crate) fn is_inner(&self, v: Val, users: &[Val]) -> bool {
        users
            .iter()
            .any(|u| self.depth[u.idx()] > self.depth[v.idx()])
    }

    /// Notes how deep the values of a block are.
    fn nest(&mut self, f: &Func, b: Blk, depth: u16) {
        for &v in &f.block(b).insts {
            self.depth[v.idx()] = depth;

            for inner in f.inst(v).blocks() {
                self.nest(f, inner, depth + 1);
            }
        }
    }

    /// Returns what an element of a tile costs that is computed again, if that is
    /// possible.
    fn price(&self, f: &Func, plan: &Plan, v: Val) -> Option<u32> {
        let inst = f.inst(v);
        let args = f.args(v);

        // The sum over the operands, none of which may need the same part of a tile that
        // is not computed again.
        let all = |args: &[Val]| {
            args.iter()
                .try_fold(0, |n, &a| Some(n + self.of(f, plan, a)?))
        };

        match inst.op {
            Op::Splat | Op::Iota => Some(0),

            Op::Broadcast => {
                let from = args[0];
                let cost = self.of(f, plan, from).unwrap_or(ACCESS);
                let row = f.shape(f.ty(from)).dims().last();

                // One element fills whole vectors.
                Some(if plan.lanes > 1 && row == Some(&1) {
                    cost.min(1)
                } else {
                    cost
                })
            }

            Op::Permute => Some(self.of(f, plan, args[0]).unwrap_or(ACCESS)),

            Op::Reshape => {
                let (from, to) = (f.shape(f.ty(args[0])), f.shape(inst.ty));

                match self.of(f, plan, args[0]) {
                    Some(cost) => {
                        (cost == 0 || plan.lanes == 1 || plan.turn(to, last(to), from).is_some())
                            .then_some(cost)
                    }
                    None => (!plan.same(from, to)).then_some(ACCESS),
                }
            }

            Op::Load | Op::LoadMask => {
                let fixed = inst.flags.has(Flags::INVARIANT)
                    || self
                        .written
                        .iter()
                        .all(|&p| alias(f, p, args[0]) == Alias::No);

                if !fixed {
                    return None;
                }

                // A vector of lanes that are apart costs as much as the lanes.
                let near = matches!(strides(f, args[1])[last(f.shape(inst.ty))], Some(0 | 1));
                let own = if near || plan.lanes == 1 { ACCESS } else { CPU };

                Some(all(&args[1..])? + own)
            }

            op if op.has(Class::ELEM) => {
                let inner = all(args)?;
                let own = cost(op);

                // What follows from the position alone counts as free.
                match inner {
                    0 => (own <= CHEAP).then_some(0),
                    _ => Some(inner + own),
                }
            }

            _ => None,
        }
    }

    /// Returns what any element of an operand costs, or `None` if each part has only its
    /// own.
    fn of(&self, f: &Func, plan: &Plan, a: Val) -> Option<u32> {
        let inst = f.inst(a);

        if !inst.ty.is_tile() || inst.op == Op::Const {
            return Some(0);
        }

        // Every thread has all elements of such a sum.
        if inst.op == Op::Reduce
            && let Some(Fold::Rows(_)) = plan.fold(f.shape(f.ty(f.args(a)[0])), inst.imm())
        {
            return Some(1);
        }

        self.cost[a.idx()]
    }

    /// Returns whether another part of the kernel needs each element of a tile, and only
    /// one does.
    fn is_once(&self, f: &Func, users: &[Vec<Val>], v: Val) -> bool {
        let mut at = v;

        while let [u] = users[at.idx()][..] {
            let inst = f.inst(u);

            if self.depth[u.idx()] != self.depth[v.idx()] || !inst.ty.is_tile() {
                return false;
            }

            if matches!(inst.op, Op::Permute | Op::Reduce) {
                return true;
            }

            if !inst.op.has(Class::ELEM) && inst.op != Op::Reshape {
                return false;
            }

            at = u;
        }

        false
    }
}
