//! Tiles whose rows become columns, in square blocks of vectors.
//!
//! The elements of a vector of the result lie in different rows of memory, and reading them
//! one by one takes as many loads as there are lanes. A block of as many rows as a vector
//! has lanes needs one load for each row instead, and LLVM exchanges lanes in few steps.
//! The result goes to memory of the thread, or right to where the kernel stores it.

use yo_ana::strides;
use yo_device::Result;
use yo_yl::{Class, Func, MAX_RANK, Op, Space, Val};

use crate::{
    access::is_distinct,
    place::Memo,
    split::{Plan, last},
    tile::Tiles,
};

/// The most lanes of a block. More would become too much code.
const LANES: u32 = 8;

/// Returns whether a value is a tile that is best computed in blocks.
pub(crate) fn has_blocks(f: &Func, plan: &Plan, users: &[Vec<Val>], v: Val) -> bool {
    let inst = f.inst(v);

    if inst.op != Op::Permute || !(2..=LANES).contains(&plan.lanes) {
        return false;
    }

    let from = f.args(v)[0];
    let old = f.shape(f.ty(from));
    let (inner, outer) = (last(old), inst.source(last(old)));

    // Whoever needs other parts than rows of the result can read the operand instead.
    let is_plain = |&u: &Val| {
        let op = f.inst(u).op;

        matches!(op, Op::Store | Op::StoreMask) || op.has(Class::ELEM)
    };

    outer != inner
        && [inner, outer]
            .iter()
            .all(|&k| old.dims()[k].is_multiple_of(plan.lanes))
        && users[v.idx()].iter().all(is_plain)
        && is_apart(f, from, outer)
        && !is_apart(f, from, inner)
}

/// Returns whether neighbors along a dimension of a tile are apart in memory.
fn is_apart(f: &Func, v: Val, along: usize) -> bool {
    let inst = f.inst(v);
    let args = f.args(v);

    match inst.op {
        Op::Load | Op::LoadMask => !matches!(strides(f, args[1])[along], Some(0 | 1)),
        Op::Permute => is_apart(f, args[0], inst.source(along)),
        Op::Scan => along != last(f.shape(inst.ty)),
        op if op.has(Class::ELEM) => args.iter().any(|&a| is_apart(f, a, along)),
        _ => false,
    }
}

impl Tiles<'_> {
    /// Returns the store that takes a tile that [`has_blocks`] right from the registers. The
    /// operand has to be the same at that place, and no two elements go to the same one.
    fn taker(&self, v: Val) -> Option<Val> {
        let src = self.src;

        let [store] = self.users[v.idx()][..] else {
            return None;
        };
        let args = src.args(store);

        let is_direct = src.inst(store).op == Op::Store
            && self.lazy.has(src.args(v)[0])
            && strides(src, args[1])[last(src.shape(src.ty(v)))] == Some(1)
            && is_distinct(src, args[1]);

        is_direct.then_some(store)
    }

    /// Emits a tile in blocks if `v` is one or stores one. Returns whether it did.
    pub(crate) fn flips(&mut self, v: Val) -> Result<bool> {
        let src = self.src;
        let is_store = src.inst(v).op == Op::Store;
        let tile = if is_store { src.args(v)[2] } else { v };

        if !has_blocks(src, &self.plan, &self.users, tile) {
            return Ok(false);
        }

        let taker = self.taker(tile);

        if is_store && taker.is_none() {
            return Ok(false);
        }

        // One that waits for its store has no code yet.
        if is_store || taker.is_none() {
            self.flush()?;
            self.flip(tile, taker)?;
        }

        Ok(true)
    }

    /// Computes a tile in blocks, and writes it by the given store or to memory.
    fn flip(&mut self, v: Val, store: Option<Val>) -> Result<()> {
        let src = self.src;
        let inst = src.inst(v);
        let from = src.args(v)[0];

        let (new, old) = (*src.shape(inst.ty), *src.shape(src.ty(from)));
        let rank = new.dims().len();
        let lanes = self.plan.lanes;

        // The dimension of the result that the rows of the operand become.
        let down = (0..rank).find(|&k| inst.source(k) == rank - 1);
        let down = down.expect("a permutation has all dimensions");

        let buf = match store {
            Some(_) => None,
            None => Some(self.alloc(Space::Private, inst.ty.elem(), new.len())),
        };

        let zero = self.int(0);
        let mut coords = [zero; MAX_RANK];
        let mut open = Vec::with_capacity(rank);

        for (k, &d) in new.dims().iter().enumerate() {
            let is_side = k == down || k == rank - 1;
            let step = self.int(if is_side { lanes } else { 1 });
            let hi = self.int(d);

            let (outer, i, _) = self.b.open([zero, hi, step], &[]);
            coords[k] = i;
            open.push(outer);
        }

        // The rows of the operand lie along the last dimension of the result.
        let mut rows = Vec::with_capacity(lanes as usize);

        for k in 0..lanes {
            let near = self.beside(coords, rank - 1, k);
            let mut at = [zero; MAX_RANK];

            for (d, &c) in near[..rank].iter().enumerate() {
                at[inst.source(d)] = c;
            }

            let flat = self.ravel(&at[..rank], &old.strides());
            let pos = self.pos(src.ty(from), flat, at, lanes);
            rows.push(self.far(from, &pos));
        }

        for k in 0..lanes {
            let row: Vec<Val> = rows.iter().map(|&r| self.b.lane(r, k)).collect();
            let row = self.b.vector(&row);

            let at = self.beside(coords, down, k);
            let flat = self.ravel(&at[..rank], &new.strides());

            if let Some(buf) = buf {
                self.b.store(buf, flat, row);
            } else if let Some(store) = store {
                let pos = self.pos(inst.ty, flat, at, lanes);
                let mut memo = Memo::from_iter([(v, row)]);

                self.store(store, &pos, &mut memo)?;
            }
        }

        for outer in open.into_iter().rev() {
            self.b.close(outer, &[]);
        }

        self.homes[v.idx()].buf = buf;

        // Loops and conditions carry parts, not memory.
        if buf.is_some() && self.plan.is_straight(&new) {
            self.homes[v.idx()].copies = Some(self.copies(v));
        }

        Ok(())
    }

    /// Returns an index that is `k` further in one dimension.
    fn beside(&mut self, mut coords: [Val; MAX_RANK], dim: usize, k: u32) -> [Val; MAX_RANK] {
        let ahead = self.int(k);
        coords[dim] = self.offset(coords[dim], ahead);

        coords
    }
}
