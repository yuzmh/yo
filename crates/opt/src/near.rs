//! Which elements of a tile a thread of a GPU has.
//!
//! By default a thread has every element whose distance is a multiple of the number of
//! threads. Such elements share nothing. If they are neighbors instead, one access reads
//! several of them, and an index that does not depend on a dimension is read once for all.
//! In a product of matrices, a thread with a block of 4 x 4 elements reads 8 vectors where
//! 16 threads would read 32 times one element. LLVM makes one access of neighbors, up to
//! [`VECTOR`] bytes. For a block of 16 x 16 elements its code for `gfx1032` has 2
//! instructions for each product of 32 threads, and 7 for each one of 256.
//!
//! The number of an element is that of the thread and that of the copy, whose bits are
//! mixed: a mask says which belong to the copy. This file chooses masks and the number of
//! threads that need the fewest accesses together.

use std::cmp::Reverse;

use yo_device::Caps;
use yo_yl::{Blk, Class, Func, Inst, Op, Scalar, Shape, Ty, Val, eval};

/// The most elements of a tile that one thread has.
const COPIES: u32 = 16;

/// The most values that a loop carries once each thread has several elements.
const CARRIED: u32 = 48;

/// Bytes that one access reads, as `global_load_dwordx4` does.
const VECTOR: u32 = 16;

/// How many values a [`probe`] visits.
const FUEL: u32 = 256;

/// How often a loop runs, compared with what is around it.
const TRIPS: u32 = 16;

/// How many iterations of a loop are joined, so that their accesses are.
pub(crate) const JOINED: u32 = 4;

/// Threads, and the bits of the copy for tiles of some numbers of elements.
pub(crate) struct Near {
    pub(crate) threads: u32,
    pub(crate) masks: Vec<(u32, u32)>,
}

/// An access to memory.
struct Access {
    /// The index, and the shape of its tile.
    index: Val,
    shape: Shape,

    /// Elements that one access can read.
    width: u64,

    /// How often it runs, in units of a [`JOINED`]th.
    weight: u32,
}

/// Returns a better distribution of elements than the usual one over `threads`, if there
/// is one. With `fixed`, their number has to stay.
pub(crate) fn near(f: &Func, caps: &Caps, threads: u32, fixed: bool) -> Option<Near> {
    let mut found = Search {
        f,
        accesses: Vec::new(),
        counts: Vec::new(),
        carried: 0,
        ordered: false,
    };
    found.block(Blk::ENTRY, None, JOINED);

    // Those operations count on the usual order.
    if found.ordered || found.accesses.is_empty() {
        return None;
    }

    let least = if fixed {
        threads
    } else {
        caps.subgroups.0.max(16).min(threads)
    };

    let mut best = Near {
        threads,
        masks: Vec::new(),
    };
    let mut cost = found.cost(&best);
    let mut count = threads;

    while count >= least {
        if found.fits(count) {
            let masks = found.masks(count);
            let new = Near {
                threads: count,
                masks,
            };
            let price = found.cost(&new);

            if price < cost {
                (best, cost) = (new, price);
            }
        }

        count /= 2;
    }

    (!best.masks.is_empty()).then_some(best)
}

/// What matters about a kernel.
struct Search<'f> {
    f: &'f Func,
    accesses: Vec<Access>,

    /// Numbers of elements of all tiles.
    counts: Vec<u32>,

    /// The most elements that a loop or condition carries.
    carried: u32,

    /// Whether some operation needs the usual order.
    ordered: bool,
}

impl Search<'_> {
    /// Visits a block, whose innermost loop has the given counter.
    fn block(&mut self, b: Blk, counter: Option<Val>, weight: u32) {
        let f = self.f;

        for &v in &f.block(b).insts {
            let inst = f.inst(v);

            let data = match inst.op {
                Op::Store | Op::StoreMask | Op::Atomic | Op::Cas => f.ty(f.args(v)[2]),
                _ => inst.ty,
            };

            if data.is_tile() && !self.counts.contains(&f.count(data)) {
                self.counts.push(f.count(data));
            }

            self.ordered |= match inst.op {
                Op::Scan => true,
                Op::Reduce => inst.ty.is_tile(),
                _ => false,
            };

            if matches!(inst.op, Op::Load | Op::Store) && data.is_tile() {
                self.access(v, data, counter, weight);
            }

            self.flow(v, inst, counter, weight);
        }
    }

    /// Visits the blocks of a loop or condition.
    fn flow(&mut self, v: Val, inst: &Inst, counter: Option<Val>, weight: u32) {
        let f = self.f;
        let mut carried = 0;

        for v in f.results(v) {
            if f.ty(v).is_tile() {
                carried += f.count(f.ty(v));
            }
        }

        self.carried = self.carried.max(carried);

        for b in inst.blocks() {
            match inst.op {
                Op::Loop => {
                    let unit = f.bits(f.args(v)[2]) == Some(1);
                    let counter = f.block(b).params().next().filter(|_| unit);

                    self.block(b, counter, weight.saturating_mul(TRIPS));
                }

                Op::Repeat => self.block(b, None, weight.saturating_mul(TRIPS)),
                _ => self.block(b, counter, weight),
            }
        }
    }

    fn access(&mut self, v: Val, data: Ty, counter: Option<Val>, mut weight: u32) {
        let f = self.f;
        let index = f.args(v)[1];

        // Joined iterations read neighbors.
        if counter.is_some_and(|c| follows(f, index, c)) {
            weight /= JOINED;
        }

        self.accesses.push(Access {
            index,
            shape: *f.shape(data),
            width: u64::from((VECTOR * 8 / data.elem().bits()).max(1)),
            weight,
        });
    }

    /// Returns whether so many threads do not have too many elements each.
    fn fits(&self, threads: u32) -> bool {
        let copies = |n: u32| n.div_ceil(threads);

        copies(self.carried) <= CARRIED && self.counts.iter().all(|&n| copies(n) <= COPIES)
    }

    /// Returns the best masks for all tiles that have more elements than threads.
    fn masks(&self, threads: u32) -> Vec<(u32, u32)> {
        let mut out = Vec::new();

        for &n in &self.counts {
            if !n.is_power_of_two() || n <= threads {
                continue;
            }

            let mut all = Vec::new();
            self.spread(n, (n / threads).ilog2(), 0, 0, &mut all);

            // The first is the usual one, which stays unless another is better.
            all.sort_by_key(|&mask| Reverse(mask));

            let cost = |&mask: &u32| self.price(n, n / threads, |k| deposit(k, mask));
            let best = all.into_iter().min_by_key(cost);

            out.extend(best.map(|mask| (n, mask)));
        }

        out
    }

    /// Lists the masks with `bits` ones for tiles of `n` elements. Each dimension gives
    /// some of its lowest bits, starting with those at the bit `from`.
    fn spread(&self, n: u32, bits: u32, from: u32, mask: u32, out: &mut Vec<u32>) {
        let last = n.ilog2();

        if bits == 0 {
            if !out.contains(&mask) {
                out.push(mask);
            }

            return;
        }

        if from >= last {
            return;
        }

        // The next bit where a dimension of some tile starts.
        let next = (self.accesses.iter())
            .filter(|a| a.shape.len() == n)
            .flat_map(|a| a.shape.strides())
            .filter(|s| s.is_power_of_two() && s.ilog2() > from)
            .map(u32::ilog2)
            .min()
            .unwrap_or(last)
            .min(last);

        for count in 0..=bits.min(next - from) {
            let ones = ((1 << count) - 1) << from;
            self.spread(n, bits - count, next, mask | ones, out);
        }
    }

    /// Returns what all accesses of a group cost.
    fn cost(&self, near: &Near) -> u64 {
        let mut out = 0;

        for (k, a) in self.accesses.iter().enumerate() {
            let n = a.shape.len();

            // Each number of elements is counted at once.
            if self.accesses[..k].iter().any(|b| b.shape.len() == n) {
                continue;
            }

            let mask = near.masks.iter().find(|m| m.0 == n).map(|m| m.1);
            let copies = n.div_ceil(near.threads);
            let at = |k: u32| mask.map_or(k * near.threads, |mask| deposit(k, mask));

            out += self.price(n, copies, at) * u64::from(near.threads);
        }

        out
    }

    /// Returns what the accesses of one thread to tiles of `n` elements cost. `at` gives
    /// the number of the element for each copy.
    fn price(&self, n: u32, copies: u32, at: impl Fn(u32) -> u32) -> u64 {
        let mut out = 0;

        for a in self.accesses.iter().filter(|a| a.shape.len() == n) {
            let places: Option<Vec<u64>> = (0..copies)
                .map(|k| probe(self.f, a.index, at(k), None, &mut { FUEL }))
                .collect();

            // What depends on data may lead anywhere.
            let Some(mut places) = places else {
                out += u64::from(copies * a.weight);
                continue;
            };

            places.sort_unstable();
            places.dedup();

            // Neighbors that fit into one access.
            let mut first = 0;
            let mut count = 1;

            for k in 1..places.len() {
                let joined = places[k] == places[k - 1] + 1 && places[k] < places[first] + a.width;

                if !joined {
                    first = k;
                    count += 1;
                }
            }

            out += count * u64::from(a.weight);
        }

        out
    }
}

/// Returns a number whose bits stand where the mask has ones.
pub(crate) fn deposit(k: u32, mask: u32) -> u32 {
    let args = [k, mask].map(u64::from);

    eval(Op::Pdep, Scalar::I32, Scalar::I32, &args).expect("it always has a result") as u32
}

/// Returns whether an index grows by one with the counter of a loop.
pub(crate) fn follows(f: &Func, index: Val, counter: Val) -> bool {
    let at = |n: u64| probe(f, index, 0, Some((counter, n)), &mut { FUEL });

    match (at(64), at(65)) {
        (Some(a), Some(b)) => b.wrapping_sub(a) == 1,
        _ => false,
    }
}

/// Computes one element of an index from arbitrary numbers for everything that is only
/// known when the kernel runs. So the distances between elements, and between the
/// iterations of a loop whose counter is given, are right by all odds, whatever the index
/// consists of. Returns `None` if the numbers come from memory, or it takes too long.
fn probe(f: &Func, v: Val, elem: u32, counter: Option<(Val, u64)>, fuel: &mut u32) -> Option<u64> {
    *fuel = fuel.checked_sub(1)?;

    let inst = f.inst(v);
    let args = f.args(v);

    if let Some(bits) = inst.bits() {
        return Some(bits);
    }

    if let Some((c, now)) = counter
        && c == v
    {
        return Some(now);
    }

    let place = match inst.op {
        Op::Iota => return Some(u64::from(elem) & inst.ty.elem().mask()),
        Op::Reshape | Op::Splat => elem,

        Op::Broadcast => {
            let from = f.shape(f.ty(args[0]));
            let to = f.shape(inst.ty);
            let steps = to.strides_from(from);

            (0..to.dims().len())
                .map(|k| elem / to.strides()[k] % to.dims()[k] * steps[k])
                .sum()
        }

        Op::Permute => {
            let (from, to) = (f.shape(f.ty(args[0])).strides(), f.shape(inst.ty));

            (0..to.dims().len())
                .map(|k| {
                    let axis = (inst.imm() >> (4 * k) & 15) as usize;
                    elem / to.strides()[k] % to.dims()[k] * from[axis]
                })
                .sum()
        }

        op if op.has(Class::ELEM) => {
            let mut bits = [0; 3];

            for (slot, &a) in bits.iter_mut().zip(args) {
                *slot = probe(f, a, elem, counter, fuel)?;
            }

            let from = f.ty(args[usize::from(op == Op::Select)]).elem();

            return eval(op, from, inst.ty.elem(), &bits[..args.len()]);
        }

        op if op.has(Class::READ) || inst.ty.is_tile() => return None,

        // Any number does.
        _ => {
            let number = u64::from(v.0 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 24;
            return Some(number & inst.ty.elem().mask());
        }
    };

    probe(f, args[0], place, counter, fuel)
}
