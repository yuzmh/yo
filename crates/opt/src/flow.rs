//! Blocks, loops and conditions in a sweep.
//!
//! A loop keeps only the carried values that are needed and change. Loops with few
//! iterations are unrolled, conditions with a known answer leave one arm, and cheap
//! arms without effects become `select`.

use yo_ana::{Fact, Facts, counter, refine, trips};
use yo_yl::{Blk, Class, Inst, Op, Scalar, Ty, Val};

use crate::{
    cost,
    hoist::{Slot, Still},
    simp::{Frame, Rewriter},
};

/// The most instructions that an arm may have to become part of a `select`.
const ARM: usize = 8;

/// The most instructions that unrolling a short loop on numbers may give.
const UNROLL: u64 = 96;

/// The same for vectors. Copies of a longer body read rows again that were read before, and
/// LLVM then keeps more of them in registers than there are. In the benchmark `level`, `norm`
/// is 10 % slower with a limit of 36, and `softmax` 7 % with one of 0.
const VECTORS: u64 = 30;

/// The places that a loop keeps in registers, and what is needed to end it.
struct Held {
    /// The places, with their values before the loop.
    still: Still,

    /// Whether the loop runs at all.
    runs: Val,

    /// Loads from before the loop, and what they gave.
    loads: Vec<(Inst, Val)>,

    /// The pointers that the group wrote through before.
    dirty: Vec<Val>,
}

impl Rewriter<'_> {
    /// Copies the instructions of a block into the current frame, and returns what
    /// the block gives.
    pub(crate) fn block(&mut self, b: Blk) -> Vec<Val> {
        let src = self.src;

        for &v in &src.block(b).insts {
            let op = src.inst(v).op;

            if op == Op::Yield {
                return self.ends(v);
            }

            if !self.live[v.idx()] {
                continue;
            }

            match op {
                Op::Loop => self.counted(v),
                Op::Repeat => self.repeated(v),
                Op::If => self.branch(v),
                _ if op.has(Class::READ) || op.has(Class::WRITE) => self.memory(v),

                _ => {
                    let inst = self.copy(v);
                    let new = self.emit_unless(self.is_calm(v), inst, 0);
                    self.set(v, new);
                }
            }
        }

        Vec::new()
    }

    /// Returns the values of a `yield`, with `NONE` for those that nothing needs.
    fn ends(&mut self, v: Val) -> Vec<Val> {
        let src = self.src;

        (src.args(v).iter())
            .map(|&a| {
                let free = matches!(src.inst(a).op, Op::Const | Op::Param);

                if free || self.live[a.idx()] {
                    self.get(a)
                } else {
                    Val::NONE
                }
            })
            .collect()
    }

    /// Opens a block with parameters of the given types.
    fn enter(&mut self, is_loop: bool, params: &[Ty]) -> Blk {
        let at = self.dst.add_block(params);
        self.sync();
        self.memory.unread.clear();

        let is_old = self.frames[self.depth()].is_old;
        self.frames.push(Frame {
            is_old,
            ..Frame::new(at, is_loop)
        });

        let depth = self.depth() as u16;

        for p in self.dst.block(at).params() {
            self.home[p.idx()] = depth;
        }

        at
    }

    /// Closes the current block, and forgets what only holds inside.
    fn leave(&mut self) {
        let frame = self.frames.pop().expect("a block is open");
        self.memory.unread.clear();

        for key in frame.keys {
            self.numbers.remove(&key);
        }

        // A value may have learned several times. The first entry is the oldest.
        for (v, fact) in frame.facts.into_iter().rev() {
            self.facts[v.idx()] = fact;
        }
    }

    /// Ends the current block with a `yield`.
    fn end(&mut self, vals: &[Val]) {
        let inst = self.dst.make(Op::Yield, Ty::VOID, vals);
        self.dst.push(self.here(), inst);
        self.sync();
    }

    /// Appends a loop or condition to the current block.
    fn push_flow(&mut self, op: Op, args: &[Val], blocks: &[Blk], results: &[Ty]) -> Val {
        let v = self.dst.push_flow(self.here(), op, args, blocks, results);
        self.sync();

        let depth = self.depth() as u16;

        for r in self.dst.results(v) {
            self.home[r.idx()] = depth;
        }

        v
    }

    /// Names the results of a loop or condition that vanished.
    fn replace(&mut self, old: Val, vals: &[Val]) {
        for (r, &new) in self.src.results(old).zip(vals) {
            if new != Val::NONE {
                self.set(r, new);
            }
        }
    }

    /// Names the results of a loop or condition after those of its copy, which only
    /// has the results whose numbers are in `keep`.
    fn finish(&mut self, old: Val, new: Val, keep: &[usize]) {
        let results: Vec<Val> = self.src.results(old).collect();

        for (r, &k) in self.dst.results(new).zip(keep) {
            self.facts[r.idx()] = self.src_fact(results[k]);
            self.set(results[k], r);
        }
    }

    /// Returns which carried values of a loop are needed and change. The others are
    /// equal to their first value in every iteration, and get its name.
    fn carried(&mut self, v: Val, params: &[Val], next: &[Val], init: &[Val]) -> Vec<usize> {
        let mut keep = Vec::new();

        for (k, (&p, r)) in params.iter().zip(self.src.results(v)).enumerate() {
            if !self.live[p.idx()] && !self.live[r.idx()] {
                // Its first value may have no copy either.
                continue;
            }

            if next[k] != p && next[k] != init[k] {
                keep.push(k);
                continue;
            }

            let new = self.get(init[k]);
            self.set(p, new);
            self.set(r, new);
            self.stats.flow += 1;
        }

        keep
    }

    /// Reads the places that a loop keeps in registers, and forgets the memory that it
    /// writes. A loop with `bounds` may not run at all.
    fn hold(&mut self, v: Val, bounds: Option<&[Val]>) -> Held {
        let mut still = self.still(v);

        let runs = match bounds {
            Some(bounds) if !still.is_empty() => self.emit(Inst::new(Op::Slt, Ty::BOOL, bounds), 0),

            _ => self.constant(Ty::BOOL, 1),
        };

        let loads = self.fetch(&mut still, runs);
        let dirty = self.memory.dirty.clone();
        self.clobber(v);

        Held {
            still,
            runs,
            loads,
            dirty,
        }
    }

    /// Opens the body of a loop with copies of the given old parameters. The places that
    /// it holds follow them.
    fn open(&mut self, params: &[Val], held: &Held) -> Blk {
        let slots = &held.still.slots;
        let own = params.iter().map(|&p| self.src.ty(p));
        let types: Vec<Ty> = own.chain(slots.iter().map(|s| s.ty)).collect();
        let body = self.enter(true, &types);

        for (new, &old) in self.dst.block(body).params().zip(params) {
            self.facts[new.idx()] = self.src_fact(old);
            self.set(old, new);
        }

        let carried = self.dst.block(body).params().skip(params.len());
        let slots = slots.iter().zip(carried);
        let slots = slots.map(|(&slot, now)| Slot { now, ..slot });
        self.memory.slots.extend(slots);

        self.expect(&held.loads);

        body
    }

    /// Ends the body of a loop, whose values follow in `ends`, and appends the loop. Its
    /// first results are those of the old loop `v` whose numbers are in `keep`. The others
    /// go to the places that it holds.
    fn close(
        &mut self,
        v: Val,
        mut init: Vec<Val>,
        mut ends: Vec<Val>,
        body: Blk,
        keep: &[usize],
        held: Held,
    ) {
        let slots = held.still.slots;
        let count = keep.len() + slots.len();
        init.extend(slots.iter().map(|s| s.now));

        let first = self.memory.slots.len() - slots.len();
        ends.extend(self.memory.slots.drain(first..).map(|s| s.now));

        self.end(&ends);
        self.leave();
        self.memory.dirty = held.dirty;
        self.clobber(v);

        // The condition of a `Repeat` is no result.
        let results = &ends[ends.len() - count..];
        let types: Vec<Ty> = results.iter().map(|&v| self.dst.ty(v)).collect();

        let old = self.src.inst(v);
        let new = self.push_flow(old.op, &init, &[body], &types);
        self.dst.inst_mut(new).flags = old.flags;

        let last = self.dst.results(new).skip(keep.len());

        for (slot, now) in slots.iter().zip(last) {
            self.put(slot, now, held.runs);
        }

        self.finish(v, new, keep);
    }

    /// Copies a `Loop`, whose first parameter is the counter.
    fn counted(&mut self, v: Val) {
        let src = self.src;
        let args = src.args(v);
        let bounds = [0, 1, 2].map(|k| self.get(args[k]));
        let (lo, hi) = (self.facts[bounds[0].idx()], self.facts[bounds[1].idx()]);

        if let Some(count) = self.short_trips(v, &lo, &hi) {
            self.stats.flow += 1;
            self.unroll(v, bounds[0], count);
            return;
        }

        let old = src.inst(v).body();
        let end = src.terminator(old).expect("verified");
        let params: Vec<Val> = src.block(old).params().collect();

        let held = self.hold(v, Some(&bounds[..2]));
        let keep = self.carried(v, &params[1..], src.args(end), &args[3..]);
        let mut init = bounds.to_vec();
        init.extend(keep.iter().map(|&k| self.get(args[3 + k])));

        let mut kept = vec![params[0]];
        kept.extend(keep.iter().map(|&k| params[1 + k]));

        let body = self.open(&kept, &held);

        // The bounds may be known better than in the old kernel.
        let at = self.get(params[0]);
        let step = &self.facts[bounds[2].idx()];
        self.facts[at.idx()] = self.facts[at.idx()].meet(&counter(&lo, &hi, step));

        self.below(at, bounds[1], lo.smin >= 0);
        self.compare(params[0], at);

        let ends = self.block(old);
        let ends = keep.iter().map(|&k| ends[k]).collect();

        self.close(v, init, ends, body, &keep, held);
    }

    /// Notes that a counter is less than the end of its loop.
    fn below(&mut self, counter: Val, end: Val, is_positive: bool) {
        let yes = self.constant(Ty::BOOL, 1);

        for op in [Op::Slt, Op::Ult] {
            if op == Op::Slt || is_positive {
                let less = Inst::new(op, Ty::BOOL, &[counter, end]);
                self.note(self.depth(), (less, 0), yes);
            }
        }
    }

    /// Returns how often the body of a loop runs, if that is never, once, or so
    /// rarely that the copies of the body are short. Such loops need no loop.
    fn short_trips(&self, v: Val, lo: &Fact, hi: &Fact) -> Option<u64> {
        let src = self.src;

        let count = if lo.smin >= hi.smax {
            0
        } else {
            trips(src, v)?
        };

        if count <= 1 {
            return Some(count);
        }

        let insts = &src.block(src.inst(v).body()).insts;
        let total = count.saturating_mul(insts.len() as u64);
        let is_flat = || insts.iter().all(|&i| src.inst(i).blocks().next().is_none());

        // LLVM unrolls the outer loop as well if the inner one is gone, which is slower.
        let most = if insts.iter().all(|&i| !src.ty(i).is_vector()) {
            UNROLL
        } else if self.frames.iter().any(|f| f.is_loop) {
            0
        } else {
            VECTORS
        };

        (total <= most && is_flat()).then_some(count)
    }

    /// Copies the body of a loop once for each iteration, starting at `lo`.
    fn unroll(&mut self, v: Val, lo: Val, count: u64) {
        let src = self.src;
        let args = src.args(v);
        let body = src.inst(v).body();
        let ty = self.dst.ty(lo);

        let params: Vec<Val> = src.block(body).params().collect();
        let (&counter, params) = params.split_first().expect("a loop has a counter");

        let mut state: Vec<Val> = (params.iter().zip(src.results(v)).zip(&args[3..]))
            .map(|((&p, r), &init)| {
                if self.live[p.idx()] || self.live[r.idx()] {
                    self.get(init)
                } else {
                    Val::NONE
                }
            })
            .collect();

        // The step is only unknown if the body never runs, or runs once.
        let step = src.bits(args[2]).unwrap_or(0);

        for k in 0..count {
            let by = self.constant(ty, step.wrapping_mul(k));
            let i = self.emit(Inst::new(Op::Add, ty, &[lo, by]), 0);
            self.set(counter, i);

            for (&p, &new) in params.iter().zip(&state) {
                if new != Val::NONE {
                    self.set(p, new);
                }
            }

            state = self.block(body);
        }

        self.replace(v, &state);
    }

    /// Copies a `Repeat`, whose `yield` starts with the condition to go on.
    fn repeated(&mut self, v: Val) {
        let src = self.src;
        let args = src.args(v);
        let old = src.inst(v).body();
        let end = src.terminator(old).expect("verified");
        let params: Vec<Val> = src.block(old).params().collect();

        let held = self.hold(v, None);
        let keep = self.carried(v, &params, &src.args(end)[1..], args);
        let init = keep.iter().map(|&k| self.get(args[k])).collect();
        let kept: Vec<Val> = keep.iter().map(|&k| params[k]).collect();

        let body = self.open(&kept, &held);
        let all = self.block(old);

        let mut ends = vec![all[0]];
        ends.extend(keep.iter().map(|&k| all[1 + k]));

        self.close(v, init, ends, body, &keep, held);
    }

    /// Copies an `If`.
    fn branch(&mut self, v: Val) {
        let src = self.src;
        let [then, other] = src.inst(v).arms();
        let cond = self.get(src.args(v)[0]);

        if let Some(bits) = self.dst.bits(cond) {
            self.stats.flow += 1;

            let ends = self.block(if bits == 0 { other } else { then });
            self.replace(v, &ends);

            return;
        }

        let mut keep: Vec<usize> = (src.results(v).enumerate())
            .filter(|(_, r)| self.live[r.idx()])
            .map(|(k, _)| k)
            .collect();

        let (then, mut a) = self.arm(then, cond, true, &keep);
        let (other, mut b) = self.arm(other, cond, false, &keep);
        self.clobber(v);

        if self.is_cheap(then) && self.is_cheap(other) {
            self.stats.flow += 1;
            self.dissolve(then);
            self.dissolve(other);

            // The condition picks what the instructions of both arms give.
            let results: Vec<Val> = src.results(v).collect();

            for (&k, (&a, &b)) in keep.iter().zip(a.iter().zip(&b)) {
                let ty = self.dst.ty(a);

                let cond = if ty.is_scalar() {
                    cond
                } else {
                    let mask = ty.with(Scalar::BOOL);
                    self.emit(Inst::new(Op::Splat, mask, &[cond]), 0)
                };

                let new = self.emit(Inst::new(Op::Select, ty, &[cond, a, b]), 0);
                self.set(results[k], new);
            }

            return;
        }

        // What both arms give stands before them.
        for k in (0..keep.len()).rev() {
            if a[k] != b[k] {
                continue;
            }

            let result = src.results(v).nth(keep.remove(k)).expect("it is kept");
            self.set(result, a.remove(k));
            b.remove(k);
            self.stats.flow += 1;
        }

        for (at, ends) in [(then, &a), (other, &b)] {
            self.frames.push(Frame::new(at, false));
            self.end(ends);
            self.leave();
        }

        let types: Vec<Ty> = a.iter().map(|&e| self.dst.ty(e)).collect();
        let new = self.push_flow(Op::If, &[cond], &[then, other], &types);

        self.finish(v, new, &keep);
    }

    /// Copies an arm that runs if `cond` is `truth`. Returns the new block, which
    /// has no `yield` yet, and the values that it gives for the results in `keep`.
    fn arm(&mut self, old: Blk, cond: Val, truth: bool, keep: &[usize]) -> (Blk, Vec<Val>) {
        let epochs = self.epochs.clone();
        let dirty = self.memory.dirty.clone();

        let new = self.enter(false, &[]);
        self.assume(cond, truth);
        let ends = self.block(old);
        self.leave();

        self.epochs = epochs;
        self.memory.dirty = dirty;

        (new, keep.iter().map(|&k| ends[k]).collect())
    }

    /// Returns whether an arm is so short, and free of effects, that it may always
    /// run.
    fn is_cheap(&self, arm: Blk) -> bool {
        let insts = &self.dst.block(arm).insts;

        insts.len() <= ARM
            && insts.iter().all(|&v| {
                let op = self.dst.inst(v).op;

                // What the condition says about a divisor does not hold outside.
                op.has(Class::PURE) && !op.has(Class::TRAP) && cost(op) <= 3
            })
    }

    /// Moves the instructions of an arm into the current block.
    fn dissolve(&mut self, arm: Blk) {
        let at = self.here();
        let depth = self.depth() as u16;

        for v in std::mem::take(self.dst.block_mut(arm)) {
            // Outside of the arm its condition says nothing any more.
            let fact = Facts::of(&self.dst, self.dst.inst(v), |a| self.facts[a.idx()]);

            self.facts[v.idx()] = fact;
            self.home[v.idx()] = depth;
            self.dst.place(at, v);
        }
    }

    /// Notes what a condition says in the current block.
    pub(crate) fn assume(&mut self, cond: Val, truth: bool) {
        let mut facts = refine(&self.dst, cond, truth, |v| self.facts[v.idx()]);
        facts.push((cond, Fact::truth(Some(truth))));

        let is_old = self.is_same(cond);
        self.frames.last_mut().expect("a block is open").is_old &= is_old;

        for (v, fact) in facts {
            if self.dst.inst(v).op == Op::Const {
                continue;
            }

            let old = self.facts[v.idx()];
            self.facts[v.idx()] = old.meet(&fact);

            let frame = self.frames.last_mut().expect("a block is open");
            frame.facts.push((v, old));
        }
    }
}
