//! The simplifier.
//!
//! It copies a kernel in program order. Every instruction passes through
//! [`Rewriter::emit`], which folds it, finds an equal earlier value, applies rules
//! to it, and puts it into the outermost loop where it can stand. Operands are
//! final by then, so one sweep reaches what a worklist would, and replacing a value
//! costs one entry of a table.

use rustc_hash::FxHashMap;
use yo_ana::{Alias, Fact, Facts, alias, live, refine, strides, trips, uses};
use yo_rule::{Expr, Match, Matcher, Src};
use yo_yl::{Blk, Class, Flags, Func, Inst, Op, Scalar, Ty, Val, eval};

use crate::{
    boolean, cost,
    lang::{View, infer, literal},
    linear, rules,
};

/// The most sweeps over a kernel.
const ROUNDS: usize = 6;

/// The deepest chain of rules that start from the result of another.
const DEPTH: u32 = 24;

/// The most instructions that an arm may have to become part of a `select`.
const ARM: usize = 8;

/// The most instructions that unrolling a short loop may give.
const UNROLL: u64 = 96;

/// Counts of what the simplifier did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Sweeps over the kernel.
    pub rounds: u32,
    /// Times that each rule applied, by its number in [`rules`](crate::rules()).
    pub rules: Vec<u32>,
    /// Values that equaled an earlier one.
    pub numbered: u32,
    /// Values that were constant.
    pub folded: u32,
    /// Loads that memory analysis answered.
    pub loads: u32,
    /// Instructions moved out of loops.
    pub hoisted: u32,
    /// Loops and conditions that vanished.
    pub flow: u32,
}

impl Stats {
    /// Adds the counts of another run.
    pub fn add(&mut self, other: &Self) {
        self.rules
            .resize(other.rules.len().max(self.rules.len()), 0);
        for (a, b) in self.rules.iter_mut().zip(&other.rules) {
            *a += b;
        }
        self.rounds += other.rounds;
        self.numbered += other.numbered;
        self.folded += other.folded;
        self.loads += other.loads;
        self.hoisted += other.hoisted;
        self.flow += other.flow;
    }

    fn work(&self) -> u64 {
        u64::from(self.numbered + self.folded + self.loads + self.flow)
            + self.rules.iter().map(|&n| u64::from(n)).sum::<u64>()
    }
}

/// Simplifies a kernel until nothing changes.
pub fn simplify(f: &Func) -> (Func, Stats) {
    let matcher = rules();
    let mut stats = Stats {
        rules: vec![0; matcher.len()],
        ..Stats::default()
    };
    let mut out = sweep(f, matcher, &mut stats);
    while (stats.rounds as usize) < ROUNDS {
        let before = (stats.work(), out.len());
        let next = sweep(&out, matcher, &mut stats);
        let same = stats.work() == before.0 && next.len() >= before.1;
        out = next;
        if same {
            break;
        }
    }

    (out, stats)
}

/// Copies what a kernel needs, and nothing else.
pub fn compact(f: &Func) -> Func {
    sweep(f, empty(), &mut Stats::default())
}

/// Returns a matcher without rules.
fn empty() -> &'static Matcher<Op> {
    static EMPTY: std::sync::LazyLock<Matcher<Op>> =
        std::sync::LazyLock::new(|| Matcher::new::<View<'static>>(&[]));

    &EMPTY
}

fn sweep(f: &Func, matcher: &Matcher<Op>, stats: &mut Stats) -> Func {
    stats.rounds += 1;
    let dst = f.like();
    let mut rw = Rewriter {
        src: f,
        live: live(f),
        src_uses: uses(f),
        src_facts: Facts::new(f),
        map: vec![Val::NONE; f.len()],
        facts: Vec::with_capacity(f.len()),
        uses: Vec::with_capacity(f.len()),
        home: Vec::with_capacity(f.len()),
        numbers: FxHashMap::default(),
        epochs: FxHashMap::default(),
        epoch: 0,
        frames: vec![Frame::new(Blk::ENTRY, false)],
        fuel: 64 * f.len() as u32 + 4096,
        matcher,
        stats,
        dst,
    };
    rw.sync();
    for k in 0..f.params.len() {
        rw.map[k] = Val(k as u32);
        rw.uses[k] = rw.src_uses[k];
    }
    rw.block(Blk::ENTRY);

    rw.dst
}

/// An instruction, and the state of the memory that it reads.
type Key = (Inst, u32);

/// A block under construction.
struct Frame {
    at: Blk,
    /// Whether pure instructions may move out of it.
    is_loop: bool,
    /// Numbers to forget at the end of the block.
    keys: Vec<Key>,
    /// Facts that hold only in this block, with those from before.
    facts: Vec<(Val, Fact)>,
}

impl Frame {
    fn new(at: Blk, is_loop: bool) -> Self {
        Self {
            at,
            is_loop,
            keys: Vec::new(),
            facts: Vec::new(),
        }
    }
}

/// The state of one sweep.
pub(crate) struct Rewriter<'a> {
    src: &'a Func,
    live: Vec<bool>,
    src_uses: Vec<u32>,
    src_facts: Facts,
    /// The new name of each old value.
    map: Vec<Val>,
    pub dst: Func,
    /// What is known about each new value.
    pub facts: Vec<Fact>,
    /// How many users each new value will have.
    pub uses: Vec<u32>,
    /// The depth of the block of each new value.
    home: Vec<u16>,
    numbers: FxHashMap<Key, Val>,
    /// The state of the memory behind each pointer.
    epochs: FxHashMap<Val, u32>,
    epoch: u32,
    frames: Vec<Frame>,
    fuel: u32,
    matcher: &'a Matcher<Op>,
    stats: &'a mut Stats,
}

impl Rewriter<'_> {
    /// Fills the tables for values that the kernel has gained.
    fn sync(&mut self) {
        for v in (self.facts.len() as u32..self.dst.len() as u32).map(Val) {
            let inst = self.dst.inst(v);
            self.facts.push(match inst.op {
                Op::Const | Op::Param => Facts::of(&self.dst, inst, |_| unreachable!()),
                _ => Fact::any(inst.ty.elem()),
            });
            self.uses.push(0);
            self.home.push(0);
        }
    }

    fn depth(&self) -> usize {
        self.frames.len() - 1
    }

    /// Returns a constant of the new kernel.
    pub fn constant(&mut self, ty: Ty, bits: u64) -> Val {
        let v = self.dst.constant(ty, bits);
        self.sync();

        v
    }

    /// Returns the new name of an old value.
    fn get(&mut self, old: Val) -> Val {
        if let Some(bits) = self.src.bits(old) {
            return self.constant(self.src.ty(old), bits);
        }
        let new = self.map[old.idx()];
        debug_assert!(new != Val::NONE, "%{} has no copy", old.0);
        // Inside of a condition more values are known than where they stand.
        match self.facts[new.idx()].known() {
            Some(bits) if self.dst.inst(new).op != Op::Const => {
                self.constant(self.dst.ty(new), bits)
            }
            _ => new,
        }
    }

    fn set(&mut self, old: Val, new: Val) {
        self.map[old.idx()] = new;
        self.uses[new.idx()] += self.src_uses[old.idx()];
    }

    /// Copies the instructions of a block into the current frame, and returns what
    /// the block gives.
    fn block(&mut self, b: Blk) -> Vec<Val> {
        let src = self.src;
        for &v in &src.block(b).insts {
            let inst = src.inst(v);
            if inst.op == Op::Yield {
                return self.ends(v);
            }
            if !self.live[v.idx()] {
                continue;
            }
            match inst.op {
                Op::Loop => self.counted(v),
                Op::Repeat => self.repeated(v),
                Op::If => self.branch(v),
                op if op.has(Class::READ) || op.has(Class::WRITE) => self.memory(v),
                _ => {
                    let new = self.copy(v);
                    let new = self.emit(new, 0);
                    self.set(v, new);
                }
            }
        }

        Vec::new()
    }

    /// Returns the values of a `yield`. Those that nothing needs are missing.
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

    /// Returns an old instruction with new operands.
    fn copy(&mut self, v: Val) -> Inst {
        let src = self.src;
        let inst = src.inst(v);
        let args: Vec<Val> = src.args(v).iter().map(|&a| self.get(a)).collect();
        let mut out = self.dst.make(inst.op, inst.ty, &args);
        (out.flags, out.sub) = (inst.flags, inst.sub);
        if args.len() <= 2 {
            out = out.with_imm(inst.imm());
        }

        out
    }

    /// Returns a value equal to the result of a pure instruction.
    pub fn emit(&mut self, mut inst: Inst, depth: u32) -> Val {
        if inst.op == Op::Const {
            return self.constant(inst.ty, inst.bits().expect("a constant"));
        }
        if inst.op.has(Class::COMM) {
            self.order(&mut inst);
        }
        if let Some(v) = self.fold(&inst) {
            self.stats.folded += 1;
            return v;
        }
        if let Some(v) = self.number(&inst) {
            self.stats.numbered += 1;
            return v;
        }

        let pure = inst.op.has(Class::PURE);
        let fact = Facts::of(&self.dst, &inst, |a| self.facts[a.idx()]);
        if let Some(bits) = fact.known().filter(|_| pure && !fact.is_empty()) {
            self.stats.folded += 1;
            return self.constant(inst.ty, bits);
        }

        let v = self.dst.draft(inst);
        self.sync();
        self.facts[v.idx()] = fact;
        if pure && depth < DEPTH && self.fuel > 0 {
            self.fuel -= 1;
            if let Some(new) = self.rewrite(v, depth) {
                return new;
            }
        }
        self.infer_flags(v);
        self.place(v);

        v
    }

    /// Puts constants last, and other operands into the order of their names.
    fn order(&self, inst: &mut Inst) {
        let args = self.dst.inst_args(inst);
        let rank = |v: Val| (self.dst.inst(v).op == Op::Const, v);
        if rank(args[0]) > rank(args[1]) {
            let mut args = args.to_vec();
            args.swap(0, 1);
            *inst = Inst::new(inst.op, inst.ty, &args)
                .with_flags(inst.flags)
                .with_sub(inst.sub);
        }
    }

    fn fold(&mut self, inst: &Inst) -> Option<Val> {
        let args = self.dst.inst_args(inst);
        if inst.op.has(Class::ELEM) {
            let mut vals = [0; 3];
            for (slot, &a) in vals.iter_mut().zip(args) {
                *slot = self.dst.bits(a)?;
            }
            let from = self.dst.ty(args[args.len() - 1]).elem();
            let bits = eval(inst.op, from, inst.ty.elem(), &vals[..args.len()])?;
            return Some(self.constant(inst.ty, bits));
        }
        let same = matches!(
            inst.op,
            Op::Splat | Op::Reshape | Op::Broadcast | Op::Permute | Op::Extract
        );
        if same {
            let bits = self.dst.bits(args[0])?;
            return Some(self.constant(inst.ty, bits));
        }

        None
    }

    fn number(&self, inst: &Inst) -> Option<Val> {
        if inst.is_ext() {
            return None;
        }
        // An operation that promises less can stand for one that promises more.
        let find = |inst: Inst| self.numbers.get(&(inst, 0)).copied();

        find(*inst).or_else(|| find(inst.with_flags(Flags::NONE)))
    }

    /// Applies rules to a drafted value.
    fn rewrite(&mut self, v: Val, depth: u32) -> Option<Val> {
        let view = View {
            func: &self.dst,
            facts: &self.facts,
        };
        let uses = &self.uses;
        let found = self.matcher.find(&view, v, |to, vars, inner| {
            let once = inner.iter().filter(|i| uses[i.idx()] <= 1);
            let old: u32 = once.map(|&i| cost(view.func.inst(i).op)).sum();
            let new: u32 = (to.steps.iter())
                .filter(|s| !is_folded(view.func, to, s, vars))
                .map(|s| cost(s.op))
                .sum();
            new <= cost(view.func.inst(v).op) + old
        });
        if let Some(found) = found {
            let new = self.build(&found, v, depth)?;
            self.stats.rules[found.id] += 1;
            return Some(new);
        }
        if self.matcher.is_empty() {
            return None;
        }

        self.round_trip(v, depth)
            .or_else(|| linear::combine(self, v, depth))
            .or_else(|| boolean::minimize(self, v, depth))
    }

    /// Replaces an integer that is cut and widened again, whose width in between
    /// patterns cannot name.
    fn round_trip(&mut self, v: Val, depth: u32) -> Option<Val> {
        let inst = *self.dst.inst(v);
        let inner = *self.dst.args(v).first()?;
        if !matches!(inst.op, Op::Zext | Op::Sext) || self.dst.inst(inner).op != Op::Trunc {
            return None;
        }
        let x = self.dst.args(inner)[0];
        if self.dst.ty(x) != inst.ty {
            return None;
        }
        let narrow = Fact::any(self.dst.ty(inner).elem());
        if inst.op == Op::Sext {
            let fact = &self.facts[x.idx()];
            return (fact.smin >= narrow.smin && fact.smax <= narrow.smax).then_some(x);
        }
        let mask = self.constant(inst.ty, narrow.max);

        Some(self.emit(Inst::new(Op::And, inst.ty, &[x, mask]), depth + 1))
    }

    /// Emits the result of a rule for the value `v`.
    fn build(&mut self, found: &Match<'_, Op, Val>, v: Val, depth: u32) -> Option<Val> {
        let vars = found.vars();
        let root = self.dst.ty(v);
        // Relaxed arithmetic stays as relaxed as the strictest operation was.
        let mut relaxed = Flags::FAST;
        let pat = &found.rule.from;
        self.common_flags(pat, v, &mut relaxed);

        let mut steps = Vec::with_capacity(found.to.steps.len());
        let types = infer(found.to, Some(root), |k| self.dst.ty(vars[k as usize]))?;
        for (step, (ty, arg)) in found.to.steps.iter().zip(types) {
            let mut args = [Val::NONE; 3];
            for (slot, &src) in args.iter_mut().zip(step.args()) {
                *slot = self.source(src, arg, vars, &steps)?;
            }
            let flags = if step.op.has(Class::FLOAT) && !step.op.has(Class::CAST) {
                relaxed
            } else {
                Flags(step.flags)
            };
            let inst = Inst::new(step.op, ty, &args[..step.args().len()]).with_flags(flags);
            let new = self.emit(inst, depth + 1);
            self.uses[new.idx()] += 1;
            steps.push(new);
        }

        self.source(found.to.root, root, vars, &steps)
    }

    fn source(&mut self, src: Src, ty: Ty, vars: &[Val], steps: &[Val]) -> Option<Val> {
        Some(match src {
            Src::Var(k) => vars[k as usize],
            Src::Step(k) => steps[k as usize],
            Src::Lit(lit) => {
                let bits = literal(lit, ty.elem())?;
                self.constant(ty, bits)
            }
            Src::Bits(k) => {
                let bits = self.dst.ty(vars[k as usize]).elem().bits();
                self.constant(ty, u64::from(bits))
            }
        })
    }

    /// Intersects the flags of the floating-point operations that a rule matched.
    fn common_flags(&self, pat: &yo_rule::Pat<Op>, v: Val, out: &mut Flags) {
        let yo_rule::Pat::Node { op, args, .. } = pat else {
            return;
        };
        let inst = self.dst.inst(v);
        if inst.op != *op {
            return;
        }
        if op.has(Class::FLOAT) && !op.has(Class::CAST) {
            out.0 &= inst.flags.0;
        }
        // The operands of commutative operations may have matched in either order,
        // so every operand is compared with every pattern of the same operation.
        for &a in self.dst.args(v) {
            for p in args.iter() {
                self.common_flags(p, a, out);
            }
        }
    }

    /// Adds the flags that facts prove.
    fn infer_flags(&mut self, v: Val) {
        let inst = *self.dst.inst(v);
        let args = self.dst.args(v);
        let mut flags = inst.flags;
        if matches!(inst.op, Op::Add | Op::Sub | Op::Mul | Op::Or) {
            let (a, b) = (self.facts[args[0].idx()], self.facts[args[1].idx()]);
            flags = flags | proven(inst.op, &a, &b);
        } else if inst.op == Op::Shl
            && let Some(n) = self.dst.bits(args[1])
        {
            let a = self.facts[args[0].idx()];
            let mask = inst.ty.elem().mask();
            if n < 64 && a.max <= mask >> n {
                flags = flags | Flags::NUW;
                if a.max <= mask >> 1 >> n {
                    flags = flags | Flags::NSW;
                }
            }
        }
        self.dst.inst_mut(v).flags = flags;
    }

    /// Puts a drafted instruction into the outermost block where it may stand.
    fn place(&mut self, v: Val) {
        let inst = *self.dst.inst(v);
        let mut at = self.depth();
        if inst.op.has(Class::PURE) && self.speculable(v) {
            let need = self.dst.args(v).iter().map(|a| self.home[a.idx()]).max();
            let need = need.unwrap_or(0) as usize;
            while at > need && self.frames[at].is_loop {
                at -= 1;
            }
        }
        if at < self.depth() {
            self.stats.hoisted += 1;
        }
        self.home[v.idx()] = at as u16;
        let frame = &mut self.frames[at];
        self.dst.place(frame.at, v);
        if !inst.is_ext() && inst.op.has(Class::PURE) {
            self.numbers.insert((inst, 0), v);
            frame.keys.push((inst, 0));
        }
    }

    /// Returns whether an instruction may run where the program would not run it.
    fn speculable(&self, v: Val) -> bool {
        let inst = self.dst.inst(v);
        if !inst.op.has(Class::TRAP) {
            return inst.op.has(Class::PURE);
        }
        let args = self.dst.args(v);
        match inst.op {
            Op::UDiv | Op::URem => self.facts[args[1].idx()].min > 0,
            Op::SDiv | Op::SRem => self.facts[args[1].idx()].smin > 0,
            _ => false,
        }
    }

    fn enter(&mut self, is_loop: bool, params: &[Ty]) -> Blk {
        let at = self.dst.add_block(params);
        self.sync();
        self.frames.push(Frame::new(at, is_loop));
        let depth = self.depth() as u16;
        for p in self.dst.block(at).params() {
            self.home[p.idx()] = depth;
        }

        at
    }

    fn leave(&mut self) {
        let frame = self.frames.pop().expect("a block is open");
        for key in frame.keys {
            self.numbers.remove(&key);
        }
        for (v, fact) in frame.facts.into_iter().rev() {
            self.facts[v.idx()] = fact;
        }
    }

    /// Ends the current block with a `yield`.
    fn end(&mut self, vals: &[Val]) {
        let at = self.frames[self.depth()].at;
        let inst = self.dst.make(Op::Yield, Ty::VOID, vals);
        self.dst.push(at, inst);
        self.sync();
    }

    /// Appends a loop or condition to the current block.
    fn push_flow(&mut self, op: Op, args: &[Val], blocks: &[Blk], results: &[Ty]) -> Val {
        let at = self.frames[self.depth()].at;
        let v = self.dst.push_flow(at, op, args, blocks, results);
        self.sync();
        let depth = self.depth() as u16;
        for r in self.dst.results(v) {
            self.home[r.idx()] = depth;
        }

        v
    }

    /// Returns which carried values of a loop are needed and change. The others are
    /// equal to their first value in every iteration, and get its name.
    fn carried(&mut self, v: Val, params: &[Val], next: &[Val], init: &[Val]) -> Vec<usize> {
        let src = self.src;
        let results: Vec<Val> = src.results(v).collect();
        let mut keep = Vec::new();
        for (k, &p) in params.iter().enumerate() {
            if !self.live[p.idx()] && !self.live[results[k].idx()] {
                // Its first value may have no copy either.
                continue;
            }
            if next[k] == p || next[k] == init[k] {
                let new = self.get(init[k]);
                self.set(p, new);
                self.set(results[k], new);
                self.stats.flow += 1;
            } else {
                keep.push(k);
            }
        }

        keep
    }

    fn counted(&mut self, v: Val) {
        let src = self.src;
        let args = src.args(v);
        let body = src.inst(v).body();
        let end = src.terminator(body).expect("verified");
        let params: Vec<Val> = src.block(body).params().collect();
        let bounds: Vec<Val> = args[..3].iter().map(|&a| self.get(a)).collect();
        let (lo, hi) = (self.facts[bounds[0].idx()], self.facts[bounds[1].idx()]);

        // Loops that run never, once, or a few times need no loop.
        let known = if lo.smin >= hi.smax {
            Some(0)
        } else {
            trips(src, v)
        };
        let size = src.block(body).insts.len() as u64;
        let nested = |b: &Blk| {
            src.block(*b)
                .insts
                .iter()
                .any(|&i| src.inst(i).blocks().count() > 0)
        };
        if let Some(n) = known
            && (n <= 1 || n * size <= UNROLL && !nested(&body))
        {
            self.stats.flow += 1;
            let results: Vec<Val> = src.results(v).collect();
            let mut state: Vec<Val> = Vec::with_capacity(results.len());
            for (k, &a) in args[3..].iter().enumerate() {
                let used = self.live[params[k + 1].idx()] || self.live[results[k].idx()];
                state.push(if used { self.get(a) } else { Val::NONE });
            }
            let ty = self.dst.ty(bounds[0]);
            for k in 0..n {
                let step = src.bits(args[2]).unwrap_or(0);
                let step = self.constant(ty, step.wrapping_mul(k));
                let i = self.emit(Inst::new(Op::Add, ty, &[bounds[0], step]), 0);
                self.set(params[0], i);
                for (&p, &s) in params[1..].iter().zip(&state) {
                    if s != Val::NONE {
                        self.set(p, s);
                    }
                }
                state = self.block(body);
            }
            for (r, s) in results.into_iter().zip(state) {
                if s != Val::NONE {
                    self.set(r, s);
                }
            }
            return;
        }

        self.clobber(v);
        let keep = self.carried(v, &params[1..], src.args(end), &args[3..]);
        let mut init = bounds.clone();
        for &k in &keep {
            let new = self.get(args[3 + k]);
            init.push(new);
        }
        let mut types = vec![src.ty(params[0])];
        types.extend(keep.iter().map(|&k| src.ty(params[k + 1])));

        let new = self.enter(true, &types);
        let inner: Vec<Val> = self.dst.block(new).params().collect();
        let old = std::iter::once(0).chain(keep.iter().map(|k| k + 1));
        for (&p, k) in inner.iter().zip(old) {
            self.facts[p.idx()] = *self.src_facts.get(params[k]);
            self.set(params[k], p);
        }
        // The bounds may be known better than in the old kernel.
        let i = Fact::srange(lo.elem, lo.smin, hi.smax.saturating_sub(1).max(lo.smin));
        self.facts[inner[0].idx()] = self.facts[inner[0].idx()].meet(&i);
        let ends = self.block(body);
        let ends: Vec<Val> = keep.iter().map(|&k| ends[k]).collect();
        self.end(&ends);
        self.leave();
        self.clobber(v);

        let out = self.push_flow(Op::Loop, &init, &[new], &types[1..]);
        self.dst.inst_mut(out).flags = src.inst(v).flags;
        self.finish(v, out, &keep);
    }

    fn repeated(&mut self, v: Val) {
        let src = self.src;
        let args = src.args(v);
        let body = src.inst(v).body();
        let end = src.terminator(body).expect("verified");
        let params: Vec<Val> = src.block(body).params().collect();

        self.clobber(v);
        let keep = self.carried(v, &params, &src.args(end)[1..], args);
        let init: Vec<Val> = keep.iter().map(|&k| self.get(args[k])).collect();
        let types: Vec<Ty> = keep.iter().map(|&k| src.ty(params[k])).collect();

        let new = self.enter(true, &types);
        let inner: Vec<Val> = self.dst.block(new).params().collect();
        for (&p, &k) in inner.iter().zip(&keep) {
            self.facts[p.idx()] = *self.src_facts.get(params[k]);
            self.set(params[k], p);
        }
        let ends = self.block(body);
        let mut out = vec![ends[0]];
        out.extend(keep.iter().map(|&k| ends[k + 1]));
        self.end(&out);
        self.leave();
        self.clobber(v);

        let out = self.push_flow(Op::Repeat, &init, &[new], &types);
        self.finish(v, out, &keep);
    }

    /// Names the results of a loop after those of its copy.
    fn finish(&mut self, old: Val, new: Val, keep: &[usize]) {
        let src = self.src;
        let results: Vec<Val> = src.results(old).collect();
        for (r, &k) in self.dst.results(new).zip(keep) {
            self.facts[r.idx()] = *self.src_facts.get(results[k]);
            self.set(results[k], r);
        }
    }

    fn branch(&mut self, v: Val) {
        let src = self.src;
        let arms = src.inst(v).arms();
        let results: Vec<Val> = src.results(v).collect();
        let cond = self.get(src.args(v)[0]);
        if let Some(bits) = self.dst.bits(cond) {
            self.stats.flow += 1;
            let ends = self.block(arms[usize::from(bits == 0)]);
            for (r, e) in results.into_iter().zip(ends) {
                if e != Val::NONE {
                    self.set(r, e);
                }
            }
            return;
        }

        let keep: Vec<usize> = (0..results.len())
            .filter(|&k| self.live[results[k].idx()])
            .collect();
        let mut blocks = [Blk::ENTRY; 2];
        let mut ends = [Vec::new(), Vec::new()];
        for k in 0..2 {
            let before = self.epochs.clone();
            blocks[k] = self.enter(false, &[]);
            self.assume(cond, k == 0);
            let all = self.block(arms[k]);
            ends[k] = keep.iter().map(|&k| all[k]).collect();
            self.leave();
            self.epochs = before;
        }
        self.clobber(v);

        // Short arms without effects run always, and `select` picks the results.
        let easy = blocks.iter().all(|&b| {
            let insts = &self.dst.block(b).insts;
            insts.len() <= ARM && insts.iter().all(|&i| self.easy(i))
        });
        if easy {
            self.stats.flow += 1;
            let at = self.frames[self.depth()].at;
            let depth = self.depth() as u16;
            for b in blocks {
                for i in std::mem::take(self.dst.block_mut(b)) {
                    // Outside of the arm its condition says nothing any more.
                    let fact = Facts::of(&self.dst, self.dst.inst(i), |a| self.facts[a.idx()]);
                    self.facts[i.idx()] = fact;
                    self.home[i.idx()] = depth;
                    self.dst.place(at, i);
                }
            }
            for (n, &k) in keep.iter().enumerate() {
                let (a, b) = (ends[0][n], ends[1][n]);
                let ty = self.dst.ty(a);
                let c = if ty.is_scalar() {
                    cond
                } else {
                    let ty = ty.with(Scalar::BOOL);
                    self.emit(Inst::new(Op::Splat, ty, &[cond]), 0)
                };
                let new = self.emit(Inst::new(Op::Select, ty, &[c, a, b]), 0);
                self.set(results[k], new);
            }
            return;
        }

        for (b, ends) in blocks.iter().zip(&ends) {
            self.frames.push(Frame::new(*b, false));
            self.end(ends);
            self.leave();
        }
        let types: Vec<Ty> = ends[0].iter().map(|&e| self.dst.ty(e)).collect();
        let new = self.push_flow(Op::If, &[cond], &blocks, &types);
        self.finish(v, new, &keep);
    }

    /// Returns whether an instruction costs little and may run at any time.
    fn easy(&self, v: Val) -> bool {
        let inst = self.dst.inst(v);
        // What the condition says about a divisor does not hold outside of it.
        inst.op.has(Class::PURE) && !inst.op.has(Class::TRAP) && cost(inst.op) <= 3
    }

    /// Notes what a condition says in the current block.
    fn assume(&mut self, cond: Val, truth: bool) {
        let mut facts = refine(&self.dst, cond, truth, |v| self.facts[v.idx()]);
        facts.push((cond, Fact::truth(Some(truth))));
        for (v, fact) in facts {
            if self.dst.inst(v).op == Op::Const {
                continue;
            }
            let old = self.facts[v.idx()];
            self.facts[v.idx()] = old.meet(&fact);
            self.frames
                .last_mut()
                .expect("a block is open")
                .facts
                .push((v, old));
        }
    }

    /// Forgets memory that a loop or condition of the old kernel writes.
    fn clobber(&mut self, flow: Val) {
        let src = self.src;
        let mut written = Vec::new();
        for b in src.inst(flow).blocks() {
            src.walk(b, &mut |v| {
                if src.inst(v).op.has(Class::WRITE) {
                    written.push(src.args(v).first().copied().unwrap_or(Val::NONE));
                }
            });
        }
        for ptr in written {
            // Memory that is reserved inside of the loop has no copy yet.
            let new = if ptr == Val::NONE {
                ptr
            } else {
                self.map[ptr.idx()]
            };
            self.written(new);
        }
    }

    fn state(&mut self, ptr: Val) -> u32 {
        let epoch = &mut self.epoch;
        *self.epochs.entry(ptr).or_insert_with(|| {
            *epoch += 1;
            *epoch
        })
    }

    /// Notes that memory behind a pointer changed, or any if there is none.
    fn written(&mut self, ptr: Val) {
        self.epoch += 1;
        for (&p, state) in &mut self.epochs {
            if ptr == Val::NONE || alias(&self.dst, p, ptr) != Alias::No {
                *state = self.epoch;
            }
        }
    }

    fn memory(&mut self, v: Val) {
        let inst = self.copy(v);
        let args = self.dst.inst_args(&inst).to_vec();
        let ptr = args.first().copied().unwrap_or(Val::NONE);

        match inst.op {
            Op::Assume => {
                if self.dst.bits(args[0]) == Some(1) {
                    return;
                }
                // What moves out of a loop must not rely on facts from inside.
                if !self.frames[self.depth()].is_loop {
                    self.assume(args[0], true);
                }
            }
            Op::Load | Op::LoadMask => {
                let mask = args.get(2).and_then(|&m| self.dst.bits(m));
                if mask == Some(0) {
                    let zero = self.constant(inst.ty, 0);
                    return self.set(v, zero);
                }
                let inst = if mask == Some(1) {
                    Inst::new(Op::Load, inst.ty, &args[..2]).with_flags(inst.flags)
                } else {
                    inst
                };
                let key = (inst, self.state(ptr));
                if let Some(&old) = self.numbers.get(&key) {
                    self.stats.loads += 1;
                    return self.set(v, old);
                }
                let new = self.keep(inst);
                self.note(key, new);
                return self.set(v, new);
            }
            Op::Store | Op::StoreMask => {
                let mask = args.get(3).and_then(|&m| self.dst.bits(m));
                if mask == Some(0) {
                    return;
                }
                // Writing back what was read changes nothing.
                let read = Inst::new(Op::Load, self.dst.ty(args[2]), &args[..2]);
                let key = (read, self.state(ptr));
                if self.numbers.get(&key) == Some(&args[2]) {
                    self.stats.loads += 1;
                    return;
                }
                let full = inst.op == Op::Store || mask == Some(1);
                let inst = if full {
                    Inst::new(Op::Store, Ty::VOID, &args[..3])
                } else {
                    inst
                };
                self.written(ptr);
                self.keep(inst);
                if full && self.distinct(args[1]) {
                    let key = (read, self.state(ptr));
                    self.note(key, args[2]);
                }
                return;
            }
            _ => {}
        }
        if inst.op == Op::Assume {
            self.keep(inst);
            return;
        }
        self.written(if inst.op == Op::Barrier {
            Val::NONE
        } else {
            ptr
        });
        let new = self.keep(inst);
        self.set(v, new);
    }

    /// Returns whether no two elements of an index are equal.
    fn distinct(&self, index: Val) -> bool {
        let ty = self.dst.ty(index);
        if ty.is_scalar() {
            return true;
        }
        let Some(s) = strides(&self.dst, index) else {
            return false;
        };
        // Each dimension steps over everything that the inner ones reach.
        let dims = if ty.is_tile() {
            self.dst.shape(ty).dims().to_vec()
        } else {
            vec![ty.lanes()]
        };
        let mut reach = 0;
        for (k, &d) in dims.iter().enumerate().rev().filter(|(_, d)| **d > 1) {
            if s[k].abs() <= reach {
                return false;
            }
            reach += s[k].abs() * i64::from(d - 1);
        }

        true
    }

    /// Appends an instruction with an effect.
    fn keep(&mut self, inst: Inst) -> Val {
        let at = self.frames[self.depth()].at;
        let v = self.dst.push(at, inst);
        self.sync();
        self.home[v.idx()] = self.depth() as u16;

        v
    }

    /// Notes the value of a load.
    fn note(&mut self, key: Key, v: Val) {
        self.numbers.insert(key, v);
        self.frames
            .last_mut()
            .expect("a block is open")
            .keys
            .push(key);
    }
}

/// Returns whether a step only has constant operands, so that it folds.
fn is_folded(f: &Func, expr: &Expr<Op>, step: &yo_rule::Step<Op>, vars: &[Val]) -> bool {
    step.args().iter().all(|a| match *a {
        Src::Lit(_) | Src::Bits(_) => true,
        Src::Step(k) => is_folded(f, expr, &expr.steps[k as usize], vars),
        Src::Var(k) => f.inst(vars[k as usize]).op == Op::Const,
    })
}

/// Returns the flags that hold for these operands.
fn proven(op: Op, a: &Fact, b: &Fact) -> Flags {
    let any = Fact::any(a.elem);
    let fits = |v: Option<i64>| v.is_some_and(|v| (any.smin..=any.smax).contains(&v));
    let below = |v: Option<u64>| v.is_some_and(|v| v <= any.max);
    let (nsw, nuw) = match op {
        Op::Add => (
            fits(a.smin.checked_add(b.smin)) && fits(a.smax.checked_add(b.smax)),
            below(a.max.checked_add(b.max)),
        ),
        Op::Sub => (
            fits(a.smin.checked_sub(b.smax)) && fits(a.smax.checked_sub(b.smin)),
            a.min >= b.max,
        ),
        Op::Mul => (
            [
                (a.smin, b.smin),
                (a.smin, b.smax),
                (a.smax, b.smin),
                (a.smax, b.smax),
            ]
            .iter()
            .all(|&(x, y)| fits(x.checked_mul(y))),
            below(a.max.checked_mul(b.max)),
        ),
        _ => {
            let apart = !a.zero & !b.zero & any.max == 0;
            return if apart { Flags::DISJOINT } else { Flags::NONE };
        }
    };
    let mut out = Flags::NONE;
    if nsw {
        out = out | Flags::NSW;
    }
    if nuw {
        out = out | Flags::NUW;
    }

    out
}
