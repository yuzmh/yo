//! The simplifier.
//!
//! It copies a kernel in program order, several times. Every instruction passes
//! through [`Rewriter::emit`], which folds it, finds an equal earlier value, applies
//! rules to it, and puts it into the outermost loop where it can stand. Operands are
//! final by then, so one sweep reaches what a worklist would, and replacing a value
//! costs one entry of a table.
//!
//! Two things of their own have their own files: `flow` copies or removes loops and
//! conditions, and `memory` forwards what is written to later reads.

use std::{cell::OnceCell, sync::LazyLock};

use rustc_hash::FxHashMap;
use yo_ana::{Fact, Facts, live, uses};
use yo_rule::{Expr, Match, Matcher, Pat, Src, Step};
use yo_yl::{Blk, Class, Flags, Func, Inst, Op, Ty, Val, eval};

use crate::{
    cost,
    lang::{STEPS, View, infer, literal},
    logic,
    mem::Memory,
    rules, sum,
};

/// The most sweeps over a kernel.
const ROUNDS: u32 = 6;

/// The deepest chain of rules that start from the result of another.
const DEPTH: u32 = 24;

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
        let count = other.rules.len().max(self.rules.len());
        self.rules.resize(count, 0);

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

    /// Returns how much changed. Moving instructions does not count, as it gives no
    /// later sweep anything to do.
    fn work(&self) -> u64 {
        let rules: u64 = self.rules.iter().map(|&n| u64::from(n)).sum();

        rules + u64::from(self.numbered + self.folded + self.loads + self.flow)
    }
}

/// Simplifies a kernel until nothing changes.
pub fn simp(f: &Func) -> (Func, Stats) {
    let matcher = rules();
    let mut stats = Stats {
        rules: vec![0; matcher.len()],
        ..Stats::default()
    };

    let mut out = sweep(f, matcher, &mut stats);

    while stats.rounds < ROUNDS {
        let work = stats.work();
        let next = sweep(&out, matcher, &mut stats);
        let same = stats.work() == work && next.len() >= out.len();

        out = next;

        if same {
            break;
        }
    }

    (out, stats)
}

/// Copies what a kernel needs. It still folds and merges values, but uses no rules.
pub fn compact(f: &Func) -> Func {
    static EMPTY: LazyLock<Matcher<Op>> = LazyLock::new(|| Matcher::new::<View<'static>>(&[]));

    sweep(f, &EMPTY, &mut Stats::default())
}

/// Copies a kernel once, and simplifies each instruction on the way.
fn sweep(f: &Func, matcher: &Matcher<Op>, stats: &mut Stats) -> Func {
    stats.rounds += 1;

    let mut rw = Rewriter {
        src: f,
        live: live(f),
        src_uses: uses(f),
        src_facts: OnceCell::new(),
        map: vec![Val::NONE; f.len()],
        dst: f.like(),
        facts: Vec::with_capacity(f.len()),
        uses: Vec::with_capacity(f.len()),
        home: Vec::with_capacity(f.len()),
        numbers: FxHashMap::default(),
        epochs: FxHashMap::default(),
        epoch: 0,
        memory: Memory::new(f),
        frames: vec![Frame::new(Blk::ENTRY, false)],
        fuel: 64 * f.len() as u32 + 4096,
        matcher,
        stats,
    };

    // The copy starts with the parameters, which keep their names.
    rw.sync();

    for k in 0..f.params.len() {
        rw.map[k] = Val(k as u32);
        rw.uses[k] = rw.src_uses[k];
    }

    rw.block(Blk::ENTRY);

    rw.dst
}

/// An instruction, and the state of the memory that it reads. The state is 0 for
/// those that read none.
pub(crate) type Key = (Inst, u32);

/// A block under construction.
pub(crate) struct Frame {
    pub(crate) at: Blk,

    /// Whether pure instructions may move out of it.
    pub(crate) is_loop: bool,

    /// Numbers to forget at the end of the block.
    pub(crate) keys: Vec<Key>,

    /// Values that the block knows more about, with their facts from before.
    pub(crate) facts: Vec<(Val, Fact)>,
}

impl Frame {
    pub(crate) fn new(at: Blk, is_loop: bool) -> Self {
        Self {
            at,
            is_loop,
            keys: Vec::new(),
            facts: Vec::new(),
        }
    }
}

/// The state of one sweep, which copies the kernel `src` to `dst`.
///
/// Values of `src` are called old, those of `dst` new. The tables with an entry for
/// each new value grow together, by [`track`](Self::track).
pub(crate) struct Rewriter<'a> {
    pub(crate) src: &'a Func,

    /// Whether each old value is needed.
    pub(crate) live: Vec<bool>,

    /// How many users each old value has.
    src_uses: Vec<u32>,

    /// What is known about each old value. Only loops and conditions ask for it.
    src_facts: OnceCell<Facts>,

    /// The new name of each old value.
    pub(crate) map: Vec<Val>,

    pub(crate) dst: Func,

    /// What is known about each new value.
    pub(crate) facts: Vec<Fact>,

    /// How many users each new value will have.
    pub(crate) uses: Vec<u32>,

    /// The depth of the block of each new value.
    pub(crate) home: Vec<u16>,

    /// The value that each instruction gave, as far as it can be used here.
    pub(crate) numbers: FxHashMap<Key, Val>,

    /// The state of the memory behind each pointer.
    pub(crate) epochs: FxHashMap<Val, u32>,

    /// The last state that was given out.
    pub(crate) epoch: u32,

    /// What else is known about memory.
    pub(crate) memory: Memory,

    /// The open blocks, from the outermost to the current one.
    pub(crate) frames: Vec<Frame>,

    /// How often rules may still be tried, so that a sweep ends in any case.
    fuel: u32,

    matcher: &'a Matcher<Op>,
    pub(crate) stats: &'a mut Stats,
}

impl Rewriter<'_> {
    /// Adds the entries of one new value to the tables.
    fn track(&mut self, fact: Fact) {
        self.facts.push(fact);
        self.uses.push(0);
        self.home.push(0);
    }

    /// Adds the entries of all values that the new kernel has gained.
    pub(crate) fn sync(&mut self) {
        for v in (self.facts.len() as u32..self.dst.len() as u32).map(Val) {
            let inst = self.dst.inst(v);

            let fact = match inst.op {
                Op::Const | Op::Param => Facts::of(&self.dst, inst, |_| unreachable!()),
                _ => Fact::any(inst.ty.elem()),
            };

            self.track(fact);
        }
    }

    /// Returns the number of blocks around the current one.
    pub(crate) fn depth(&self) -> usize {
        self.frames.len() - 1
    }

    /// Returns the current block.
    pub(crate) fn here(&self) -> Blk {
        self.frames[self.depth()].at
    }

    /// Returns what is known about an old value.
    pub(crate) fn src_fact(&self, old: Val) -> Fact {
        *self.src_facts.get_or_init(|| Facts::new(self.src)).get(old)
    }

    /// Returns a constant of the new kernel.
    pub(crate) fn constant(&mut self, ty: Ty, bits: u64) -> Val {
        let v = self.dst.constant(ty, bits);
        self.sync();

        v
    }

    /// Returns the new name of an old value.
    pub(crate) fn get(&mut self, old: Val) -> Val {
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

    /// Gives an old value its new name.
    pub(crate) fn set(&mut self, old: Val, new: Val) {
        self.map[old.idx()] = new;
        self.uses[new.idx()] += self.src_uses[old.idx()];
    }

    /// Returns an old instruction with new operands. It must own no block.
    pub(crate) fn copy(&mut self, v: Val) -> Inst {
        let src = self.src;
        let inst = src.inst(v);
        let old = src.args(v);

        // Nothing but loops and `yield` has more operands.
        let mut args = [Val::NONE; 4];

        for (slot, &a) in args.iter_mut().zip(old) {
            *slot = self.get(a);
        }

        let out = self.dst.make(inst.op, inst.ty, &args[..old.len()]);
        let out = out.with_flags(inst.flags).with_sub(inst.sub);

        if old.len() <= 2 {
            out.with_imm(inst.imm())
        } else {
            out
        }
    }

    /// Returns a value equal to the result of an instruction without effects.
    ///
    /// `depth` counts the rules whose results led here.
    pub(crate) fn emit(&mut self, mut inst: Inst, depth: u32) -> Val {
        if let Some(bits) = inst.bits() {
            return self.constant(inst.ty, bits);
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
        self.track(fact);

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

        if rank(args[0]) <= rank(args[1]) {
            return;
        }

        // Only `fma` has a third operand, which stays.
        let third = args.get(2).copied().unwrap_or(Val::NONE);
        let swapped = [args[1], args[0], third];

        *inst = Inst::new(inst.op, inst.ty, &swapped[..args.len()])
            .with_flags(inst.flags)
            .with_sub(inst.sub);
    }

    /// Computes an instruction whose operands are constants.
    fn fold(&mut self, inst: &Inst) -> Option<Val> {
        let args = self.dst.inst_args(inst);

        if inst.op.has(Class::ELEM) {
            let mut vals = [0; 3];

            for (slot, &a) in vals.iter_mut().zip(args) {
                *slot = self.dst.bits(a)?;
            }

            // The first operand of `select` is a Boolean, so the last one decides.
            let from = self.dst.ty(args[args.len() - 1]).elem();
            let bits = eval(inst.op, from, inst.ty.elem(), &vals[..args.len()])?;

            return Some(self.constant(inst.ty, bits));
        }

        // These move elements, and all elements of a constant are equal.
        let moves = matches!(
            inst.op,
            Op::Splat | Op::Reshape | Op::Broadcast | Op::Permute | Op::Extract
        );

        if !moves {
            return None;
        }

        let bits = self.dst.bits(args[0])?;

        Some(self.constant(inst.ty, bits))
    }

    /// Finds an earlier value that is equal.
    fn number(&self, inst: &Inst) -> Option<Val> {
        if inst.is_ext() {
            return None;
        }

        let find = |inst: Inst| self.numbers.get(&(inst, 0)).copied();

        if inst.flags == Flags::NONE {
            return find(*inst);
        }

        // An operation that promises less can stand for one that promises more.
        find(*inst).or_else(|| find(inst.with_flags(Flags::NONE)))
    }

    /// Notes the value of an instruction until the end of an open block.
    pub(crate) fn note(&mut self, frame: usize, key: Key, v: Val) {
        self.numbers.insert(key, v);
        self.frames[frame].keys.push(key);
    }

    /// Returns what replaces a drafted value, if anything does.
    fn rewrite(&mut self, v: Val, depth: u32) -> Option<Val> {
        if self.matcher.is_empty() {
            return None;
        }

        let view = View {
            func: &self.dst,
            facts: &self.facts,
        };
        let uses = &self.uses;

        let found = self.matcher.find(&view, v, |to, vars, inner| {
            // What has another user stays, so replacing it saves nothing.
            let gone = inner.iter().filter(|i| uses[i.idx()] <= 1);
            let old: u32 = gone.map(|&i| cost(view.func.inst(i).op)).sum();

            let new: u32 = (to.steps.iter())
                .filter(|step| !is_folded(view.func, to, step, vars))
                .map(|step| cost(step.op))
                .sum();

            new <= cost(view.func.inst(v).op) + old
        });

        if let Some(found) = found {
            let new = self.build(&found, v, depth)?;
            self.stats.rules[found.id] += 1;

            return Some(new);
        }

        self.round_trip(v, depth)
            .or_else(|| sum::combine(self, v, depth))
            .or_else(|| logic::minimize(self, v, depth))
    }

    /// Replaces an integer that is cut and widened again, whose width in between
    /// patterns cannot name.
    fn round_trip(&mut self, v: Val, depth: u32) -> Option<Val> {
        let inst = *self.dst.inst(v);

        if !matches!(inst.op, Op::Zext | Op::Sext) {
            return None;
        }

        let inner = self.dst.args(v)[0];

        if self.dst.inst(inner).op != Op::Trunc {
            return None;
        }

        let x = self.dst.args(inner)[0];

        if self.dst.ty(x) != inst.ty {
            return None;
        }

        let narrow = Fact::any(self.dst.ty(inner).elem());

        if inst.op == Op::Sext {
            let fact = &self.facts[x.idx()];
            let fits = fact.smin >= narrow.smin && fact.smax <= narrow.smax;

            return fits.then_some(x);
        }

        let mask = self.constant(inst.ty, narrow.max);

        Some(self.emit(Inst::new(Op::And, inst.ty, &[x, mask]), depth + 1))
    }

    /// Emits the result of a rule for the value `v`.
    fn build(&mut self, found: &Match<'_, Op, Val>, v: Val, depth: u32) -> Option<Val> {
        let vars = found.vars();
        let root = self.dst.ty(v);
        let types = infer(found.to, Some(root), |k| self.dst.ty(vars[k as usize]))?;

        // Relaxed arithmetic stays as relaxed as the strictest operation was.
        let mut relaxed = Flags::FAST;
        self.common_flags(&found.rule.from, v, &mut relaxed);

        let mut steps = [Val::NONE; STEPS];

        for (k, step) in found.to.steps.iter().enumerate() {
            let (ty, arg) = types[k];
            let mut args = [Val::NONE; 3];

            for (slot, &src) in args.iter_mut().zip(step.args()) {
                *slot = self.source(src, arg, vars, &steps)?;
            }

            let flags = if is_relaxed(step.op) {
                relaxed
            } else {
                Flags(step.flags)
            };
            let inst = Inst::new(step.op, ty, &args[..step.args().len()]).with_flags(flags);
            let new = self.emit(inst, depth + 1);

            self.uses[new.idx()] += 1;
            steps[k] = new;
        }

        self.source(found.to.root, root, vars, &steps)
    }

    /// Returns the value of an operand of a rule, which has the type `ty`.
    fn source(&mut self, src: Src, ty: Ty, vars: &[Val], steps: &[Val]) -> Option<Val> {
        let bits = match src {
            Src::Var(k) => return Some(vars[k as usize]),
            Src::Step(k) => return Some(steps[k as usize]),
            Src::Lit(lit) => literal(lit, ty.elem())?,
            Src::Bits(k) => u64::from(self.dst.ty(vars[k as usize]).elem().bits()),
        };

        Some(self.constant(ty, bits))
    }

    /// Intersects the flags of the floating-point operations that a rule matched.
    fn common_flags(&self, pat: &Pat<Op>, v: Val, out: &mut Flags) {
        let Pat::Node { op, args, .. } = pat else {
            return;
        };
        let inst = self.dst.inst(v);

        if inst.op != *op {
            return;
        }

        if is_relaxed(*op) {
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
        let fact = |k: usize| &self.facts[args[k].idx()];

        let proven = match inst.op {
            Op::Add | Op::Sub | Op::Mul => no_wrap(inst.op, fact(0), fact(1)),

            Op::Or => {
                let shared = !fact(0).zero & !fact(1).zero & inst.ty.elem().mask();

                flag(shared == 0, Flags::DISJOINT)
            }

            Op::Shl => {
                let Some(by) = self.dst.bits(args[1]).filter(|&by| by < 64) else {
                    return;
                };
                let (max, mask) = (fact(0).max, inst.ty.elem().mask());

                flag(max <= mask >> by, Flags::NUW) | flag(max <= mask >> 1 >> by, Flags::NSW)
            }

            _ => return,
        };

        self.dst.inst_mut(v).flags = inst.flags | proven;
    }

    /// Puts a drafted instruction into the outermost block where it may stand.
    fn place(&mut self, v: Val) {
        let inst = *self.dst.inst(v);
        let pure = inst.op.has(Class::PURE);
        let mut at = self.depth();

        if at > 0 && pure && self.is_safe(v) {
            let homes = self.dst.args(v).iter().map(|a| self.home[a.idx()]);
            let need = homes.max().unwrap_or(0) as usize;

            while at > need && self.frames[at].is_loop {
                at -= 1;
            }
        }

        if at < self.depth() {
            self.stats.hoisted += 1;
        }

        self.home[v.idx()] = at as u16;
        self.dst.place(self.frames[at].at, v);

        if pure && !inst.is_ext() {
            self.note(at, (inst, 0), v);
        }
    }

    /// Returns whether a pure instruction may run where the program would not run it.
    fn is_safe(&self, v: Val) -> bool {
        let inst = self.dst.inst(v);

        if !inst.op.has(Class::TRAP) {
            return true;
        }

        let divisor = &self.facts[self.dst.args(v)[1].idx()];

        match inst.op {
            Op::UDiv | Op::URem => divisor.min > 0,
            // A positive divisor is not -1 either, whose quotient may overflow.
            Op::SDiv | Op::SRem => divisor.smin > 0,
            _ => false,
        }
    }
}

/// Returns whether the flags of an operation relax floating-point arithmetic.
fn is_relaxed(op: Op) -> bool {
    op.has(Class::FLOAT) && !op.has(Class::CAST)
}

/// Returns whether a step only has constant operands, so that it folds.
fn is_folded(f: &Func, expr: &Expr<Op>, step: &Step<Op>, vars: &[Val]) -> bool {
    step.args().iter().all(|a| match *a {
        Src::Lit(_) | Src::Bits(_) => true,
        Src::Step(k) => is_folded(f, expr, &expr.steps[k as usize], vars),
        Src::Var(k) => f.inst(vars[k as usize]).op == Op::Const,
    })
}

/// Returns which ways of wrapping are impossible for a sum, difference or product.
fn no_wrap(op: Op, a: &Fact, b: &Fact) -> Flags {
    let any = Fact::any(a.elem);
    let signed = |v: Option<i64>| v.is_some_and(|v| (any.smin..=any.smax).contains(&v));
    let unsigned = |v: Option<u64>| v.is_some_and(|v| v <= any.max);

    let (nsw, nuw) = match op {
        Op::Add => (
            signed(a.smin.checked_add(b.smin)) && signed(a.smax.checked_add(b.smax)),
            unsigned(a.max.checked_add(b.max)),
        ),

        Op::Sub => (
            signed(a.smin.checked_sub(b.smax)) && signed(a.smax.checked_sub(b.smin)),
            a.min >= b.max,
        ),

        _ => {
            // The extremes of a product are at the corners of both ranges.
            let corner = |x: i64, y: i64| signed(x.checked_mul(y));
            let nsw = corner(a.smin, b.smin)
                && corner(a.smin, b.smax)
                && corner(a.smax, b.smin)
                && corner(a.smax, b.smax);

            (nsw, unsigned(a.max.checked_mul(b.max)))
        }
    };

    flag(nsw, Flags::NSW) | flag(nuw, Flags::NUW)
}

/// Returns a flag if its condition holds.
fn flag(holds: bool, flag: Flags) -> Flags {
    if holds { flag } else { Flags::NONE }
}
