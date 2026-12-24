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
use yo_rule::{Found, Match, Matcher, Src, Type};
use yo_yl::{Blk, Class, Flags, Func, Inst, Op, Scalar, Ty, Val, eval};

use crate::{
    lang::{View, literal},
    logic,
    mem::Memory,
    rules, sum,
};

/// How far below a value the search for a cheaper sum or logic looks.
pub(crate) const FAR: u8 = 12;

/// The most operations of the result of a rule.
const STEPS: usize = 32;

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

    let (mut out, mut past) = sweep(f, matcher, &mut stats, Past::default());

    while stats.rounds < ROUNDS {
        let work = stats.work();
        let (next, now) = sweep(&out, matcher, &mut stats, past);
        past = now;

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
    static EMPTY: LazyLock<Matcher<Op>> = LazyLock::new(|| Matcher::new::<View<'static>>([]));

    sweep(f, &EMPTY, &mut Stats::default(), Past::default()).0
}

/// What a sweep knows about the values that it made, for the next one.
#[derive(Default)]
struct Past {
    facts: Vec<Fact>,

    /// Whether no rule matched the value, whatever other users it has.
    calm: Vec<bool>,
}

/// Copies a kernel once, and simplifies each instruction on the way. `past` comes from
/// the sweep that made the kernel, if there was one.
fn sweep(f: &Func, matcher: &Matcher<Op>, stats: &mut Stats, past: Past) -> (Func, Past) {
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
        calm: Vec::with_capacity(f.len()),
        still: Vec::with_capacity(f.len()),
        past,
        blocked: false,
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

    for k in (0..f.params.len() as u32).map(Val) {
        rw.set(k, k);
    }

    rw.block(Blk::ENTRY);

    let past = Past {
        facts: rw.facts,
        calm: rw.calm,
    };

    (rw.dst, past)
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

    /// Whether everything that the block knows more was known in the last sweep too.
    pub(crate) is_old: bool,
}

impl Frame {
    pub(crate) fn new(at: Blk, is_loop: bool) -> Self {
        Self {
            at,
            is_loop,
            keys: Vec::new(),
            facts: Vec::new(),
            is_old: true,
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

    /// Whether no rule matched each new value, whatever other users it has.
    calm: Vec<bool>,

    /// The first old value that each new one stands for, and how many levels of its
    /// operands are copies of the old ones, with equal facts.
    still: Vec<(Val, u8)>,

    /// What the last sweep left.
    past: Past,

    /// Whether the search for a cheaper sum or logic stopped at a value with several
    /// users.
    pub(crate) blocked: bool,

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
        self.calm.push(false);
        self.still.push((Val::NONE, 0));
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

        if self.still[new.idx()].0 == Val::NONE {
            self.compare(old, new);
        }
    }

    /// Finds out how far a new value is the copy of an old one.
    pub(crate) fn compare(&mut self, old: Val, new: Val) {
        let Some(fact) = self.past.facts.get(old.idx()) else {
            return;
        };

        let (a, b) = (self.src.inst(old), self.dst.inst(new));
        let same = a.op == b.op && a.flags == b.flags && *fact == self.facts[new.idx()];

        // The operands are copies too, though perhaps in another order.
        let args = self.src.args(old);
        let copied = |a: &Val| {
            let new = match self.src.inst(*a).op {
                Op::Const => return true,
                _ => self.map[a.idx()],
            };

            self.dst.inst_args(b).contains(&new)
        };

        let level = if same && args.iter().all(copied) {
            self.level(old).saturating_add(1)
        } else {
            0
        };

        self.still[new.idx()] = (old, level);
    }

    /// Returns how many levels of the operands of an old value have not changed.
    fn level(&self, old: Val) -> u8 {
        let level = |a: &Val| {
            if self.src.inst(*a).op == Op::Const {
                return u8::MAX;
            }

            let new = self.map[a.idx()].idx();

            match self.still[new] {
                (first, level) if first == *a && self.facts[new].known().is_none() => level,
                _ => 0,
            }
        };

        self.src
            .args(old)
            .iter()
            .map(level)
            .min()
            .unwrap_or(u8::MAX)
    }

    /// Returns whether a new value and all below it are copies with equal facts.
    pub(crate) fn is_same(&self, new: Val) -> bool {
        self.still[new.idx()].1 == u8::MAX
    }

    /// Returns whether the last sweep already showed that no rule matches the copy of
    /// an old value.
    pub(crate) fn is_calm(&self, old: Val) -> bool {
        let known = self.past.calm.get(old.idx()) == Some(&true);

        if !known || !self.frames[self.depth()].is_old {
            return false;
        }

        // Sums and logic are looked at as a whole.
        let need = match self.src.inst(old).op {
            Op::Add | Op::Sub | Op::And | Op::Or | Op::Xor => FAR,
            _ => self.matcher.depth() as u8,
        };

        self.level(old) >= need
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
    pub(crate) fn emit(&mut self, inst: Inst, depth: u32) -> Val {
        self.emit_unless(false, inst, depth)
    }

    /// Does what [`emit`](Self::emit) does, but tries no rules if the value is calm.
    pub(crate) fn emit_unless(&mut self, is_calm: bool, mut inst: Inst, depth: u32) -> Val {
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

        self.infer_flags(&mut inst);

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

        if is_calm {
            self.calm[v.idx()] = true;
        } else if pure && depth < DEPTH && self.fuel > 0 {
            self.fuel -= 1;

            if let Some(new) = self.rewrite(v, depth) {
                return new;
            }
        }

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
            uses: &self.uses,
        };

        let found = self.matcher.find(&view, v);

        if let Found::Rule(found) = &found {
            self.stats.rules[found.id] += 1;

            return self.build(found, v, depth);
        }

        self.blocked = matches!(found, Found::Costly);

        let new = match self.dst.inst(v).op {
            Op::Add | Op::Sub => sum::combine(self, v, depth),
            Op::And | Op::Or | Op::Xor => logic::minimize(self, v, depth),
            _ => None,
        };

        if new.is_none() {
            self.calm[v.idx()] = !self.blocked;
        }

        new
    }

    /// Emits the result of a rule for the value `v`.
    fn build(&mut self, found: &Match<'_, Op, Val>, v: Val, depth: u32) -> Option<Val> {
        let root = self.dst.ty(v);
        let mut steps = [Val::NONE; STEPS];

        // Relaxed arithmetic stays as relaxed as the strictest operation was, and
        // integers do not wrap if nothing did.
        let mut relaxed = Flags::FAST;
        let mut kept = Flags::NSW | Flags::NUW;

        for &inner in [v].iter().chain(found.inner()) {
            let inst = self.dst.inst(inner);

            if is_relaxed(inst.op) {
                relaxed.0 &= inst.flags.0;
            } else if may_wrap(inst.op) {
                kept.0 &= inst.flags.0;
            }
        }

        for (k, call) in found.to.calls.iter().enumerate() {
            let mut args = [Val::NONE; 3];

            for (slot, &src) in args.iter_mut().zip(call.args()) {
                *slot = self.source(src, call.arg, found, &steps)?;
            }

            let flags = if is_relaxed(call.op) {
                relaxed
            } else {
                Flags(call.flags | call.keep & kept.0)
            };

            let ty = root.with(self.elem(call.ty, found));
            let inst = Inst::new(call.op, ty, &args[..call.args().len()]).with_flags(flags);
            let new = self.emit(inst, depth + 1);

            self.uses[new.idx()] += 1;
            steps[k] = new;
        }

        self.source(found.to.root, Type::Of(0), found, &steps)
    }

    /// Returns a type in the result of a rule.
    fn elem(&self, ty: Type, found: &Match<'_, Op, Val>) -> Scalar {
        match ty {
            Type::Of(k) => self.dst.ty(found.vars()[k as usize]).elem(),
            Type::Truth => Scalar::BOOL,
            Type::Is(code) => Scalar::from_code(code),
        }
    }

    /// Returns the value of an operand in the result of a rule.
    fn source(
        &mut self,
        src: Src,
        ty: Type,
        found: &Match<'_, Op, Val>,
        steps: &[Val],
    ) -> Option<Val> {
        let elem = self.elem(ty, found);

        let bits = match src {
            Src::Var(k) => return Some(found.vars()[k as usize]),
            Src::Step(k) => return Some(steps[k as usize]),
            Src::Lit(lit) => literal(lit, elem)?,
            Src::Bits(k) => u64::from(self.elem(Type::Of(k), found).bits()),
        };
        let ty = self.dst.ty(found.vars()[0]).with(elem);

        Some(self.constant(ty, bits))
    }

    /// Adds the flags that facts prove.
    fn infer_flags(&self, inst: &mut Inst) {
        let args = self.dst.inst_args(inst);
        let fact = |k: usize| &self.facts[args[k].idx()];

        let proven = match inst.op {
            Op::Add | Op::Sub | Op::Mul => no_wrap(inst.op, fact(0), fact(1)),

            Op::Or => {
                let shared = !fact(0).zero & !fact(1).zero & inst.ty.elem().mask();

                flag(shared == 0, Flags::DISJOINT)
            }

            // The largest distance moves the largest number the farthest.
            Op::Shl if fact(1).max < 64 => {
                let (max, mask) = (fact(0).max, inst.ty.elem().mask());
                let by = fact(1).max;

                flag(max <= mask >> by, Flags::NUW) | flag(max <= mask >> 1 >> by, Flags::NSW)
            }

            _ => return,
        };

        inst.flags = inst.flags | proven;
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

/// Returns whether an operation can promise not to wrap.
fn may_wrap(op: Op) -> bool {
    matches!(op, Op::Add | Op::Sub | Op::Mul | Op::Shl)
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
