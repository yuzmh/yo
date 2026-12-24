//! The matcher.
//!
//! All rules for one operation form a table. Each order of the operands of a pattern
//! is a path, and a path has a bit in every mask of its table. A value starts with
//! the bits of all paths, and every question about it clears those that its answer
//! rules out:
//!
//! - The operation of an operand clears all paths that need another one there. This
//!   comes first, and leaves few paths of many.
//! - The first path that is left asks its own questions, the cheap ones first. When
//!   one fails, all paths that ask the same one go with it.
//!
//! The first path without open questions wins, as the bits are in the order of the
//! rules. So a search never asks twice, and ends at the first answer.
//!
//! Questions are about slots. Slot 0 is the matched value, and the operands of the
//! value in a slot always have the same slots, whatever path looks at them. This is
//! what makes questions of different rules comparable.
//!
//! `benches/find.rs` compares this with trying every rule.

use crate::{Guard, Kind, Lit, Plan, Rel, Rule, Sort, Src};

/// The most variables of a rule, including `root`, and the most operations.
const MAX_VARS: usize = 8;

/// The most values that the patterns for one operation look at.
const MAX_SLOTS: usize = 48;

/// The most questions of a table whose answers are kept. Others may be asked again.
const MEMO: usize = 256;

/// A slot whose operands have no slots.
const NONE: u8 = u8::MAX;

/// A program that rules can match, and its language.
pub trait Host {
    /// Operations.
    type Op: Copy + Eq + 'static;
    /// Names of values.
    type Val: Copy + Eq;

    /// The number of operations.
    const OPS: usize;

    /// The operation of constants.
    const CONST: Self::Op;

    /// Returns the number of an operation, below [`OPS`](Self::OPS).
    fn index(op: Self::Op) -> usize;

    /// Returns whether the first two operands may be exchanged.
    fn commutes(op: Self::Op) -> bool;

    /// Returns how an operation is typed.
    fn sort(op: Self::Op) -> Sort;

    /// Returns what an operation costs.
    fn cost(op: Self::Op) -> u32;

    /// Returns the operation that gives a value.
    fn op(&self, v: Self::Val) -> Self::Op;

    /// Returns the flags of the operation.
    fn flags(&self, v: Self::Val) -> u8;

    /// Returns the operands.
    fn args(&self, v: Self::Val) -> &[Self::Val];

    /// Returns whether a value is the given constant.
    fn is_lit(&self, v: Self::Val, lit: Lit) -> bool;

    /// Returns the number that stands for the type of a value.
    fn ty(&self, v: Self::Val) -> u8;

    /// Returns the width of a value.
    fn bits(&self, v: Self::Val) -> u32;

    /// Returns whether a value has several users, so that it stays when one of them
    /// is replaced.
    fn is_shared(&self, v: Self::Val) -> bool;

    /// Returns whether the condition is certainly true for these variables.
    fn prove(&self, plan: &Plan<Self::Op>, vars: &[Self::Val]) -> bool;
}

/// A width, or a number to compare it with.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Size {
    Bits(u8),
    Num(u32),
}

/// A question about the values in slots, in the order of its price.
#[derive(Clone, PartialEq, Debug)]
enum Test<O> {
    /// Has all of these flags.
    Flags(u8, u8),

    /// Is this constant.
    Lit(u8, Lit),

    /// Is the value in the other slot.
    Same(u8, u8),

    /// The widths are related.
    Width(Size, Rel, Size),

    /// Has the type with this number.
    Is(u8, u8),

    /// The condition holds.
    Holds(Plan<O>),
}

/// A question.
#[derive(Clone, Debug)]
struct Question<O> {
    test: Test<O>,

    /// The mask of the paths that do not ask it.
    others: u32,
}

/// The operation in a slot, as a question.
#[derive(Clone, Copy, Debug)]
struct Switch {
    slot: u8,

    /// The first slot of the operands, or [`NONE`].
    base: u8,

    /// Where the kind of each operation starts in [`Matcher::kinds`]. Kind 0 has those
    /// that no pattern names here.
    kinds: u32,

    /// The masks of the paths that go on, one for each kind.
    rows: u32,
}

/// A step of a path, with the number of what it asks in its table. The operation of a
/// constant comes before its value.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Ask {
    Switch(u16),
    Test(u16),
}

/// One order of the operands of a pattern.
#[derive(Clone, Copy, Debug)]
struct Path {
    rule: u32,

    /// Its part of [`Matcher::asks`].
    asks: u32,
    asks_len: u8,

    /// The slot of each variable.
    vars: [u8; MAX_VARS],

    /// The slots of the operations below the root, of which `inner_len` count.
    inner: [u8; MAX_VARS],
    inner_len: u8,
}

/// The rules for one operation: where its parts start in the lists of the matcher.
#[derive(Clone, Copy, Debug)]
struct Table {
    paths: u32,
    paths_len: u32,

    switches: u32,

    /// How many switches are on the operands of the root. Every search starts with
    /// them.
    first: u32,

    questions: u32,

    /// The mask of all paths.
    all: u32,
}

impl Table {
    /// Returns the number of words of a mask.
    fn words(&self) -> usize {
        self.paths_len.div_ceil(64) as usize
    }
}

/// A compiled rule.
#[derive(Clone, Debug)]
struct Entry<O: 'static> {
    rule: &'static Rule<O>,
    to: Plan<O>,

    /// The cost of the result, where only constants of the pattern fold.
    cost: u32,
}

/// Many rules, compiled to be matched together.
#[derive(Clone, Debug)]
pub struct Matcher<O: 'static> {
    entries: Vec<Entry<O>>,

    /// A table for each operation.
    tables: Vec<Table>,

    // What the tables consist of. One list for all keeps a search in few cache lines.
    paths: Vec<Path>,
    asks: Vec<Ask>,
    switches: Vec<Switch>,
    kinds: Vec<u8>,
    questions: Vec<Question<O>>,
    masks: Vec<u64>,

    /// How many levels of operands the patterns look at.
    depth: u32,
}

/// The answer of a search.
#[derive(Clone, Debug)]
pub enum Found<'m, O: 'static, V> {
    /// A rule applies.
    Rule(Match<'m, O, V>),

    /// Rules match, but the result would cost more, as other users need parts of
    /// what they replace.
    Costly,

    /// No rule matches.
    Nothing,
}

/// A rule that applies.
#[derive(Clone, Debug)]
pub struct Match<'m, O: 'static, V> {
    /// The number of the rule in the order of the catalogs.
    pub id: usize,

    /// The rule.
    pub rule: &'static Rule<O>,

    /// What replaces the value.
    pub to: &'m Plan<O>,

    vars: [V; MAX_VARS],
    len: u8,

    inner: [V; MAX_VARS],
    inner_len: u8,
}

impl<O, V> Match<'_, O, V> {
    /// Returns the values of the variables. The first is the matched value.
    pub fn vars(&self) -> &[V] {
        &self.vars[..self.len as usize]
    }

    /// Returns the operations of the pattern below the matched value.
    pub fn inner(&self) -> &[V] {
        &self.inner[..self.inner_len as usize]
    }
}

impl<O: Copy + Eq + 'static> Matcher<O> {
    /// Compiles rules. If several apply, the first one wins.
    ///
    /// # Panics
    ///
    /// If a rule is too large, or the type of a part of it is unknown.
    pub fn new<H: Host<Op = O>>(rules: impl IntoIterator<Item = &'static Rule<O>>) -> Self {
        let mut drafts: Vec<Draft<O>> = (0..H::OPS).map(|_| Draft::default()).collect();
        let mut entries = Vec::new();
        let mut depth = 0;

        for rule in rules {
            let Some(to) = Plan::new::<H>(&rule.to, true) else {
                panic!("{}: a type is unknown", rule.name);
            };

            let Src::Step(root) = rule.from.root else {
                panic!("{}: the pattern is no operation", rule.name);
            };

            let draft = &mut drafts[H::index(rule.from.steps[root as usize].op)];
            draft.add::<H>(rule, entries.len() as u32);
            depth = depth.max(u32::from(*draft.levels.last().expect("slots of the root")));

            let is_const = |v: u8| rule.vars[v as usize].kind == Kind::Const;
            let paid = (0..to.calls.len()).filter(|&k| !folds(&to, k, &is_const));

            entries.push(Entry {
                rule,
                cost: paid.map(|k| H::cost(to.calls[k].op)).sum(),
                to,
            });
        }

        let mut out = Self {
            entries,
            tables: Vec::with_capacity(H::OPS),
            paths: Vec::new(),
            asks: Vec::new(),
            switches: Vec::new(),
            kinds: Vec::new(),
            questions: Vec::new(),
            masks: Vec::new(),
            depth,
        };

        for draft in drafts {
            out.add::<H>(draft);
        }

        out
    }

    /// Adds the table of an operation.
    fn add<H: Host<Op = O>>(&mut self, draft: Draft<O>) {
        let words = draft.routes.len().div_ceil(64);

        let mut table = Table {
            paths: self.paths.len() as u32,
            paths_len: draft.routes.len() as u32,
            switches: self.switches.len() as u32,
            first: 0,
            questions: self.questions.len() as u32,
            all: self.masks.len() as u32,
        };

        // Bits after the last path stay empty.
        let all = (0..words).map(|w| match draft.routes.len() - w * 64 {
            n if n < 64 => (1 << n) - 1,
            _ => u64::MAX,
        });
        self.masks.extend(all);

        let mut slots = Vec::new();

        // Levels of slots grow with their numbers, so parents open before children.
        let mut ops: Vec<(u8, usize, usize)> = Vec::new();

        for (p, route) in draft.routes.iter().enumerate() {
            ops.extend(route.ops.iter().map(|&(slot, op)| (slot, op, p)));
        }

        ops.sort_unstable();

        for here in ops.chunk_by(|a, b| a.0 == b.0) {
            let slot = here[0].0;
            let base = draft.bases.iter().find(|(s, _)| *s == slot);
            let (kinds, rows) = (self.kinds.len(), self.masks.len());

            self.switches.push(Switch {
                slot,
                base: base.map_or(NONE, |b| b.1),
                kinds: kinds as u32,
                rows: rows as u32,
            });
            slots.push(slot);

            self.kinds.resize(kinds + H::OPS, 0);
            self.copy_mask(table.all, words);

            // Kind 0 keeps the paths that take any operation, which are in the masks of
            // the others too.
            for &(_, _, p) in here {
                self.masks[rows + p / 64] &= !(1 << (p % 64));
            }

            for (same, kind) in here.chunk_by(|a, b| a.1 == b.1).zip(1..) {
                self.kinds[kinds + same[0].1] = kind;

                let row = self.masks.len();
                self.copy_mask(rows as u32, words);

                for &(_, _, p) in same {
                    self.masks[row + p / 64] |= 1 << (p % 64);
                }
            }
        }

        table.first = slots.iter().filter(|s| **s <= 3).count() as u32;

        let others = self.masks.len();

        for (t, test) in draft.tests.into_iter().enumerate() {
            self.copy_mask(table.all, words);
            self.questions.push(Question {
                test,
                others: (others + t * words) as u32,
            });
        }

        for (p, Route { path, asks, .. }) in draft.routes.into_iter().enumerate() {
            let start = self.asks.len();

            for ask in &asks {
                self.asks.push(match *ask {
                    Ask::Test(t) => {
                        self.masks[others + t as usize * words + p / 64] &= !(1 << (p % 64));
                        *ask
                    }

                    // Until here, a path names a switch by its slot.
                    Ask::Switch(s) => {
                        let at = slots.binary_search(&(s as u8));
                        Ask::Switch(at.expect("every slot has a switch") as u16)
                    }
                });
            }

            self.paths.push(Path {
                asks: start as u32,
                asks_len: asks.len() as u8,
                ..path
            });
        }

        self.tables.push(table);
    }

    /// Appends a copy of a mask.
    fn copy_mask(&mut self, from: u32, words: usize) {
        let from = from as usize;

        self.masks.extend_from_within(from..from + words);
    }

    /// Returns a mask.
    #[inline]
    fn mask(&self, at: u32, words: usize) -> &[u64] {
        &self.masks[at as usize..][..words]
    }

    /// Returns the paths of a table.
    #[inline]
    fn paths(&self, t: &Table) -> &[Path] {
        &self.paths[t.paths as usize..][..t.paths_len as usize]
    }

    /// Lets rules apply whatever their results cost.
    pub fn at_any_cost(mut self) -> Self {
        self.entries.iter_mut().for_each(|e| e.cost = 0);

        self
    }

    /// Returns the number of rules.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether there is no rule.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns how many levels of operands below a value the rules look at.
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Returns rules that never apply, each with an earlier one that applies wherever
    /// it does.
    pub fn shadowed(&self) -> Vec<(&'static Rule<O>, &'static Rule<O>)> {
        let mut over = vec![None; self.entries.len()];
        let mut free = vec![false; self.entries.len()];

        for t in &self.tables {
            let paths = self.paths(t);

            for (k, path) in paths.iter().enumerate() {
                let rule = path.rule as usize;

                let first = (0..k).find(|&p| {
                    let earlier = paths[p].rule as usize;
                    let cheap = self.entries[earlier].cost <= self.entries[rule].cost;

                    earlier != rule && cheap && self.covers(t, p, k)
                });

                match first {
                    Some(p) => over[rule] = Some(paths[p].rule as usize),
                    None => free[rule] = true,
                }
            }
        }

        // A rule is dead only if every order of its operands is.
        (over.iter().enumerate())
            .filter(|(k, _)| !free[*k])
            .filter_map(|(k, p)| Some((self.entries[k].rule, self.entries[(*p)?].rule)))
            .collect()
    }

    /// Returns whether path `p` of a table goes on wherever path `q` does.
    fn covers(&self, t: &Table, p: usize, q: usize) -> bool {
        // All masks from the start of the table to that of the next one.
        let next = self.tables.iter().find(|n| n.all > t.all);
        let end = next.map_or(self.masks.len(), |n| n.all as usize);
        let has = |mask: &[u64], k: usize| mask[k / 64] >> (k % 64) & 1 == 1;

        let mut masks = self.masks[t.all as usize..end].chunks(t.words());

        masks.all(|m| has(m, p) || !has(m, q))
    }

    /// Returns the first rule that applies to `v` and whose result costs no more than
    /// what it replaces.
    pub fn find<H: Host<Op = O>>(&self, host: &H, v: H::Val) -> Found<'_, O, H::Val> {
        let table = &self.tables[H::index(host.op(v))];

        if table.paths_len == 0 {
            return Found::Nothing;
        }

        let search = Search {
            matcher: self,
            table,
            host,
            slots: [v; MAX_SLOTS],
            asked: [0; MEMO / 64],
            holds: [0; MEMO / 64],
        };

        search.run()
    }
}

/// A search for one value.
struct Search<'m, 'h, H: Host> {
    matcher: &'m Matcher<H::Op>,
    table: &'m Table,
    host: &'h H,

    slots: [H::Val; MAX_SLOTS],

    /// The questions that were asked, and those with a positive answer.
    asked: [u64; MEMO / 64],
    holds: [u64; MEMO / 64],
}

impl<'m, H: Host> Search<'m, '_, H> {
    fn run(mut self) -> Found<'m, H::Op, H::Val> {
        let Matcher { asks, entries, .. } = self.matcher;
        let words = self.table.words();
        self.open(0, 1);

        // The operands of the root decide first, for all paths at once.
        let mut rows = [self.matcher.mask(self.table.all, words); 3];

        for (row, s) in rows.iter_mut().zip(0..self.table.first) {
            *row = self.row(s as u16);
        }

        let mut costly = false;

        for (w, paths) in self.matcher.paths(self.table).chunks(64).enumerate() {
            let mut left = rows[0][w] & rows[1][w] & rows[2][w];

            while left != 0 {
                let path = &paths[left.trailing_zeros() as usize];
                let bit = left & left.wrapping_neg();
                let asks = &asks[path.asks as usize..][..path.asks_len as usize];

                let fails = asks.iter().any(|ask| {
                    left &= match *ask {
                        Ask::Switch(s) => self.row(s)[w],
                        Ask::Test(t) if self.holds(t) => return false,
                        Ask::Test(t) => self.matcher.mask(self.question(t).others, words)[w],
                    };

                    left & bit == 0
                });

                if fails {
                    continue;
                }

                let entry = &entries[path.rule as usize];
                let found = self.found(path, entry);

                if self.pays(entry, &found) {
                    return Found::Rule(found);
                }

                costly = true;
                left ^= bit;
            }
        }

        if costly {
            Found::Costly
        } else {
            Found::Nothing
        }
    }

    #[inline]
    fn question(&self, t: u16) -> &'m Question<H::Op> {
        &self.matcher.questions[self.table.questions as usize + t as usize]
    }

    /// Puts the operands of the value in a slot into their own slots.
    #[inline]
    fn open(&mut self, slot: u8, base: u8) {
        let args = self.host.args(self.slots[slot as usize]);

        self.slots[base as usize..][..args.len()].copy_from_slice(args);
    }

    /// Returns the paths that go on for the operation in the slot of a switch.
    #[inline]
    fn row(&mut self, s: u16) -> &'m [u64] {
        let m = self.matcher;
        let switch = m.switches[self.table.switches as usize + s as usize];
        let op = self.host.op(self.slots[switch.slot as usize]);
        let kind = m.kinds[switch.kinds as usize + H::index(op)];

        if kind != 0 && switch.base != NONE {
            self.open(switch.slot, switch.base);
        }

        let words = self.table.words();

        m.mask(switch.rows + u32::from(kind) * words as u32, words)
    }

    /// Answers a question, or remembers the answer.
    #[inline]
    fn holds(&mut self, t: u16) -> bool {
        let (word, bit) = (t as usize / 64, 1 << (t % 64));

        if let Some(asked) = self.asked.get_mut(word) {
            if *asked & bit != 0 {
                return self.holds[word] & bit != 0;
            }

            *asked |= bit;
        }

        let answer = self.answer(&self.question(t).test);

        if answer && let Some(holds) = self.holds.get_mut(word) {
            *holds |= bit;
        }

        answer
    }

    fn answer(&self, test: &Test<H::Op>) -> bool {
        let slot = |k: u8| self.slots[k as usize];
        let size = |s: Size| match s {
            Size::Bits(k) => self.host.bits(slot(k)),
            Size::Num(n) => n,
        };

        match *test {
            Test::Flags(k, flags) => self.host.flags(slot(k)) & flags == flags,
            Test::Lit(k, lit) => self.host.is_lit(slot(k), lit),
            Test::Same(a, b) => slot(a) == slot(b),
            Test::Width(a, rel, b) => rel.holds(size(a), size(b)),
            Test::Is(k, ty) => self.host.ty(slot(k)) == ty,
            Test::Holds(ref plan) => self.host.prove(plan, &self.slots),
        }
    }

    /// Returns a rule whose path has no open questions.
    fn found(&self, path: &Path, entry: &'m Entry<H::Op>) -> Match<'m, H::Op, H::Val> {
        Match {
            id: path.rule as usize,
            rule: entry.rule,
            to: &entry.to,
            vars: path.vars.map(|s| self.slots[s as usize]),
            len: entry.rule.vars.len() as u8,
            inner: path.inner.map(|s| self.slots[s as usize]),
            inner_len: path.inner_len,
        }
    }

    /// Returns whether the result costs no more than what it replaces.
    fn pays(&self, entry: &Entry<H::Op>, found: &Match<'_, H::Op, H::Val>) -> bool {
        let cost = |v: H::Val| H::cost(self.host.op(v));
        let mut old = cost(self.slots[0]);

        if entry.cost <= old {
            return true;
        }

        let gone = found.inner().iter().filter(|v| !self.host.is_shared(**v));
        old += gone.map(|&v| cost(v)).sum::<u32>();

        if entry.cost <= old {
            return true;
        }

        // A variable that is a constant makes more of the result fold.
        let is_const = |v: u8| self.host.op(found.vars[v as usize]) == H::CONST;
        let calls = &entry.to.calls;
        let paid = (0..calls.len()).filter(|&k| !folds(&entry.to, k, &is_const));

        paid.map(|k| H::cost(calls[k].op)).sum::<u32>() <= old
    }
}

/// Returns whether a step has only constant operands, so that it costs nothing.
fn folds<O>(plan: &Plan<O>, k: usize, is_const: &impl Fn(u8) -> bool) -> bool {
    plan.calls[k].args().iter().all(|a| match *a {
        Src::Lit(_) | Src::Bits(_) => true,
        Src::Step(s) => folds(plan, s as usize, is_const),
        Src::Var(v) => is_const(v),
    })
}

/// A path under construction.
struct Route {
    path: Path,

    /// What it asks, where a switch has the number of its slot.
    asks: Vec<Ask>,

    /// The slots that need an operation, with its number.
    ops: Vec<(u8, usize)>,
}

/// A table under construction.
struct Draft<O> {
    /// The first slot of the operands of a slot.
    bases: Vec<(u8, u8)>,

    /// How deep each slot is below the root.
    levels: Vec<u8>,

    tests: Vec<Test<O>>,

    routes: Vec<Route>,
}

impl<O> Default for Draft<O> {
    fn default() -> Self {
        Self {
            bases: vec![(0, 1)],
            levels: vec![0, 1, 1, 1],
            tests: Vec::new(),
            routes: Vec::new(),
        }
    }
}

impl<O: Copy + Eq + 'static> Draft<O> {
    /// Adds a path for every order of the operands of a rule.
    fn add<H: Host<Op = O>>(&mut self, rule: &'static Rule<O>, id: u32) {
        assert!(
            rule.vars.len() <= MAX_VARS,
            "{}: too many variables",
            rule.name
        );
        assert!(
            rule.from.steps.len() <= MAX_VARS,
            "{}: too many operations",
            rule.name
        );

        let first = self.routes.len();

        // Steps whose operands may change places. Each order is a set of them.
        let steps = rule.from.steps.iter().enumerate();
        let free = steps.filter(|(_, s)| H::commutes(s.op) && s.args[0] != s.args[1]);
        let free: u8 = free.map(|(k, _)| 1 << k).sum();
        let mut swapped = 0u8;

        loop {
            self.add_path::<H>(rule, id, swapped, first);

            // The next subset of the bits, which ends with the empty one.
            swapped = swapped.wrapping_sub(free) & free;

            if swapped == 0 {
                return;
            }
        }
    }

    /// Adds the path of a rule where the first two operands of the steps in the set
    /// `swapped` change places, unless a path from `first` on asks the same.
    fn add_path<H: Host<Op = O>>(
        &mut self,
        rule: &'static Rule<O>,
        id: u32,
        swapped: u8,
        first: usize,
    ) {
        let mut ops: Vec<(u8, usize)> = Vec::new();
        let mut asks = Vec::new();
        let mut vars = [NONE; MAX_VARS];

        // The slot of each step of the pattern.
        let mut at = [NONE; MAX_VARS];
        let mut queue = [(rule.from.root, 0u8); MAX_SLOTS];
        let (mut head, mut tail) = (0, 1);

        while head < tail {
            let (src, slot) = queue[head];
            head += 1;

            match src {
                // An equal part of the pattern is the same value.
                Src::Step(k) if at[k as usize] != NONE => {
                    asks.push(self.test(Test::Same(at[k as usize], slot)));
                }

                Src::Step(k) => {
                    let step = &rule.from.steps[k as usize];
                    at[k as usize] = slot;

                    if slot != 0 {
                        ops.push((slot, H::index(step.op)));
                    }

                    // The operands of the root need no question of their own.
                    if slot > 3 {
                        asks.push(Ask::Switch(slot.into()));
                    }

                    if step.flags != 0 {
                        asks.push(self.test(Test::Flags(slot, step.flags)));
                    }

                    let base = self.base(slot);
                    let flip = usize::from(swapped >> k & 1);

                    for (n, slot) in (0..step.args.len()).zip(base..) {
                        let n = if n < 2 { n ^ flip } else { n };
                        queue[tail] = (step.args[n], slot);
                        tail += 1;
                    }
                }

                Src::Lit(lit) => {
                    ops.push((slot, H::index(H::CONST)));
                    asks.push(self.test(Test::Lit(slot, lit)));

                    if slot > 3 {
                        asks.push(Ask::Switch(slot.into()));
                    }
                }

                Src::Var(v) => {
                    let var = &mut vars[v as usize];

                    if *var != NONE {
                        let test = Test::Same(*var, slot);
                        asks.push(self.test(test));
                        continue;
                    }

                    *var = slot;

                    if rule.vars[v as usize].kind == Kind::Const {
                        ops.push((slot, H::index(H::CONST)));

                        if slot > 3 {
                            asks.push(Ask::Switch(slot.into()));
                        }
                    }
                }

                Src::Bits(_) => panic!("{}: a width is no pattern", rule.name),
            }
        }

        // Names of operations stand for their slots too.
        for (slot, var) in vars.iter_mut().zip(rule.vars) {
            if let Kind::Step(k) = var.kind {
                *slot = at[k as usize];
            }
        }

        for g in rule.guards {
            let test = self.guard::<H>(rule, g, &vars);
            asks.push(self.test(test));
        }

        self.sort(&mut asks);
        ops.sort_unstable();

        // Where both orders ask the same, one is enough.
        let mut others = self.routes[first..].iter();

        if others.any(|r| r.asks == asks && r.ops == ops) {
            return;
        }

        let mut inner = [0; MAX_VARS];
        let below = at.iter().filter(|&&s| s != NONE && s != 0);
        let inner_len = inner.iter_mut().zip(below).map(|(i, s)| *i = *s).count() as u8;

        let path = Path {
            rule: id,
            asks: 0,
            asks_len: 0,
            vars: vars.map(|s| if s == NONE { 0 } else { s }),
            inner,
            inner_len,
        };

        self.routes.push(Route { path, asks, ops });
    }

    /// Returns the first slot of the operands of a slot.
    fn base(&mut self, slot: u8) -> u8 {
        if let Some(&(_, base)) = self.bases.iter().find(|(s, _)| *s == slot) {
            return base;
        }

        let base = self.levels.len();
        let level = self.levels[slot as usize] + 1;
        self.levels.extend([level; 3]);
        assert!(self.levels.len() <= MAX_SLOTS, "the patterns are too large");

        self.bases.push((slot, base as u8));

        base as u8
    }

    /// Returns the number of a test. Adds it if necessary.
    fn test(&mut self, test: Test<O>) -> Ask {
        let known = self.tests.iter().rposition(|t| *t == test);

        Ask::Test(known.unwrap_or_else(|| {
            self.tests.push(test);
            self.tests.len() - 1
        }) as u16)
    }

    /// Compiles a guard of a rule whose variables have the given slots.
    fn guard<H: Host<Op = O>>(
        &self,
        rule: &Rule<O>,
        guard: &Guard<O>,
        vars: &[u8; MAX_VARS],
    ) -> Test<O> {
        let size = |s: Src| match s {
            Src::Bits(v) => Size::Bits(vars[v as usize]),
            Src::Lit(Lit::Int(n)) => Size::Num(n as u32),
            _ => panic!("{}: no width", rule.name),
        };

        match *guard {
            Guard::Width(a, rel, b) => Test::Width(size(a), rel, size(b)),
            Guard::Is(v, ty) => Test::Is(vars[v as usize], ty),

            Guard::Holds(ref expr) => {
                let Some(mut plan) = Plan::new::<H>(expr, false) else {
                    panic!("{}: a type is unknown", rule.name);
                };

                let args = plan.calls.iter().flat_map(|c| c.args());
                plan.is_const = { args }.all(|a| match *a {
                    Src::Var(v) => rule.vars[v as usize].kind == Kind::Const,
                    _ => true,
                });
                plan.rename::<H>(|v| vars[v as usize]);

                Test::Holds(plan)
            }
        }
    }

    /// Sorts the questions of a path by their price.
    fn sort(&self, asks: &mut Vec<Ask>) {
        let price = |ask: &Ask| {
            let level = |s: u8| self.levels[s as usize];

            let test = match *ask {
                Ask::Switch(s) => return (0, level(s as u8), 0),
                Ask::Test(t) => &self.tests[t as usize],
            };

            // A slot is full once the switch one level above it has passed.
            match test {
                Test::Flags(s, _) | Test::Lit(s, _) => (0, level(*s), 1),
                Test::Same(a, b) => (0, level(*a).max(level(*b)), 2),
                Test::Width(..) | Test::Is(..) => (1, 0, 0),
                Test::Holds(p) => (if p.is_const { 2 } else { 3 }, p.calls.len() as u8, 0),
            }
        };

        asks.sort_by_key(|a| (price(a), *a));
        asks.dedup();
    }
}
