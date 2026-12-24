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
//! `benches/find.rs` compares this with a trie, and with trying every rule.

use std::collections::VecDeque;

use crate::{Expr, Guard, Kind, Lit, Plan, Rel, Rule, Sort, Src};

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

    /// The condition holds.
    Holds(Plan<O>),
}

/// A question with its answer for each path.
#[derive(Clone, Debug)]
struct Question<O> {
    test: Test<O>,

    /// The paths that do not ask it.
    others: Vec<u64>,
}

/// The operation in a slot, as a question.
#[derive(Clone, Debug)]
struct Switch {
    slot: u8,

    /// The first slot of the operands, or [`NONE`].
    base: u8,

    /// The kind of each operation. Kind 0 has those that no pattern names here.
    kinds: Vec<u8>,

    /// The paths that go on for each kind.
    rows: Vec<Vec<u64>>,
}

/// A step of a path, with the number of what it asks. The operation of a constant
/// comes before its value.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Ask {
    Switch(u16),
    Test(u16),
}

/// One order of the operands of a pattern.
#[derive(Clone, Debug)]
struct Path {
    rule: u32,
    asks: Vec<Ask>,

    /// The slot of each variable.
    vars: [u8; MAX_VARS],

    /// The slots of the operations below the root, of which `inner_len` count.
    inner: [u8; MAX_VARS],
    inner_len: u8,
}

/// The rules for one operation.
#[derive(Clone, Debug)]
struct Table<O> {
    /// The bits of all paths.
    all: Vec<u64>,

    /// The switches on the operands of the root. Every search starts with them.
    first: Vec<u16>,

    switches: Vec<Switch>,
    questions: Vec<Question<O>>,
    paths: Vec<Path>,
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
    tables: Vec<Table<O>>,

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

        Self {
            entries,
            tables: drafts.into_iter().map(Draft::finish::<H>).collect(),
            depth,
        }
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
            for (k, path) in t.paths.iter().enumerate() {
                let rule = path.rule as usize;

                let first = (0..k).find(|&p| {
                    let p_rule = t.paths[p].rule as usize;
                    let cheap = self.entries[p_rule].cost <= self.entries[rule].cost;

                    p_rule != rule && cheap && t.covers(p, k)
                });

                match first {
                    Some(p) => over[rule] = Some(t.paths[p].rule as usize),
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

    /// Returns the first rule that applies to `v` and whose result costs no more than
    /// what it replaces.
    pub fn find<H: Host<Op = O>>(&self, host: &H, v: H::Val) -> Found<'_, O, H::Val> {
        let table = &self.tables[H::index(host.op(v))];

        if table.paths.is_empty() {
            return Found::Nothing;
        }

        let search = Search {
            table,
            host,
            slots: [v; MAX_SLOTS],
            asked: [0; MEMO / 64],
            holds: [0; MEMO / 64],
        };

        search.run(&self.entries)
    }
}

impl<O> Table<O> {
    /// Returns whether path `p` goes on wherever path `q` does.
    fn covers(&self, p: usize, q: usize) -> bool {
        let has = |mask: &[u64], k: usize| mask[k / 64] >> (k % 64) & 1 == 1;
        let rows = self.switches.iter().flat_map(|s| &s.rows);
        let mut masks = rows.chain(self.questions.iter().map(|q| &q.others));

        masks.all(|m| has(m, p) || !has(m, q))
    }
}

/// A search for one value.
struct Search<'a, H: Host> {
    table: &'a Table<H::Op>,
    host: &'a H,

    slots: [H::Val; MAX_SLOTS],

    /// The questions that were asked, and those with a positive answer.
    asked: [u64; MEMO / 64],
    holds: [u64; MEMO / 64],
}

impl<'a, H: Host> Search<'a, H> {
    fn run<'m>(mut self, entries: &'m [Entry<H::Op>]) -> Found<'m, H::Op, H::Val> {
        let table = self.table;
        self.open(0, 1);

        // The operands of the root decide first, for all paths at once.
        let mut rows: [&[u64]; 3] = [&table.all; 3];

        for (row, &s) in rows.iter_mut().zip(&table.first) {
            *row = self.row(s);
        }

        let mut costly = false;

        for (w, paths) in table.paths.chunks(64).enumerate() {
            let mut left = rows[0][w] & rows[1][w] & rows[2][w];

            while left != 0 {
                let path = &paths[left.trailing_zeros() as usize];
                let bit = left & left.wrapping_neg();

                let out = path.asks.iter().find_map(|ask| {
                    let mask = match *ask {
                        Ask::Switch(s) => self.row(s)[w],
                        Ask::Test(t) if self.holds(t) => return None,
                        Ask::Test(t) => table.questions[t as usize].others[w],
                    };
                    left &= mask;

                    (left & bit == 0).then_some(())
                });

                if out.is_some() {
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

    /// Puts the operands of the value in a slot into their own slots.
    #[inline]
    fn open(&mut self, slot: u8, base: u8) {
        let args = self.host.args(self.slots[slot as usize]);

        self.slots[base as usize..][..args.len()].copy_from_slice(args);
    }

    /// Returns the paths that go on for the operation in the slot of a switch.
    #[inline]
    fn row(&mut self, s: u16) -> &'a [u64] {
        let switch = &self.table.switches[s as usize];
        let op = self.host.op(self.slots[switch.slot as usize]);
        let kind = switch.kinds[H::index(op)] as usize;

        if kind != 0 && switch.base != NONE {
            self.open(switch.slot, switch.base);
        }

        &switch.rows[kind]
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

        let answer = self.answer(&self.table.questions[t as usize].test);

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
            Test::Holds(ref plan) => self.host.prove(plan, &self.slots),
        }
    }

    /// Returns a rule whose path has no open questions.
    fn found<'m>(&self, path: &Path, entry: &'m Entry<H::Op>) -> Match<'m, H::Op, H::Val> {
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

/// A table under construction.
struct Draft<O> {
    /// The operations that paths need in slots: path, slot and operation.
    ops: Vec<(usize, u8, usize)>,

    /// The first slot of the operands of a slot.
    bases: Vec<(u8, u8)>,

    /// How deep each slot is below the root.
    levels: Vec<u8>,

    tests: Vec<Test<O>>,

    /// Paths, whose tests are not sorted yet.
    paths: Vec<Path>,
}

impl<O> Default for Draft<O> {
    fn default() -> Self {
        Self {
            ops: Vec::new(),
            bases: vec![(0, 1)],
            levels: vec![0, 1, 1, 1],
            tests: Vec::new(),
            paths: Vec::new(),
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

        let first = self.paths.len();

        for tree in orders::<H>(&rule.from, rule.from.root) {
            self.add_path::<H>(rule, id, &tree, first);
        }
    }

    /// Adds a path, unless one from `first` on asks the same.
    fn add_path<H: Host<Op = O>>(
        &mut self,
        rule: &'static Rule<O>,
        id: u32,
        tree: &Tree,
        first: usize,
    ) {
        let mut ops: Vec<(u8, usize)> = Vec::new();
        let mut asks = Vec::new();
        let mut vars = [NONE; MAX_VARS];

        // The slot of each step of the pattern.
        let mut at = [NONE; MAX_VARS];
        let mut queue = VecDeque::from([(tree, 0u8)]);

        while let Some((tree, slot)) = queue.pop_front() {
            match *tree {
                // An equal part of the pattern is the same value.
                Tree::Node(k, _) if at[k as usize] != NONE => {
                    asks.push(self.test(Test::Same(at[k as usize], slot)));
                }

                Tree::Node(k, ref args) => {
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
                    queue.extend(args.iter().zip(base..));
                }

                Tree::Leaf(Src::Lit(lit)) => {
                    ops.push((slot, H::index(H::CONST)));
                    asks.push(self.test(Test::Lit(slot, lit)));

                    if slot > 3 {
                        asks.push(Ask::Switch(slot.into()));
                    }
                }

                Tree::Leaf(Src::Var(v)) => {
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

                Tree::Leaf(_) => panic!("{}: a width is no pattern", rule.name),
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
        let same = |p: usize| {
            let theirs = self.ops.iter().filter(|o| o.0 == p).map(|o| (o.1, o.2));

            self.paths[p].asks == asks && theirs.eq(ops.iter().copied())
        };

        if (first..self.paths.len()).any(same) {
            return;
        }

        let path = self.paths.len();
        self.ops
            .extend(ops.iter().map(|&(slot, op)| (path, slot, op)));

        let mut inner = [0; MAX_VARS];
        let below = at.iter().filter(|&&s| s != NONE && s != 0);
        let inner_len = inner.iter_mut().zip(below).map(|(i, s)| *i = *s).count() as u8;

        self.paths.push(Path {
            rule: id,
            asks,
            vars: vars.map(|s| if s == NONE { 0 } else { s }),
            inner,
            inner_len,
        });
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
        let known = self.tests.iter().position(|t| *t == test);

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
                Test::Width(..) => (1, 0, 0),
                Test::Holds(p) => (if p.is_const { 2 } else { 3 }, p.calls.len() as u8, 0),
            }
        };

        asks.sort_by_key(|a| (price(a), *a));
        asks.dedup();
    }

    /// Returns the table.
    fn finish<H: Host<Op = O>>(mut self) -> Table<O> {
        let count = self.paths.len();
        let words = count.div_ceil(64);

        let mask = |has: &dyn Fn(usize) -> bool| {
            let mut out = vec![0; words];

            for p in (0..count).filter(|&p| has(p)) {
                out[p / 64] |= 1 << (p % 64);
            }

            out
        };

        // Levels of slots grow with their numbers, so parents open before children.
        let mut slots: Vec<u8> = self.ops.iter().map(|o| o.1).collect();
        slots.sort_unstable();
        slots.dedup();

        let mut switches = Vec::with_capacity(slots.len());

        for &slot in &slots {
            let here: Vec<_> = self.ops.iter().filter(|o| o.1 == slot).collect();
            let mut kinds = vec![0; H::OPS];
            let mut wild = vec![true; count];

            for o in &here {
                wild[o.0] = false;
            }

            let mut rows = vec![mask(&|p| wild[p])];

            for o in &here {
                if kinds[o.2] == 0 {
                    kinds[o.2] = rows.len() as u8;
                    rows.push(rows[0].clone());
                }

                rows[kinds[o.2] as usize][o.0 / 64] |= 1 << (o.0 % 64);
            }

            let base = self.bases.iter().find(|(s, _)| *s == slot);

            switches.push(Switch {
                slot,
                base: base.map_or(NONE, |b| b.1),
                kinds,
                rows,
            });
        }

        // Until here, a path names a switch by its slot.
        for ask in self.paths.iter_mut().flat_map(|p| &mut p.asks) {
            if let Ask::Switch(s) = ask {
                let at = slots.binary_search(&(*s as u8));
                *s = at.expect("every slot has a switch") as u16;
            }
        }

        let questions = self
            .tests
            .into_iter()
            .enumerate()
            .map(|(t, test)| Question {
                others: mask(&|p| !self.paths[p].asks.contains(&Ask::Test(t as u16))),
                test,
            });

        Table {
            all: mask(&|_| true),
            first: (0..slots.iter().filter(|s| **s <= 3).count() as u16).collect(),
            switches,
            questions: questions.collect(),
            paths: self.paths,
        }
    }
}

/// A pattern whose operands can change places.
#[derive(Clone, PartialEq)]
enum Tree {
    Leaf(Src),
    Node(u8, Vec<Tree>),
}

/// Returns a part of a pattern with the operands of commutative operations in every
/// order.
fn orders<H: Host>(expr: &Expr<H::Op>, src: Src) -> Vec<Tree> {
    let Src::Step(k) = src else {
        return vec![Tree::Leaf(src)];
    };

    let step = &expr.steps[k as usize];

    // Every way to choose one order for each operand.
    let mut lists: Vec<Vec<Tree>> = vec![Vec::new()];

    for &a in step.args {
        let choices = orders::<H>(expr, a);
        let longer = lists.iter().flat_map(|list| {
            choices.iter().map(move |choice| {
                let mut list = list.clone();
                list.push(choice.clone());

                list
            })
        });

        lists = longer.collect();
    }

    if H::commutes(step.op) {
        for k in 0..lists.len() {
            let mut swapped = lists[k].clone();
            swapped.swap(0, 1);

            if !lists.contains(&swapped) {
                lists.push(swapped);
            }
        }
    }

    lists.into_iter().map(|l| Tree::Node(k, l)).collect()
}
