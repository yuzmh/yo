//! The decision trie.
//!
//! A pattern becomes a path of questions about numbered slots. Slot 0 holds the
//! matched value, and each operation puts its operands into the next free ones. The
//! paths of all rules form a trie, which the matcher searches in depth. A path ends
//! at the rules whose pattern it answers, and the rule that was declared first wins.

use std::{collections::VecDeque, fmt::Debug};

use crate::{Expr, Guard, Lit, Pat, Rel, Rule};

/// The most variables of a rule, including `root`, and the most operations.
const MAX_VARS: usize = 8;

/// The most values that a pattern looks at.
const MAX_SLOTS: usize = 24;

/// No child in [`Matcher::rows`].
const NONE: u32 = u32::MAX;

/// A program that rules can match.
pub trait Host {
    /// Operations.
    type Op: Copy + Eq + 'static;
    /// Names of values.
    type Val: Copy + Eq;

    /// The number of operations.
    const OPS: usize;

    /// Returns the number of an operation, below [`OPS`](Self::OPS).
    fn index(op: Self::Op) -> usize;

    /// Returns whether the first two operands may be exchanged.
    fn commutes(op: Self::Op) -> bool;

    /// Returns the operation that gives a value.
    fn op(&self, v: Self::Val) -> Self::Op;

    /// Returns the flags of the operation.
    fn flags(&self, v: Self::Val) -> u8;

    /// Returns the operands.
    fn args(&self, v: Self::Val) -> &[Self::Val];

    /// Returns whether a value is a constant.
    fn is_const(&self, v: Self::Val) -> bool;

    /// Returns whether a value is the given constant.
    fn is_lit(&self, v: Self::Val, lit: Lit) -> bool;

    /// Returns the width of a value.
    fn bits(&self, v: Self::Val) -> u32;

    /// Returns whether the expression is certainly true for these variables.
    fn prove(&self, expr: &Expr<Self::Op>, vars: &[Self::Val]) -> bool;
}

/// A question about the value in a slot.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Test {
    /// Has all of these flags.
    Flags(u8, u8),

    /// Is any constant.
    Const(u8),

    /// Is this constant.
    Lit(u8, Lit),

    /// Is the value in the other slot.
    Same(u8, u8),
}

/// A compiled guard.
#[derive(Clone, Debug)]
enum Check<O> {
    /// The expression is true.
    Holds(Expr<O>),

    /// The widths of two variables are related.
    Width(u8, Rel, u8),

    /// The width of a variable is related to a number.
    Fixed(u8, Rel, u32),
}

/// A compiled rule.
#[derive(Clone, Debug)]
struct Entry<O: 'static> {
    rule: &'static Rule<O>,
    to: Expr<O>,
    checks: Vec<Check<O>>,

    /// The number of variables, including `root`.
    vars: u8,
}

/// A point of the trie. Its lists hold what follows, in the order of the rules.
#[derive(Clone, Debug, Default)]
struct Node {
    /// Slots whose operation decides, with a row of children for each operation.
    ops: Vec<(u8, u32)>,

    /// Questions with the child for a positive answer.
    tests: Vec<(Test, u32)>,

    /// Rules that match here, with the slots of their variables.
    done: Vec<(u32, [u8; MAX_VARS])>,
}

/// Many rules, compiled to be matched together.
///
/// Patterns with a common prefix share its tests. A value is compared with
/// the prefixes that its operations lead to, and not with every rule.
#[derive(Clone, Debug)]
pub struct Matcher<O: 'static> {
    entries: Vec<Entry<O>>,
    nodes: Vec<Node>,

    /// Children by operation, one row of `width` for each entry of `Node::ops`.
    rows: Vec<u32>,

    /// The number of operations of the language.
    width: usize,
}

/// A rule that applies.
#[derive(Clone, Debug)]
pub struct Match<'m, O: 'static, V> {
    /// The number of the rule in the order of the catalogs.
    pub id: usize,

    /// The rule.
    pub rule: &'static Rule<O>,

    /// What replaces the value.
    pub to: &'m Expr<O>,

    vars: [V; MAX_VARS],
    len: usize,
}

impl<O, V> Match<'_, O, V> {
    /// Returns the values of the variables. The first is the matched value.
    pub fn vars(&self) -> &[V] {
        &self.vars[..self.len]
    }
}

/// One order of the operands of a pattern, as questions.
struct Path<O> {
    /// Operations by slot. Each puts its operands into the next free slots.
    ops: Vec<(u8, O)>,

    tests: Vec<Test>,

    /// The slot where each variable stands first.
    vars: Vec<(&'static str, u8)>,
}

impl<O: Copy + Eq + Debug + 'static> Matcher<O> {
    /// Compiles catalogs. If several rules apply, the first one wins.
    ///
    /// # Panics
    ///
    /// If a rule is too large, or uses a name that its pattern does not bind.
    pub fn new<H: Host<Op = O>>(catalogs: &[&'static [Rule<O>]]) -> Self {
        let mut out = Self {
            entries: Vec::new(),
            nodes: vec![Node::default()],
            rows: Vec::new(),
            width: H::OPS,
        };

        for rule in catalogs.iter().flat_map(|c| c.iter()) {
            out.add::<H>(rule);
        }

        out
    }

    /// Returns the number of rules.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether there is no rule.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Adds an empty node, and returns its number.
    fn add_node(&mut self) -> u32 {
        self.nodes.push(Node::default());

        self.nodes.len() as u32 - 1
    }

    /// Compiles a rule, and adds a path for every order of its operands.
    fn add<H: Host<Op = O>>(&mut self, rule: &'static Rule<O>) {
        let mut names = vec!["root"];
        collect(&rule.from, &mut names);
        assert!(names.len() <= MAX_VARS, "{}: too many variables", rule.name);

        let var = |name: &str| {
            let at = names.iter().position(|n| *n == name);

            at.unwrap_or_else(|| panic!("{}: `{name}` is unknown", rule.name)) as u8
        };

        let checks = rule.guards.iter().map(|g| match *g {
            Guard::Holds(ref pat) => Check::Holds(Expr::new(pat, &names)),
            Guard::Width(a, rel, b) => Check::Width(var(a), rel, var(b)),
            Guard::Fixed(a, rel, n) => Check::Fixed(var(a), rel, n),
        });

        let id = self.entries.len() as u32;
        self.entries.push(Entry {
            rule,
            to: Expr::new(&rule.to, &names),
            checks: checks.collect(),
            vars: names.len() as u8,
        });

        for tree in orders::<H>(&rule.from) {
            let path = flatten(&tree);
            let mut at = 0;

            for &(slot, op) in &path.ops {
                at = self.op_child(at, slot, H::index(op));
            }

            for &test in &path.tests {
                at = self.test_child(at, test);
            }

            let mut slots = [0; MAX_VARS];

            for (slot, name) in slots.iter_mut().zip(&names) {
                let found = path.vars.iter().find(|(n, _)| n == name);
                *slot = found.map_or(0, |(_, s)| *s);
            }

            let done = &mut self.nodes[at as usize].done;

            if !done.contains(&(id, slots)) {
                done.push((id, slots));
            }
        }
    }

    /// Returns the child of a node for an operation in a slot. Adds it if necessary.
    fn op_child(&mut self, at: u32, slot: u8, op: usize) -> u32 {
        let ops = &mut self.nodes[at as usize].ops;

        let row = match ops.iter().find(|(s, _)| *s == slot) {
            Some(&(_, row)) => row as usize,

            None => {
                let row = self.rows.len();
                ops.push((slot, row as u32));
                self.rows.resize(row + self.width, NONE);

                row
            }
        };

        if self.rows[row + op] == NONE {
            self.rows[row + op] = self.add_node();
        }

        self.rows[row + op]
    }

    /// Returns the child of a node for a question. Adds it if necessary.
    fn test_child(&mut self, at: u32, test: Test) -> u32 {
        let tests = &self.nodes[at as usize].tests;

        if let Some(&(_, child)) = tests.iter().find(|(t, _)| *t == test) {
            return child;
        }

        let child = self.add_node();
        self.nodes[at as usize].tests.push((test, child));

        child
    }

    /// Returns the first rule that applies to `v` and that `accept` agrees to.
    /// `accept` gets the result, the variables, and the inner values that the pattern
    /// matched as operations.
    #[inline]
    pub fn find<'m, H: Host<Op = O>>(
        &'m self,
        host: &H,
        v: H::Val,
        mut accept: impl FnMut(&Expr<O>, &[H::Val], &[H::Val]) -> bool,
    ) -> Option<Match<'m, O, H::Val>> {
        let mut search = Search {
            matcher: self,
            host,
            slots: [v; MAX_SLOTS],
            inner: [v; MAX_VARS],
            best: None,
            accept: &mut accept,
        };
        search.visit(0, 1, 0);

        let (id, vars) = search.best?;
        let entry = &self.entries[id as usize];

        Some(Match {
            id: id as usize,
            rule: entry.rule,
            to: &entry.to,
            vars,
            len: entry.vars as usize,
        })
    }
}

/// A walk through the trie for one value.
struct Search<'a, H: Host, F> {
    matcher: &'a Matcher<H::Op>,
    host: &'a H,
    slots: [H::Val; MAX_SLOTS],

    /// The operations below the root on the current path.
    inner: [H::Val; MAX_VARS],

    /// The first rule that applies so far, with its variables.
    best: Option<(u32, [H::Val; MAX_VARS])>,

    accept: &'a mut F,
}

impl<H: Host, F: FnMut(&Expr<H::Op>, &[H::Val], &[H::Val]) -> bool> Search<'_, H, F> {
    /// Visits a node with `len` full slots after `ops` operations.
    fn visit(&mut self, at: u32, len: usize, ops: usize) {
        let node = &self.matcher.nodes[at as usize];

        for &(id, ref slots) in &node.done {
            if self.best.as_ref().is_none_or(|(b, _)| id < *b) {
                self.finish(id, slots, ops);
            }
        }

        for &(test, child) in &node.tests {
            let slot = |k: u8| self.slots[k as usize];

            let ok = match test {
                Test::Flags(k, flags) => self.host.flags(slot(k)) & flags == flags,
                Test::Const(k) => self.host.is_const(slot(k)),
                Test::Lit(k, lit) => self.host.is_lit(slot(k), lit),
                Test::Same(a, b) => slot(a) == slot(b),
            };

            if ok {
                self.visit(child, len, ops);
            }
        }

        for &(slot, row) in &node.ops {
            let v = self.slots[slot as usize];
            let child = self.matcher.rows[row as usize + H::index(self.host.op(v))];

            if child == NONE {
                continue;
            }

            let args = self.host.args(v);
            self.slots[len..len + args.len()].copy_from_slice(args);

            if ops > 0 {
                self.inner[ops - 1] = v;
            }

            self.visit(child, len + args.len(), ops + 1);
        }
    }

    /// Checks the guards of a rule whose pattern matches, and asks the caller.
    fn finish(&mut self, id: u32, slots: &[u8; MAX_VARS], ops: usize) {
        let entry = &self.matcher.entries[id as usize];
        let vars = slots.map(|s| self.slots[s as usize]);
        let bits = |k: u8| self.host.bits(vars[k as usize]);

        let ok = entry.checks.iter().all(|c| match c {
            Check::Holds(expr) => self.host.prove(expr, &vars),
            Check::Width(a, rel, b) => rel.holds(bits(*a), bits(*b)),
            Check::Fixed(a, rel, n) => rel.holds(bits(*a), *n),
        });

        if ok && (self.accept)(&entry.to, &vars, &self.inner[..ops - 1]) {
            self.best = Some((id, vars));
        }
    }
}

/// Adds the names of a pattern in the order of their first use.
fn collect<O>(pat: &Pat<O>, out: &mut Vec<&'static str>) {
    match pat {
        Pat::Var(name) | Pat::Const(name) if !out.contains(name) => out.push(name),
        Pat::Node { args, .. } => args.iter().for_each(|a| collect(a, out)),
        _ => {}
    }
}

/// A pattern that owns its operands, so that they can change places.
#[derive(Clone, PartialEq)]
enum Tree<O: 'static> {
    Leaf(Pat<O>),
    Node(O, u8, Vec<Tree<O>>),
}

/// Returns the pattern with the operands of commutative operations in every order.
fn orders<H: Host>(pat: &Pat<H::Op>) -> Vec<Tree<H::Op>> {
    let Pat::Node {
        op, flags, args, ..
    } = *pat
    else {
        return vec![Tree::Leaf(*pat)];
    };

    // Every way to choose one order for each operand.
    let mut lists: Vec<Vec<Tree<H::Op>>> = vec![Vec::new()];

    for a in args {
        let choices = orders::<H>(a);
        let mut longer = Vec::with_capacity(lists.len() * choices.len());

        for list in &lists {
            for choice in &choices {
                let mut list = list.clone();
                list.push(choice.clone());
                longer.push(list);
            }
        }

        lists = longer;
    }

    if H::commutes(op) {
        for k in 0..lists.len() {
            let mut swapped = lists[k].clone();
            swapped.swap(0, 1);

            if !lists.contains(&swapped) {
                lists.push(swapped);
            }
        }
    }

    let nodes = lists.into_iter().map(|l| Tree::Node(op, flags, l));

    nodes.collect()
}

/// Lists the questions of a pattern. Operations come first, level by level, as
/// they rule out the most and patterns have them in common.
fn flatten<O: Copy>(tree: &Tree<O>) -> Path<O> {
    let mut out = Path {
        ops: Vec::new(),
        tests: Vec::new(),
        vars: vec![("root", 0)],
    };

    let mut queue = VecDeque::from([(tree, 0u8)]);
    let mut len = 1;

    while let Some((tree, slot)) = queue.pop_front() {
        match tree {
            Tree::Node(op, flags, args) => {
                out.ops.push((slot, *op));

                if *flags != 0 {
                    out.tests.push(Test::Flags(slot, *flags));
                }

                for a in args {
                    queue.push_back((a, len));
                    len += 1;
                }
            }

            Tree::Leaf(Pat::Lit(lit)) => out.tests.push(Test::Lit(slot, *lit)),

            Tree::Leaf(Pat::Var(name) | Pat::Const(name)) => {
                if let Some((_, first)) = out.vars.iter().find(|(n, _)| n == name) {
                    out.tests.push(Test::Same(*first, slot));
                    continue;
                }

                out.vars.push((name, slot));

                if matches!(tree, Tree::Leaf(Pat::Const(_))) {
                    out.tests.push(Test::Const(slot));
                }
            }

            Tree::Leaf(_) => panic!("a width is no pattern"),
        }
    }

    assert!((len as usize) <= MAX_SLOTS, "the pattern is too large");
    assert!(out.ops.len() <= MAX_VARS, "the pattern is too deep");

    out
}
