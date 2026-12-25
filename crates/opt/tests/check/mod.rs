//! Gives types to rules, and evaluates them on numbers.

// Each test compiles this file, and uses another part of it.
#![allow(dead_code)]

use std::collections::BTreeMap;

use yo_opt::lang::{View, flag, granted, literal};
use yo_rule::{Call, Expr, Guard, Kind as VarKind, Lit, Plan, Rule, Src, Type};
use yo_yl::{Class, Flags, Op, Scalar, eval};

/// What a type can be.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Bool,
    Int,
    Float,
}

/// The types of a rule: classes of nodes that must agree, and their order.
#[derive(Debug, Default)]
pub struct Types {
    /// A forest of classes. The root of each tree stands for the joined class.
    parent: Vec<usize>,
    kind: Vec<Option<Kind>>,

    /// The class of each variable.
    vars: Vec<usize>,

    /// The class of the operands and result of each step of the pattern.
    steps: Vec<(usize, usize)>,

    /// Classes where the first is narrower than the second.
    pub narrower: Vec<(usize, usize)>,
}

impl Types {
    /// Finds the classes of a rule.
    pub fn new(rule: &Rule<Op>) -> Self {
        let mut out = Self::default();

        for _ in rule.vars {
            let c = out.fresh(None);
            out.vars.push(c);
        }

        for step in rule.from.steps {
            let classes: Vec<usize> = step.args.iter().map(|&a| out.source(a)).collect();
            let classes = out.step(step.op, &classes);
            out.steps.push(classes);
        }

        for (k, var) in rule.vars.iter().enumerate() {
            if let VarKind::Step(s) = var.kind {
                out.join(out.steps[s as usize].1, out.vars[k]);
            }
        }

        out
    }

    /// Adds a class.
    fn fresh(&mut self, kind: Option<Kind>) -> usize {
        self.parent.push(self.parent.len());
        self.kind.push(kind);

        self.parent.len() - 1
    }

    /// Returns the class that stands for `c`.
    pub fn find(&self, mut c: usize) -> usize {
        while self.parent[c] != c {
            c = self.parent[c];
        }

        c
    }

    /// Returns what a class can be. Without any hint that is an integer.
    pub fn kind(&self, c: usize) -> Kind {
        self.kind[self.find(c)].unwrap_or(Kind::Int)
    }

    /// Makes two classes agree.
    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return;
        }

        let kind = match (self.kind[a], self.kind[b]) {
            (Some(x), Some(y)) if x != y => {
                assert!(x != Kind::Float && y != Kind::Float, "mixed kinds");
                Some(Kind::Bool)
            }
            (x, y) => x.or(y),
        };

        self.parent[b] = a;
        self.kind[a] = kind;
    }

    /// Returns the class of an operand.
    fn source(&mut self, src: Src) -> usize {
        match src {
            Src::Var(v) => self.vars[v as usize],
            Src::Step(k) => self.steps[k as usize].1,
            Src::Lit(_) | Src::Bits(_) => self.fresh(None),
        }
    }

    /// Returns the class of the operands of an operation, and that of its result.
    fn step(&mut self, op: Op, classes: &[usize]) -> (usize, usize) {
        let mut classes = classes;

        if op == Op::Select {
            let truth = self.fresh(Some(Kind::Bool));
            self.join(truth, classes[0]);
            classes = &classes[1..];
        }

        let arg = classes[0];

        for &c in &classes[1..] {
            self.join(arg, c);
        }

        let kind = if op.has(Class::FLOAT) {
            Some(Kind::Float)
        } else if op.has(Class::INT) {
            Some(Kind::Int)
        } else {
            None
        };

        if let Some(kind) = kind.filter(|_| self.kind[self.find(arg)].is_none()) {
            let k = self.fresh(Some(kind));
            self.join(k, arg);
        }

        if op.has(Class::CMP) {
            return (arg, self.fresh(Some(Kind::Bool)));
        }

        if !op.has(Class::CAST) {
            return (arg, arg);
        }

        let to = match op {
            Op::SToF | Op::UToF | Op::FCast => Kind::Float,
            _ => Kind::Int,
        };
        let out = self.fresh(Some(to));

        match op {
            Op::Zext | Op::Sext => self.narrower.push((arg, out)),
            Op::Trunc => self.narrower.push((out, arg)),
            _ => {}
        }

        (arg, out)
    }

    /// Returns the classes that need a type, each once.
    pub fn roots(&self) -> Vec<usize> {
        let mut out: Vec<usize> = (0..self.parent.len()).map(|c| self.find(c)).collect();

        out.sort_unstable();
        out.dedup();

        out
    }

    /// Returns every choice of integer widths that the rule allows. `F16` stands for
    /// floating point.
    pub fn choices(&self, rule: &Rule<Op>, widths: &[u32]) -> Vec<BTreeMap<usize, Scalar>> {
        let mut out = vec![BTreeMap::new()];

        for c in self.roots() {
            let types: Vec<Scalar> = match self.kind(c) {
                Kind::Bool => vec![Scalar::BOOL],
                Kind::Float => vec![Scalar::F16],
                Kind::Int => widths.iter().map(|&w| Scalar::int(w)).collect(),
            };

            out = (out.iter())
                .flat_map(|m| {
                    types.iter().map(move |&t| {
                        let mut m = m.clone();
                        m.insert(c, t);
                        m
                    })
                })
                .collect();
        }

        out.retain(|m| {
            let bits = |c: usize| m[&self.find(c)].bits();

            let size = |s: Src| match s {
                Src::Bits(v) => bits(self.vars[v as usize]),
                Src::Lit(Lit::Int(n)) => n as u32,
                _ => unreachable!("neither a width nor a number"),
            };

            self.narrower.iter().all(|&(a, b)| bits(a) < bits(b))
                && rule.guards.iter().all(|g| match *g {
                    Guard::Width(a, rel, b) => rel.holds(size(a), size(b)),
                    Guard::Is(v, ty) => m[&self.find(self.vars[v as usize])].code() == ty,
                    Guard::Holds(_) => true,
                })
        });

        out
    }
}

/// A rule with types, ready to run.
pub struct Typed {
    pub rule: &'static Rule<Op>,

    /// The type of each variable, of which the first is the root.
    pub types: Vec<Scalar>,

    /// The types of the operands and result of each step of the pattern.
    pub steps: Vec<(Scalar, Scalar)>,

    /// Flags of integers that every operation of the pattern has that can.
    pub given: u8,

    pub to: Plan<Op>,
    pub guards: Vec<Plan<Op>>,
}

impl Typed {
    /// Gives the chosen types to the classes of a rule.
    pub fn new(rule: &'static Rule<Op>, t: &Types, choice: &BTreeMap<usize, Scalar>) -> Self {
        let ty = |c: usize| choice[&t.find(c)];
        let plan = |e: &Expr<Op>, like_root| {
            let plan = Plan::new::<View<'static>>(e, like_root);

            plan.unwrap_or_else(|| panic!("{}: no types", rule.name))
        };

        Self {
            rule,
            types: t.vars.iter().map(|&c| ty(c)).collect(),
            steps: t.steps.iter().map(|&(a, b)| (ty(a), ty(b))).collect(),
            given: 0,
            to: plan(&rule.to, true),
            guards: (rule.guards.iter())
                .filter_map(|g| match g {
                    Guard::Holds(e) => Some(plan(e, false)),
                    Guard::Width(..) | Guard::Is(..) => None,
                })
                .collect(),
        }
    }

    /// Returns the variables that the pattern does not compute.
    pub fn inputs(&self) -> Vec<usize> {
        let vars = self.rule.vars.iter().enumerate();
        let free = vars.filter(|(_, v)| !matches!(v.kind, VarKind::Step(_)));

        free.map(|(k, _)| k).collect()
    }

    /// Returns the type that a type of a plan stands for.
    pub fn ty(&self, ty: Type) -> Scalar {
        match ty {
            Type::Of(v) => self.types[v as usize],
            Type::Truth => Scalar::BOOL,
            Type::Is(code) => Scalar::from_code(code),
        }
    }

    /// Returns the type of operand `k` of a step whose operands have type `arg`.
    pub fn arg(op: Op, k: usize, arg: Scalar) -> Scalar {
        if op == Op::Select && k == 0 {
            Scalar::BOOL
        } else {
            arg
        }
    }

    /// Returns every choice of [`given`](Self::given) that makes a difference.
    pub fn givens(&self) -> Vec<u8> {
        let keep = self.to.calls.iter().fold(0, |all, c| all | c.keep);

        let some = if keep & flag::both == 0 { keep } else { 3 };

        (0..4).filter(|g| g & !some == 0).collect()
    }

    /// Returns the flags of an operation of the pattern.
    pub fn needs(&self, op: Op, flags: u8) -> u8 {
        flags | if may_wrap(op) { self.given } else { 0 }
    }

    /// Returns the flags of an operation of the result. What the pattern asks for
    /// counts as given.
    pub fn gets(&self, call: &Call<Op>) -> u8 {
        let steps = self.rule.from.steps.iter();
        let own = steps.filter(|s| may_wrap(s.op));
        let all = own.fold(!0, |all, s| all & (s.flags | self.given));

        granted(call, Flags(all)).0
    }

    /// Evaluates the pattern, and sets the variables that it computes. Returns `None`
    /// for poison.
    pub fn from(&self, vals: &mut [u64]) -> Option<u64> {
        let mut steps: Vec<Option<u64>> = Vec::new();

        for (s, &(from, to)) in self.rule.from.steps.iter().zip(&self.steps) {
            let args = s.args.iter().enumerate();
            let args: Vec<_> = args
                .map(|(k, &a)| self.source(a, Self::arg(s.op, k, from), vals, &steps))
                .collect();

            steps.push(step(s.op, self.needs(s.op, s.flags), from, to, &args));
        }

        for (slot, var) in vals.iter_mut().zip(self.rule.vars) {
            if let VarKind::Step(k) = var.kind {
                *slot = steps[k as usize]?;
            }
        }

        Some(vals[0])
    }

    /// Evaluates a result or guard.
    pub fn eval(&self, plan: &Plan<Op>, vals: &[u64]) -> Option<u64> {
        let mut steps: Vec<Option<u64>> = Vec::new();

        for c in &plan.calls {
            let (from, to) = (self.ty(c.arg), self.ty(c.ty));

            let args = c.args().iter().enumerate();
            let args: Vec<_> = args
                .map(|(k, &a)| self.source(a, Self::arg(c.op, k, from), vals, &steps))
                .collect();

            steps.push(step(c.op, self.gets(c), from, to, &args));
        }

        self.source(plan.root, self.types[0], vals, &steps)
    }

    /// Returns whether every guard is true.
    pub fn applies(&self, vals: &[u64]) -> bool {
        self.guards.iter().all(|g| self.eval(g, vals) == Some(1))
    }

    /// Returns the value of an operand of type `ty`.
    fn source(&self, src: Src, ty: Scalar, vals: &[u64], steps: &[Option<u64>]) -> Option<u64> {
        match src {
            Src::Var(v) => Some(vals[v as usize]),
            Src::Step(k) => steps[k as usize],
            Src::Lit(lit) => Some(literal(lit, ty).expect("the literal fits its type")),
            Src::Bits(v) => Some(u64::from(self.types[v as usize].bits()) & ty.mask()),
        }
    }
}

/// Returns whether an operation can promise not to wrap.
pub fn may_wrap(op: Op) -> bool {
    matches!(op, Op::Add | Op::Sub | Op::Mul | Op::Shl)
}

/// Evaluates one operation, where flags of integers may give poison.
fn step(op: Op, flags: u8, from: Scalar, to: Scalar, args: &[Option<u64>]) -> Option<u64> {
    if op == Op::Select {
        return if args[0]? == 1 { args[1] } else { args[2] };
    }

    let mut vals = [0; 3];
    for (slot, a) in vals.iter_mut().zip(args) {
        *slot = (*a)?;
    }

    let vals = &vals[..args.len()];

    let out = eval(op, from, to, vals)?;
    let flags = Flags(flags);

    if !op.has(Class::INT) || flags == Flags::NONE {
        return Some(out);
    }

    let w = from.bits();
    let s = |v: u64| i128::from((v as i64) << (64 - w) >> (64 - w));
    let (a, b) = (vals[0], vals[1]);
    let fits = |v: i128| (-(1 << (w - 1))..1 << (w - 1)).contains(&v);
    let (ua, ub) = (i128::from(a), i128::from(b));
    let (nsw, nuw, exact) = match op {
        Op::Add => (fits(s(a) + s(b)), ua + ub < 1 << w, true),
        Op::Sub => (fits(s(a) - s(b)), ua >= ub, true),
        Op::Mul => (fits(s(a) * s(b)), ua * ub < 1 << w, true),
        Op::Shl => (fits(s(a) << b), ua << b < 1 << w, true),
        Op::LShr | Op::AShr => (true, true, a >> b << b == a),
        Op::UDiv => (true, true, a % b == 0),
        Op::SDiv => (true, true, s(a) % s(b) == 0),
        _ => (true, true, true),
    };

    let disjoint = op != Op::Or || a & b == 0 || !flags.has(Flags::DISJOINT);

    let ok = (nsw || !flags.has(Flags::NSW))
        && (nuw || !flags.has(Flags::NUW))
        && (exact || !flags.has(Flags::EXACT))
        && disjoint;

    ok.then_some(out)
}

/// Returns whether a rule works on floating-point numbers.
pub fn is_real(t: &Types) -> bool {
    t.roots().iter().any(|&c| t.kind(c) == Kind::Float)
}
