//! Gives types to rules, and evaluates them on numbers.

// Each test compiles this file, and uses another part of it.
#![allow(dead_code)]

use std::collections::BTreeMap;

use yo_opt::lang::infer;
use yo_rule::{Expr, Guard, Lit, Pat, Rule, Src};
use yo_yl::{Class, Flags, Op, Scalar, Ty, eval, f64_to_f16};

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

    /// The class of each variable, with `root` among them.
    pub vars: BTreeMap<&'static str, usize>,

    /// The class of the operands and result of each node, in preorder.
    nodes: Vec<(usize, usize)>,

    /// Classes where the first is narrower than the second.
    pub narrower: Vec<(usize, usize)>,
}

impl Types {
    /// Finds the classes of a rule.
    pub fn new(rule: &Rule<Op>) -> Self {
        let mut out = Self::default();

        let root = out.visit(&rule.from);
        out.vars.insert("root", root);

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

    /// Adds the classes of a pattern, and returns that of its result.
    fn visit(&mut self, pat: &Pat<Op>) -> usize {
        match *pat {
            Pat::Var(name) | Pat::Const(name) => {
                if let Some(&c) = self.vars.get(name) {
                    return c;
                }

                let c = self.fresh(None);
                self.vars.insert(name, c);

                c
            }

            Pat::Lit(_) | Pat::Bits(_) => self.fresh(None),
            Pat::Node { op, args, .. } => {
                let at = self.nodes.len();
                self.nodes.push((0, 0));

                let classes: Vec<usize> = args.iter().map(|a| self.visit(a)).collect();
                let inner = if op == Op::Select {
                    let b = self.fresh(Some(Kind::Bool));
                    self.join(b, classes[0]);
                    1
                } else {
                    0
                };

                for &c in &classes[inner + 1..] {
                    self.join(classes[inner], c);
                }

                let arg = classes[inner];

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

                let out = if op.has(Class::CMP) {
                    self.fresh(Some(Kind::Bool))
                } else if op.has(Class::CAST) {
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

                    out
                } else {
                    arg
                };

                self.nodes[at] = (arg, out);

                out
            }
        }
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

            self.narrower.iter().all(|&(a, b)| bits(a) < bits(b))
                && rule.guards.iter().all(|g| match *g {
                    Guard::Width(a, rel, b) => rel.holds(bits(self.vars[a]), bits(self.vars[b])),
                    Guard::Fixed(a, rel, n) => rel.holds(bits(self.vars[a]), n),
                    Guard::Holds(_) => true,
                })
        });

        out
    }
}

/// A rule with types, ready to run.
pub struct Typed {
    /// The variables, with `root` as the last.
    pub names: Vec<&'static str>,

    /// The type of each variable.
    pub types: Vec<Scalar>,
    pub root: Scalar,

    /// The types of the operands and result of each node, in preorder.
    pub nodes: Vec<(Scalar, Scalar)>,
    pub to: Expr<Op>,
    pub guards: Vec<Expr<Op>>,
}

/// Returns the bits of a literal.
pub fn literal(lit: Lit, t: Scalar) -> u64 {
    match lit {
        Lit::Int(v) => v as u64 & t.mask(),
        Lit::Real(v) => match t {
            Scalar::F16 => u64::from(f64_to_f16(v)),
            Scalar::F64 => v.to_bits(),
            _ => u64::from((v as f32).to_bits()),
        },
    }
}

impl Typed {
    /// Gives the chosen types to the classes of a rule.
    pub fn new(rule: &Rule<Op>, t: &Types, choice: &BTreeMap<usize, Scalar>) -> Self {
        // `root` is the last name, since it is no input.
        let mut names: Vec<_> = t.vars.keys().copied().filter(|n| *n != "root").collect();
        names.push("root");

        let ty = |c: usize| choice[&t.find(c)];

        Self {
            types: names.iter().map(|n| ty(t.vars[n])).collect(),
            root: ty(t.vars["root"]),
            nodes: t.nodes.iter().map(|&(a, b)| (ty(a), ty(b))).collect(),
            to: Expr::new(&rule.to, &names),
            guards: (rule.guards.iter())
                .filter_map(|g| match g {
                    Guard::Holds(p) => Some(Expr::new(p, &names)),
                    _ => None,
                })
                .collect(),
            names,
        }
    }

    /// Returns the number of inputs.
    pub fn inputs(&self) -> usize {
        self.names.len() - 1
    }

    /// Evaluates the pattern, or returns `None` for poison.
    pub fn from(&self, pat: &Pat<Op>, vals: &[u64]) -> Option<u64> {
        self.tree(pat, vals, &mut 0, self.root)
    }

    fn tree(&self, pat: &Pat<Op>, vals: &[u64], at: &mut usize, t: Scalar) -> Option<u64> {
        match *pat {
            Pat::Var(n) | Pat::Const(n) => {
                Some(vals[self.names.iter().position(|m| *m == n).unwrap()])
            }

            Pat::Lit(lit) => Some(literal(lit, t)),
            Pat::Bits(_) => unreachable!("widths are no patterns"),
            Pat::Node {
                op, flags, args, ..
            } => {
                let (from, to) = self.nodes[*at];
                *at += 1;

                let mut out = [None; 3];

                for (k, a) in args.iter().enumerate() {
                    let t = if op == Op::Select && k == 0 {
                        Scalar::BOOL
                    } else {
                        from
                    };

                    out[k] = self.tree(a, vals, at, t);
                }

                step(op, flags, from, to, &out[..args.len()])
            }
        }
    }

    /// Evaluates a result or guard.
    pub fn expr(&self, expr: &Expr<Op>, vals: &[u64], root: Option<Scalar>) -> Option<u64> {
        let var = |k: u8| Ty::scalar(self.types[k as usize]);
        let types = infer(expr, root.map(Ty::scalar), var)
            .unwrap_or_else(|| panic!("no types for {:?} {expr:?}", self.names));

        let mut steps: Vec<Option<u64>> = Vec::new();

        let source = |src: Src, t: Scalar, steps: &[Option<u64>]| match src {
            Src::Var(k) => Some(vals[k as usize]),
            Src::Step(k) => steps[k as usize],
            Src::Lit(lit) => Some(literal(lit, t)),
            Src::Bits(k) => Some(u64::from(self.types[k as usize].bits()) & t.mask()),
        };

        for (s, (ty, arg)) in expr.steps.iter().zip(&types) {
            let mut args = [None; 3];

            for (slot, &a) in args.iter_mut().zip(s.args()) {
                *slot = source(a, arg.elem(), &steps);
            }

            let n = s.args().len();
            let v = step(s.op, s.flags, arg.elem(), ty.elem(), &args[..n]);

            steps.push(v);
        }

        source(expr.root, root.unwrap_or(Scalar::BOOL), &steps)
    }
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
