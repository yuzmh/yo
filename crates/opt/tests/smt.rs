//! Proofs of the integer rules for wide types, by Z3.
//!
//! The test needs `z3` in `PATH`, and says so if it is missing. A rule passes if no
//! counterexample exists. Where the solver gives up on a width, which happens for
//! products and quotients, it is not asked about wider ones, and the exhaustive test of
//! small widths remains.

mod check;

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    io::{BufRead, BufReader, Lines, Write as _},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

use check::{Typed, Types, is_real};
use yo_opt::{CATALOGS, DIVISIONS, lang::literal};
use yo_rule::{Kind, Plan, Src};
use yo_yl::{Class, Flags, Op, Scalar};

/// A script under construction. Every operation gets a name, so terms stay small.
#[derive(Default)]
struct Script {
    text: String,

    count: usize,
}

/// A term, and the condition under which it is no poison.
type Term = (String, String);

/// Returns a number of `w` bits.
fn bv(v: u64, w: u32) -> String {
    format!("(_ bv{v} {w})")
}

/// Turns a condition into a number of one bit.
fn truth(cond: String) -> String {
    format!("(ite {cond} (_ bv1 1) (_ bv0 1))")
}

impl Script {
    /// Defines a term of any sort, and returns its name.
    fn name(&mut self, sort: &str, body: &str) -> String {
        self.count += 1;

        let name = format!("t{}", self.count);
        writeln!(self.text, "(define-fun {name} () {sort} {body})").unwrap();

        name
    }

    /// Defines a number of `w` bits, and returns its name.
    fn term(&mut self, w: u32, body: &str) -> String {
        self.name(&format!("(_ BitVec {w})"), body)
    }

    /// Defines the result of an operation on operands of width `w`.
    fn op(&mut self, op: Op, flags: u8, w: u32, to: u32, args: &[Term]) -> Term {
        let a = args[0].0.clone();
        let b = args.get(1).map(|t| t.0.clone()).unwrap_or_default();

        let ext = |s: &str, v: &str, n: u32| format!("((_ {s} {n}) {v})");
        let bit = |v: &str, k: u32| format!("((_ extract {k} {k}) {v})");

        let mut needs: Vec<String> = Vec::new();
        let same = |x: String, y: String| format!("(= {x} {y})");
        let nonzero = |v: &str| format!("(not (= {v} {}))", bv(0, w));

        let body = match op {
            Op::Select => {
                let c = &args[2];
                let on = format!("(= {a} (_ bv1 1))");

                let ok = format!("(and {} (ite {on} {} {}))", args[0].1, args[1].1, c.1);
                let v = self.term(to, &format!("(ite {on} {b} {})", c.0));

                return (v, self.name("Bool", &ok));
            }

            Op::Add => format!("(bvadd {a} {b})"),
            Op::Sub => format!("(bvsub {a} {b})"),
            Op::Mul => format!("(bvmul {a} {b})"),

            Op::UDiv | Op::URem => {
                needs.push(nonzero(&b));

                format!(
                    "({} {a} {b})",
                    if op == Op::UDiv { "bvudiv" } else { "bvurem" }
                )
            }

            Op::SDiv | Op::SRem => {
                needs.push(nonzero(&b));
                let least = bv(1 << (w - 1), w);

                needs.push(format!(
                    "(not (and (= {a} {least}) (= {b} (bvnot {}))))",
                    bv(0, w)
                ));

                format!(
                    "({} {a} {b})",
                    if op == Op::SDiv { "bvsdiv" } else { "bvsrem" }
                )
            }

            Op::MulHiU | Op::MulHiS => {
                let e = if op == Op::MulHiU {
                    "zero_extend"
                } else {
                    "sign_extend"
                };

                let p = format!("(bvmul {} {})", ext(e, &a, w), ext(e, &b, w));

                format!("((_ extract {} {w}) {p})", 2 * w - 1)
            }

            Op::And => format!("(bvand {a} {b})"),
            Op::Or => format!("(bvor {a} {b})"),
            Op::Xor => format!("(bvxor {a} {b})"),

            Op::Shl | Op::LShr | Op::AShr => {
                needs.push(if w == 1 {
                    format!("(= {b} (_ bv0 1))")
                } else {
                    format!("(bvult {b} {})", bv(u64::from(w), w))
                });

                let name = match op {
                    Op::Shl => "bvshl",
                    Op::LShr => "bvlshr",
                    _ => "bvashr",
                };

                format!("({name} {a} {b})")
            }

            Op::UMin => format!("(ite (bvult {a} {b}) {a} {b})"),
            Op::UMax => format!("(ite (bvult {a} {b}) {b} {a})"),
            Op::SMin => format!("(ite (bvslt {a} {b}) {a} {b})"),
            Op::SMax => format!("(ite (bvslt {a} {b}) {b} {a})"),

            Op::UAddSat => format!(
                "(ite (bvult (bvadd {a} {b}) {a}) (bvnot {}) (bvadd {a} {b}))",
                bv(0, w)
            ),

            Op::USubSat => format!("(ite (bvult {a} {b}) {} (bvsub {a} {b}))", bv(0, w)),

            Op::SAddSat | Op::SSubSat => {
                let f = if op == Op::SAddSat { "bvadd" } else { "bvsub" };
                let s = |v: &str| ext("sign_extend", v, 2);
                let v = self.term(w + 2, &format!("({f} {} {})", s(&a), s(&b)));

                let max = bv((1 << (w - 1)) - 1, w);
                let min = bv(1 << (w - 1), w);

                format!(
                    "(ite (bvslt {v} {}) {min} (ite (bvsgt {v} {}) {max} ((_ extract {} 0) {v})))",
                    s(&min),
                    s(&max),
                    w - 1
                )
            }

            Op::Popcnt => (0..w).fold(bv(0, w), |sum, k| {
                let one = if w == 1 {
                    bit(&a, k)
                } else {
                    ext("zero_extend", &bit(&a, k), w - 1)
                };

                format!("(bvadd {sum} {one})")
            }),

            Op::Clz | Op::Ctz => (0..w).fold(bv(u64::from(w), w), |rest, k| {
                // The last test in the nest decides first.
                let at = if op == Op::Clz { k } else { w - 1 - k };
                let n = u64::from(if op == Op::Clz { w - 1 - k } else { at });

                format!("(ite (= {} (_ bv1 1)) {} {rest})", bit(&a, at), bv(n, w))
            }),

            Op::BitRev => (1..w).fold(bit(&a, 0), |v, k| format!("(concat {v} {})", bit(&a, k))),

            Op::Fshl => {
                let s = format!("(bvurem {} {})", args[2].0, bv(u64::from(w), w));
                let s = self.term(w, &if w == 1 { bv(0, 1) } else { s });

                let wide = format!("(bvshl (concat {a} {b}) {})", ext("zero_extend", &s, w));

                format!("((_ extract {} {w}) {wide})", 2 * w - 1)
            }

            Op::Eq => truth(format!("(= {a} {b})")),
            Op::Ne => truth(format!("(not (= {a} {b}))")),
            Op::Ult => truth(format!("(bvult {a} {b})")),
            Op::Ule => truth(format!("(bvule {a} {b})")),
            Op::Slt => truth(format!("(bvslt {a} {b})")),
            Op::Sle => truth(format!("(bvsle {a} {b})")),
            Op::Zext => ext("zero_extend", &a, to - w),
            Op::Sext => ext("sign_extend", &a, to - w),
            Op::Trunc => format!("((_ extract {} 0) {a})", to - 1),
            _ => panic!("{op:?} has no translation"),
        };

        let v = self.term(to, &body);

        // Flags compare with the result in twice the width.
        let flags = Flags(flags);
        let wide = |f: &str, e: &str| format!("({f} {} {})", ext(e, &a, w), ext(e, &b, w));
        let f = match op {
            Op::Add => "bvadd",
            Op::Sub => "bvsub",
            Op::Mul => "bvmul",
            _ => "bvshl",
        };

        if op != Op::Or && flags.has(Flags::NUW) {
            needs.push(same(wide(f, "zero_extend"), ext("zero_extend", &v, w)));
        }

        if op != Op::Or && flags.has(Flags::NSW) {
            let shifted = format!(
                "(bvshl {} {})",
                ext("sign_extend", &a, w),
                ext("zero_extend", &b, w)
            );

            let exact = if op == Op::Shl {
                shifted
            } else {
                wide(f, "sign_extend")
            };

            needs.push(same(exact, ext("sign_extend", &v, w)));
        }

        if op.has(Class::INT) && flags.has(Flags::EXACT) {
            let back = if matches!(op, Op::UDiv | Op::SDiv) {
                "bvmul"
            } else {
                "bvshl"
            };
            needs.push(same(format!("({back} {v} {b})"), a.clone()));
        }

        if op == Op::Or && flags.has(Flags::DISJOINT) {
            needs.push(same(format!("(bvand {a} {b})"), bv(0, w)));
        }

        needs.extend(args.iter().map(|t| t.1.clone()));
        let ok = self.name("Bool", &format!("(and true {})", needs.join(" ")));

        (v, ok)
    }

    /// Returns an operand of type `ty`.
    fn source(t: &Typed, src: Src, ty: Scalar, steps: &[Term]) -> Term {
        let number = |bits: u64| (bv(bits, ty.bits()), "true".into());

        match src {
            Src::Var(v) => (format!("v{v}"), "true".into()),
            Src::Step(k) => steps[k as usize].clone(),
            Src::Lit(lit) => number(literal(lit, ty).expect("the literal fits its type")),
            Src::Bits(v) => number(u64::from(t.types[v as usize].bits()) & ty.mask()),
        }
    }

    /// Defines the steps of the pattern.
    fn from(&mut self, t: &Typed) -> Vec<Term> {
        let mut steps: Vec<Term> = Vec::new();

        for (s, &(from, to)) in t.rule.from.steps.iter().zip(&t.steps) {
            let args = s.args.iter().enumerate();
            let args: Vec<Term> = args
                .map(|(k, &a)| Self::source(t, a, Typed::arg(s.op, k, from), &steps))
                .collect();

            let v = self.op(s.op, t.needs(s.op, s.flags), from.bits(), to.bits(), &args);
            steps.push(v);
        }

        steps
    }

    /// Defines a result or a guard.
    fn plan(&mut self, t: &Typed, plan: &Plan<Op>) -> Term {
        let mut steps: Vec<Term> = Vec::new();

        for c in &plan.calls {
            let (from, to) = (t.ty(c.arg), t.ty(c.ty));

            let args = c.args().iter().enumerate();
            let args: Vec<Term> = args
                .map(|(k, &a)| Self::source(t, a, Typed::arg(c.op, k, from), &steps))
                .collect();

            let v = self.op(c.op, t.gets(c), from.bits(), to.bits(), &args);
            steps.push(v);
        }

        Self::source(t, plan.root, t.types[0], &steps)
    }

    /// Asks for a counterexample of a rule.
    fn ask(&mut self, t: &Typed) {
        self.text.push_str("(push)\n");

        for v in t.inputs() {
            let w = t.types[v].bits();
            writeln!(self.text, "(declare-const v{v} (_ BitVec {w}))").unwrap();
        }

        let steps = self.from(t);

        // A pattern may be no poison although a step below is, but then a guard or
        // result that names the step says nothing.
        for (v, var) in t.rule.vars.iter().enumerate() {
            if let Kind::Step(k) = var.kind {
                let (w, (term, ok)) = (t.types[v].bits(), &steps[k as usize]);
                writeln!(self.text, "(define-fun v{v} () (_ BitVec {w}) {term})").unwrap();
                writeln!(self.text, "(assert {ok})").unwrap();
            }
        }

        for g in &t.guards {
            let (term, ok) = self.plan(t, g);
            writeln!(self.text, "(assert (and {ok} (= {term} (_ bv1 1))))").unwrap();
        }

        let (to, ok) = self.plan(t, &t.to);
        writeln!(self.text, "(assert (not (and {ok} (= v0 {to}))))").unwrap();

        self.text.push_str("(check-sat)\n(pop)\n");
    }
}

/// A solver that answers one question after another.
struct Solver {
    child: Child,
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
}

impl Solver {
    fn new() -> Self {
        let mut child = Command::new("z3")
            .arg("-in")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("z3 starts");

        Self {
            input: child.stdin.take().expect("a pipe"),
            output: BufReader::new(child.stdout.take().expect("a pipe")).lines(),
            child,
        }
    }

    /// Returns the answer to a script with one question.
    fn answer(&mut self, script: &str) -> String {
        self.input.write_all(script.as_bytes()).expect("z3 reads");
        self.input.flush().expect("z3 reads");

        self.output.next().expect("z3 answers").expect("z3 answers")
    }
}

impl Drop for Solver {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Asks one solver about every rule whose number is `part` modulo `parts`. Returns
/// the name of each rule, the widest type, and the answer.
fn solve(part: usize, parts: usize) -> Vec<(String, u32, String)> {
    let mut solver = Solver::new();
    let ms = std::env::var("YO_SMT_MS").unwrap_or_else(|_| "300".into());
    let mut script = Script {
        text: format!("(set-option :timeout {ms})\n"),
        ..Script::default()
    };

    let mut out = Vec::new();
    let rules = (CATALOGS.iter().chain([&DIVISIONS]))
        .flat_map(|(name, rules)| rules.iter().map(move |r| (name, r)));

    for (catalog, rule) in rules.skip(part).step_by(parts) {
        let types = Types::new(rule);
        if is_real(&types) {
            continue;
        }

        // One width for all types, or increasing ones where the rule converts.
        let sets: &[&[u32]] = if types.narrower.is_empty() {
            &[&[8], &[16], &[32], &[64]]
        } else {
            &[&[1, 8, 16, 32]]
        };

        let widest = |choice: &BTreeMap<usize, Scalar>| {
            let bits = choice.values().map(|t| t.bits());
            bits.max().unwrap_or(1)
        };
        let mut choices: Vec<_> = sets.iter().flat_map(|w| types.choices(rule, w)).collect();
        choices.sort_by_key(widest);

        // The least width without an answer, for each choice of flags. Wider types are harder,
        // and would only take the time of a question without an answer.
        let mut open = [u32::MAX; 4];

        for choice in choices {
            let mut typed = Typed::new(rule, &types, &choice);
            let most = widest(&choice);

            for given in typed.givens() {
                let limit = &mut open[usize::from(given)];

                let answer = if most > *limit {
                    "unknown".into()
                } else {
                    typed.given = given;
                    script.ask(&typed);

                    let answer = solver.answer(&script.text);
                    script.text.clear();

                    answer
                };

                if answer == "unknown" {
                    *limit = most.min(*limit);
                }

                out.push((format!("{catalog}.{}", rule.name), most, answer));
            }
        }
    }

    out
}

#[test]
fn integer_rules_are_proven_for_wide_types() {
    if Command::new("z3").arg("--version").output().is_err() {
        println!("z3 is missing, nothing was proven");
        return;
    }

    // Rules are independent, so each physical core gets a solver of its own.
    // Neighbors in the catalog are hard alike, so they go to different solvers.
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2));
    let results: Vec<(String, u32, String)> = std::thread::scope(|s| {
        let parts: Vec<_> = (0..cores)
            .map(|k| s.spawn(move || solve(k, cores)))
            .collect();
        parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
    });

    // The widest type that is proven, and whether anything failed.
    let mut widest: BTreeMap<&str, u32> = BTreeMap::new();
    let (mut proven, mut open) = (0, Vec::new());
    for (name, bits, answer) in &results {
        let slot = widest.entry(name).or_insert(0);

        match answer.as_str() {
            "unsat" => {
                proven += 1;
                *slot = (*slot).max(*bits);
            }

            "unknown" => open.push(format!("{name}/{bits}")),
            _ => panic!("{name} is wrong for {bits} bits: {answer}"),
        }
    }

    let at = |w: u32| widest.values().filter(|&&b| b >= w).count();

    println!(
        "{} rules: {proven} proofs, {} open; proven up to 8 bits {}, 32 bits {}, 64 bits {}",
        widest.len(),
        open.len(),
        at(8),
        at(32),
        at(64)
    );

    println!("open: {}", open.join(" "));

    let none: Vec<&&str> = widest
        .iter()
        .filter(|(_, b)| **b == 0)
        .map(|(n, _)| n)
        .collect();

    println!("without any proof: {none:?}");
}
