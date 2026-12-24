//! How the matcher scales.
//!
//! Catalogs of random rules are compiled, and searched for each value of a random
//! program. The language has 32 operations of two operands. `every` tries the paths of
//! all rules for the operation one after another, which is the simplest matcher.
//!
//! `cargo bench -p yo-rule --bench find` prints microseconds to compile a catalog, and
//! nanoseconds for each search.

// Other benchmarks need the rest of it.
#[allow(dead_code)]
#[path = "../../yl/benches/time/mod.rs"]
mod time;

use time::{Rng, median};
use yo_rule::{Expr, Found, Guard, Host, Kind, Lit, Matcher, Plan, Rule, Sort, Src, Step, Var};

/// Operation 0 is a constant, 1 a parameter.
type Op = u8;

/// The operation, operands and number of each value.
struct Program(Vec<(Op, [u32; 2], i64)>);

impl Host for Program {
    type Op = Op;
    type Val = u32;

    const OPS: usize = 32;
    const CONST: Op = 0;

    fn index(op: Op) -> usize {
        op as usize
    }

    fn commutes(op: Op) -> bool {
        op.is_multiple_of(2)
    }

    fn sort(_: Op) -> Sort {
        Sort::Same
    }

    fn cost(op: Op) -> u32 {
        u32::from(op > 1)
    }

    fn op(&self, v: u32) -> Op {
        self.0[v as usize].0
    }

    fn flags(&self, _: u32) -> u8 {
        0
    }

    fn args(&self, v: u32) -> &[u32] {
        let (op, args, _) = &self.0[v as usize];

        &args[..if *op > 1 { 2 } else { 0 }]
    }

    fn is_lit(&self, v: u32, lit: Lit) -> bool {
        lit == Lit::Int(self.0[v as usize].2)
    }

    fn ty(&self, _: u32) -> u8 {
        0
    }

    fn bits(&self, _: u32) -> u32 {
        32
    }

    fn is_shared(&self, _: u32) -> bool {
        false
    }

    fn prove(&self, plan: &Plan<Op>, vars: &[u32]) -> bool {
        // Every guard compares a constant with a number.
        let [Src::Var(c), Src::Lit(lit)] = *plan.calls[0].args() else {
            unreachable!("guards have one form");
        };

        self.is_lit(vars[c as usize], lit)
    }
}

/// Returns a pattern of up to three operations, as operands before their users.
fn pattern(rng: &mut Rng, depth: u32, steps: &mut Vec<Step<Op>>) -> Src {
    if depth > 0 && rng.below(3) > 0 {
        return match rng.below(5) {
            0 => Src::Lit(Lit::Int(rng.below(3) as i64)),
            1 => Src::Var(3),
            k => Src::Var(1 + k as u8 % 2),
        };
    }

    let args = [(); 2].map(|()| pattern(rng, depth + 1, steps));

    // Small numbers are more common, as in real catalogs.
    let op = 2 + rng.below(30).min(rng.below(30)) as u8;

    steps.push(Step {
        op,
        flags: 0,
        keep: 0,
        ty: None,
        args: Vec::leak(args.to_vec()),
    });

    Src::Step(steps.len() as u8 - 1)
}

/// Returns random rules with results that cost nothing.
fn catalog(rng: &mut Rng, count: usize) -> Vec<Rule<Op>> {
    let mut out = Vec::with_capacity(count);

    while out.len() < count {
        let mut steps = Vec::new();
        let root = pattern(rng, 0, &mut steps);

        if steps.len() > 4 {
            continue;
        }

        let has = |v: u8| steps.iter().any(|s| s.args.contains(&Src::Var(v)));

        // Half of the rules with a constant compare it.
        let guards = if has(3) && rng.below(2) == 0 {
            let test = Step {
                op: 2,
                flags: 0,
                keep: 0,
                ty: None,
                args: Vec::leak(vec![Src::Var(3), Src::Lit(Lit::Int(rng.below(9) as i64))]),
            };

            vec![Guard::Holds(Expr {
                steps: Vec::leak(vec![test]),
                root: Src::Step(0),
            })]
        } else {
            Vec::new()
        };

        let kinds = [
            Kind::Step(steps.len() as u8 - 1),
            Kind::Any,
            Kind::Any,
            Kind::Const,
        ];

        out.push(Rule {
            name: "random",
            vars: Vec::leak(kinds.map(|kind| Var { name: "v", kind }).to_vec()),
            from: Expr {
                steps: Vec::leak(steps),
                root,
            },
            guards: Vec::leak(guards),
            to: Expr {
                steps: &[],
                root: Src::Lit(Lit::Int(0)),
            },
        });
    }

    out
}

/// Returns a program whose values use recent ones.
fn program(rng: &mut Rng, count: usize) -> Program {
    let mut out = vec![
        (0, [0; 2], 0),
        (0, [0; 2], 1),
        (0, [0; 2], 7),
        (1, [0; 2], 0),
    ];

    while out.len() < count {
        let op = 2 + rng.below(30).min(rng.below(30)) as u8;
        let len = out.len();

        // One operand in four is a constant.
        let args = [(); 2].map(|()| match rng.below(4) {
            0 => rng.below(3),
            _ => len - 1 - rng.below(8.min(len - 1)),
        });

        out.push((op, args.map(|a| a as u32), 0));
    }

    Program(out)
}

fn main() {
    let mut rng = Rng(99);
    let program = program(&mut rng, 1000);
    let vals = 4..program.0.len() as u32;

    println!("rules   compile   search    every   found");

    for count in [100, 300, 1000, 3000, 10_000] {
        let rules: &'static [Rule<Op>] = Vec::leak(catalog(&mut rng, count));

        let compile = median(1, || Matcher::new::<Program>(rules)) / 1e3;
        let matcher = Matcher::new::<Program>(rules);

        let find = |m: &Matcher<Op>, v| matches!(m.find(&program, v), Found::Rule(_));
        let found = vals.clone().filter(|&v| find(&matcher, v)).count();

        let search = median(vals.len(), || {
            vals.clone().filter(|&v| find(&matcher, v)).count()
        });

        // Matchers of one rule share nothing. More rules would only take longer.
        let every = if count <= 1000 {
            let single: Vec<_> = rules.iter().map(|r| Matcher::new::<Program>([r])).collect();
            let first = |v| single.iter().any(|m| find(m, v));

            format!(
                "{:8.0}",
                median(vals.len(), || vals.clone().filter(|&v| first(v)).count())
            )
        } else {
            "       -".into()
        };

        println!(
            "{count:5} {compile:9.0} {search:8.0} {every} {:6.0}%",
            1e2 * found as f64 / vals.len() as f64
        );
    }
}
