//! What the simplifier and its rules cost.
//!
//! `cargo bench -p yo-opt --bench simp` prints, for random integer kernels and for
//! kernels as people write them:
//!
//! - nanoseconds for each instruction, without and with rules,
//! - the same for a kernel that is simple already, where nothing applies,
//! - what one search for a rule asks, and how much of that it asks again.

#[path = "../tests/rand/mod.rs"]
mod rand;
// Other benchmarks need the rest of it.
#[allow(dead_code)]
#[path = "../../yl/benches/time/mod.rs"]
mod time;

use std::cell::{Cell, RefCell};

use rand::random;
use time::median;
use yo_ana::{Facts, uses};
use yo_opt::{CATALOGS, compact, lang::View, rules, simp};
use yo_rule::{Host, Lit, Matcher, Plan, Sort};
use yo_yl::{Access, Blk, Builder, Class, Flags, Func, Op, Param, Scalar, Ty, Val};

/// Counts what a matcher asks.
struct Count<'a> {
    view: View<'a>,
    ops: Cell<usize>,
    small: Cell<usize>,

    /// The guards that were evaluated for the current value.
    seen: RefCell<Vec<String>>,
    guards: Cell<usize>,
    again: Cell<usize>,
}

/// Adds one to a counter.
fn tick(c: &Cell<usize>) {
    c.set(c.get() + 1);
}

impl Host for Count<'_> {
    type Op = Op;
    type Val = Val;

    const OPS: usize = View::OPS;
    const CONST: Op = Op::Const;

    fn index(op: Op) -> usize {
        View::index(op)
    }

    fn commutes(op: Op) -> bool {
        View::commutes(op)
    }

    fn sort(op: Op) -> Sort {
        View::sort(op)
    }

    fn cost(op: Op) -> u32 {
        View::cost(op)
    }

    fn op(&self, v: Val) -> Op {
        tick(&self.ops);
        self.view.op(v)
    }

    fn flags(&self, v: Val) -> u8 {
        tick(&self.small);
        self.view.flags(v)
    }

    fn args(&self, v: Val) -> &[Val] {
        self.view.args(v)
    }

    fn is_lit(&self, v: Val, lit: Lit) -> bool {
        tick(&self.small);
        self.view.is_lit(v, lit)
    }

    fn ty(&self, v: Val) -> u8 {
        self.view.ty(v)
    }

    fn bits(&self, v: Val) -> u32 {
        tick(&self.small);
        self.view.bits(v)
    }

    fn is_shared(&self, v: Val) -> bool {
        self.view.is_shared(v)
    }

    fn prove(&self, plan: &Plan<Op>, vars: &[Val]) -> bool {
        let key = format!("{plan:?}");
        let mut seen = self.seen.borrow_mut();

        tick(&self.guards);

        if seen.contains(&key) {
            tick(&self.again);
        }

        seen.push(key);

        self.view.prove(plan, vars)
    }
}

/// Address arithmetic, bounds, colors and polynomials, as a front end emits them.
fn typical(k: i64) -> Func {
    let mut b = Builder::new("typical");
    let ints = b.param(Param::ptr("i", Scalar::I32, Access::ReadWrite));
    let reals = b.param(Param::ptr("r", Scalar::F32, Access::ReadWrite));
    let w = b.param(Param::ranged("w", Scalar::I32, 1, 1 << 14));

    let (x, y) = (b.group_id(0), b.group_id(1));
    let c = |b: &mut Builder, v| b.int(Ty::I32, v);

    let row = b.binary(Op::Mul, y, w);
    let at = b.binary(Op::Add, row, x);

    // Three colors of eight bits, brightened and packed again.
    let color = b.load(Ty::I32, ints, at);
    let mut out = c(&mut b, 0);

    for shift in [0, 8, 16] {
        let (by, mask) = (c(&mut b, shift), c(&mut b, 255));
        let (three, two) = (c(&mut b, 3 + k), c(&mut b, 2));

        let v = b.binary(Op::LShr, color, by);
        let v = b.binary(Op::And, v, mask);
        let v = b.binary(Op::Mul, v, three);
        let v = b.binary(Op::SDiv, v, two);

        let small = b.binary(Op::Slt, v, mask);
        let v = b.select(small, v, mask);
        let v = b.binary(Op::Shl, v, by);

        out = b.binary(Op::Or, out, v);
    }

    b.store(ints, at, out);

    let four = c(&mut b, 4);
    let bounds = [0, 64, 1].map(|v| c(&mut b, v));
    let start = b.real(Ty::F32, 0.0);

    let sum = b.for_loop(bounds, &[start], Flags::NONE, |b, i, s| {
        let i4 = b.binary(Op::Mul, i, four);
        let at = b.binary(Op::Add, row, i4);

        let mut sum = s[0];

        for k in 0..4 {
            let k = b.int(Ty::I32, k);
            let at = b.binary(Op::Add, at, k);
            let v = b.load(Ty::F32, reals, at);

            let half = b.real(Ty::F32, 0.5);
            let one = b.real(Ty::F32, 1.0);

            let p = b.elem(Op::FMul, &[v, half], Flags::FAST);
            let p = b.elem(Op::FAdd, &[p, one], Flags::FAST);
            let p = b.elem(Op::FMul, &[p, v], Flags::FAST);
            let p = b.elem(Op::FMax, &[p, half], Flags::NONE);

            sum = b.elem(Op::FAdd, &[sum, p], Flags::FAST);
        }

        vec![sum]
    });
    b.store(reals, at, sum[0]);

    b.finish()
}

fn main() {
    let start = median(1, || {
        let all = CATALOGS.iter().flat_map(|(_, c)| *c);
        Matcher::new::<View<'static>>(all)
    });
    println!(
        "{} rules, compiled in {:.0} us\n",
        rules().len(),
        start / 1e3
    );

    println!(
        "              insts  compact     simp    again    ops  small guards  again  per search"
    );

    let sets: [(&str, Vec<Func>); 2] = [
        ("random", (0..200).map(random).collect()),
        ("typical", (0..50).map(typical).collect()),
    ];

    for (name, funcs) in sets {
        let insts: usize = funcs.iter().map(Func::len).sum();
        let simple: Vec<Func> = funcs.iter().map(|f| simp(f).0).collect();
        let rest: usize = simple.iter().map(Func::len).sum();

        let none = median(insts, || funcs.iter().map(compact).collect::<Vec<_>>());
        let full = median(insts, || funcs.iter().map(simp).collect::<Vec<_>>());
        let again = median(rest, || simple.iter().map(simp).collect::<Vec<_>>());

        print!("{name:12} {insts:6} {none:8.0} {full:8.0} {again:8.0}");
        search(&funcs);
    }
}

/// Counts the questions about the values of kernels.
fn search(funcs: &[Func]) {
    let mut sums = [0; 5];

    for f in funcs {
        let facts = Facts::new(f);
        let facts: Vec<_> = (0..f.len() as u32).map(|v| *facts.get(Val(v))).collect();
        let uses = uses(f);

        let count = Count {
            view: View {
                func: f,
                facts: &facts,
                uses: &uses,
            },
            ops: Cell::new(0),
            small: Cell::new(0),
            seen: RefCell::default(),
            guards: Cell::new(0),
            again: Cell::new(0),
        };

        f.walk(Blk::ENTRY, &mut |v| {
            if f.inst(v).op.has(Class::PURE) {
                rules().find(&count, v);
                count.seen.borrow_mut().clear();
                sums[4] += 1;
            }
        });

        let counts = [&count.ops, &count.small, &count.guards, &count.again];

        for (sum, c) in sums.iter_mut().zip(counts) {
            *sum += c.get();
        }
    }

    let [ops, small, guards, again] = [0, 1, 2, 3].map(|k| sums[k] as f64 / sums[4] as f64);
    println!(" {ops:6.2} {small:6.2} {guards:6.2} {again:6.2}");
}
