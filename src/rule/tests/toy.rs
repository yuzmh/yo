//! The engine on a language made for this test.

use yo_rule::{Expr, Host, Lit, Matcher, Src, rules};

mod lang {
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Op {
        Num,
        Var,
        Add,
        Mul,
        Neg,
        Less,
    }

    #[allow(non_upper_case_globals)]
    pub mod op {
        use super::Op;

        pub const add: Op = Op::Add;
        pub const mul: Op = Op::Mul;
        pub const neg: Op = Op::Neg;
        pub const less: Op = Op::Less;
    }

    #[allow(non_upper_case_globals)]
    pub mod flag {
        pub const fast: u8 = 1;
    }
}

use lang::Op;

rules! {
    use crate::lang;
    static ALL;

    add_zero { add(x, 0) => x }
    neg_neg { neg(neg(x)) => x }
    factor { add(mul(x, y), mul(x, z)) => mul(x, add(y, z)) }
    big { mul(x, #c) if [less(100, #c)] => neg(x) }
    fast { add.fast(x, #c) => #c }
    same { add(x, x) if [bits(x) == bits(root)] => mul(x, 2) }
}

/// A program: operation, flags, operands and the number of each value.
#[derive(Default)]
struct Toy(Vec<(Op, u8, Vec<usize>, i64)>);

impl Toy {
    fn add(&mut self, op: Op, args: &[usize]) -> usize {
        self.0.push((op, 0, args.to_vec(), 0));

        self.0.len() - 1
    }

    fn num(&mut self, v: i64) -> usize {
        self.0.push((Op::Num, 0, vec![], v));

        self.0.len() - 1
    }
}

impl Host for Toy {
    type Op = Op;
    type Val = usize;

    const OPS: usize = 6;

    fn index(op: Op) -> usize {
        op as usize
    }

    fn commutes(op: Op) -> bool {
        matches!(op, Op::Add | Op::Mul)
    }

    fn op(&self, v: usize) -> Op {
        self.0[v].0
    }

    fn flags(&self, v: usize) -> u8 {
        self.0[v].1
    }

    fn args(&self, v: usize) -> &[usize] {
        &self.0[v].2
    }

    fn is_const(&self, v: usize) -> bool {
        self.0[v].0 == Op::Num
    }

    fn is_lit(&self, v: usize, lit: Lit) -> bool {
        self.is_const(v) && lit == Lit::Int(self.0[v].3)
    }

    fn bits(&self, _: usize) -> u32 {
        32
    }

    fn prove(&self, expr: &Expr<Op>, vars: &[usize]) -> bool {
        // The only guard compares a literal with a variable.
        let Src::Var(c) = expr.steps[0].args()[1] else {
            return false;
        };

        self.0[vars[c as usize]].3 > 100
    }
}

/// Returns the first rule that applies to a value, and its variables.
fn name(m: &Matcher<Op>, t: &Toy, v: usize) -> Option<(&'static str, Vec<usize>)> {
    m.find(t, v, |_, _, _| true)
        .map(|f| (f.rule.name, f.vars().to_vec()))
}

#[test]
fn finds_rules_in_both_orders() {
    let m = Matcher::new::<Toy>(&[ALL]);
    let mut t = Toy::default();
    let [x, y, z] = [(); 3].map(|()| t.add(Op::Var, &[]));

    let zero = t.num(0);
    let a = t.add(Op::Add, &[zero, x]);
    assert_eq!(name(&m, &t, a), Some(("add_zero", vec![a, x])));

    let p = t.add(Op::Mul, &[y, x]);
    let q = t.add(Op::Mul, &[x, z]);
    let s = t.add(Op::Add, &[p, q]);
    assert_eq!(name(&m, &t, s), Some(("factor", vec![s, x, y, z])));

    // The caller may refuse, for example since `p` has other users.
    let refuse = m.find(&t, s, |_, _, inner| {
        assert_eq!(inner, [p, q]);
        false
    });
    assert!(refuse.is_none());
}

#[test]
fn guards_flags_and_order_decide() {
    let m = Matcher::new::<Toy>(&[ALL]);
    let mut t = Toy::default();
    let x = t.add(Op::Var, &[]);
    let [small, large, zero] = [7, 101, 0].map(|v| t.num(v));

    // The guard of `big` compares the constant.
    let a = t.add(Op::Mul, &[x, small]);
    let b = t.add(Op::Mul, &[large, x]);
    assert_eq!(name(&m, &t, a), None);
    assert_eq!(name(&m, &t, b).unwrap().0, "big");

    // `fast` needs its flag.
    let c = t.add(Op::Add, &[x, small]);
    assert_eq!(name(&m, &t, c), None);
    t.0[c].1 = 1;
    assert_eq!(name(&m, &t, c).unwrap().0, "fast");

    // Both `add_zero` and `fast` apply, and the first one wins.
    let d = t.add(Op::Add, &[x, zero]);
    t.0[d].1 = 1;
    assert_eq!(name(&m, &t, d).unwrap().0, "add_zero");

    let e = t.add(Op::Add, &[x, x]);
    assert_eq!(name(&m, &t, e).unwrap().0, "same");
}
