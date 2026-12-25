//! The engine on a language made for this test.

use yo_rule::{Found, Host, Kind, Lit, Matcher, Plan, Sort, Src, rules};

mod lang {
    /// This language has one type.
    pub mod ty {}

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Op {
        Num,
        Var,
        Add,
        Mul,
        Sub,
        Less,
    }

    #[allow(non_upper_case_globals)]
    pub mod op {
        use super::Op;

        pub const add: Op = Op::Add;
        pub const mul: Op = Op::Mul;
        pub const sub: Op = Op::Sub;
        pub const ult: Op = Op::Less;
    }

    #[allow(non_upper_case_globals)]
    pub mod flag {
        pub const nuw: u8 = 1;
    }
}

use lang::Op;

rules! {
    use crate::lang;
    static ALL;

    let big(c) = 100 < c;

    x + 0 => x;
    --x => x;
    x * y + x * z => x * (y + z);
    x * C if big(C) => -x;
    x +nuw C => C;

    for o in [+] {
        x o x if |x| == |root| => -x;
    }

    x * (t @ (y - y)) if |t| == 32 => let z = x + y, z * z;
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
    const CONST: Op = Op::Num;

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

    fn sort(op: Op) -> Sort {
        match op {
            Op::Less => Sort::Truth,
            _ => Sort::Same,
        }
    }

    fn cost(op: Op) -> u32 {
        match op {
            Op::Num | Op::Var => 0,
            Op::Mul => 3,
            _ => 1,
        }
    }

    fn is_lit(&self, v: usize, lit: Lit) -> bool {
        self.op(v) == Op::Num && lit == Lit::Int(self.0[v].3)
    }

    fn ty(&self, _: usize) -> u8 {
        0
    }

    fn bits(&self, _: usize) -> u32 {
        32
    }

    fn is_shared(&self, v: usize) -> bool {
        self.0
            .iter()
            .map(|i| i.2.iter().filter(|a| **a == v).count())
            .sum::<usize>()
            > 1
    }

    fn prove(&self, plan: &Plan<Op>, vars: &[usize]) -> bool {
        // Every guard compares a number with a constant.
        let [Src::Lit(Lit::Int(low)), Src::Var(c)] = *plan.calls[0].args() else {
            return false;
        };

        assert!(plan.is_const && plan.calls[0].op == Op::Less);

        self.0[vars[c as usize]].3 > low
    }
}

/// Returns the first rule that applies to a value, and its variables.
fn name(m: &Matcher<Op>, t: &Toy, v: usize) -> Option<(&'static str, Vec<usize>)> {
    match m.find(t, v) {
        Found::Rule(f) => Some((f.rule.name, f.vars().to_vec())),
        _ => None,
    }
}

#[test]
fn finds_rules_in_both_orders() {
    let m = Matcher::new::<Toy>(ALL);
    let mut t = Toy::default();
    let [x, y, z] = [(); 3].map(|()| t.add(Op::Var, &[]));

    let zero = t.num(0);
    let a = t.add(Op::Add, &[zero, x]);
    assert_eq!(name(&m, &t, a), Some(("x + 0 => x", vec![a, x])));

    let p = t.add(Op::Mul, &[y, x]);
    let q = t.add(Op::Mul, &[x, z]);
    let s = t.add(Op::Add, &[p, q]);
    let factor = "x * y + x * z => x * (y + z)";
    assert_eq!(name(&m, &t, s), Some((factor, vec![s, x, y, z])));

    let Found::Rule(found) = m.find(&t, s) else {
        unreachable!("it was found above");
    };
    assert_eq!(found.inner(), [p, q]);

    // With other users of both products, a third one costs more than the sum.
    t.add(Op::Add, &[p, x]);
    assert_eq!(name(&m, &t, s).unwrap().0, factor);
    t.add(Op::Add, &[q, x]);
    assert!(matches!(m.find(&t, s), Found::Costly));
}

#[test]
fn guards_flags_and_order_decide() {
    let m = Matcher::new::<Toy>(ALL);
    let mut t = Toy::default();
    let x = t.add(Op::Var, &[]);
    let [small, large, zero] = [7, 101, 0].map(|v| t.num(v));

    // The definition `big` compares the constant.
    let a = t.add(Op::Mul, &[x, small]);
    let b = t.add(Op::Mul, &[large, x]);
    assert_eq!(name(&m, &t, a), None);
    assert_eq!(name(&m, &t, b).unwrap().0, "x * C if big(C) => -x");

    // The flag is needed.
    let c = t.add(Op::Add, &[x, small]);
    assert_eq!(name(&m, &t, c), None);
    t.0[c].1 = 1;
    assert_eq!(name(&m, &t, c).unwrap().0, "x +nuw C => C");

    // Two rules apply, and the first one wins.
    let d = t.add(Op::Add, &[x, zero]);
    t.0[d].1 = 1;
    assert_eq!(name(&m, &t, d).unwrap().0, "x + 0 => x");

    let e = t.add(Op::Add, &[x, x]);
    assert_eq!(name(&m, &t, e).unwrap().0, "x + x if |x| == |root| => -x");
}

#[test]
fn rules_are_data() {
    let square = ALL.last().unwrap();
    let names: Vec<_> = square.vars.iter().map(|v| v.name).collect();
    assert_eq!(names, ["root", "x", "y", "t"]);
    assert_eq!(square.vars[3].kind, Kind::Step(0));

    // Both factors are the same step.
    let [sum, product] = square.to.steps else {
        panic!("{:?}", square.to);
    };
    assert_eq!((sum.op, product.op), (Op::Add, Op::Mul));
    assert_eq!(product.args, [Src::Step(0); 2]);
}

#[test]
fn a_part_that_comes_again_is_the_same_value() {
    rules! {
        use crate::lang;
        static TWICE;

        (t @ (x + y)) * (t - z) => t;
    }

    let m = Matcher::new::<Toy>(TWICE);
    let mut t = Toy::default();
    let [x, y, z] = [(); 3].map(|()| t.add(Op::Var, &[]));
    let sum = t.add(Op::Add, &[x, y]);

    let [same, other] = [sum, y].map(|v| {
        let rest = t.add(Op::Sub, &[v, z]);
        t.add(Op::Mul, &[sum, rest])
    });

    assert!(name(&m, &t, same).is_some());
    assert_eq!(name(&m, &t, other), None);
}

#[test]
fn useless_rules_are_found() {
    rules! {
        use crate::lang;
        static BAD;

        x + y => y;
        x + 0 => x;
        x * 0 => 0;
    }

    let m = Matcher::new::<Toy>(BAD);
    let [(late, first)] = m.shadowed()[..] else {
        panic!("{:?}", m.shadowed());
    };

    assert_eq!((late.name, first.name), ("x + 0 => x", "x + y => y"));
}
