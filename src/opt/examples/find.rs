//! Searches for rules that the catalogs miss.
//!
//! `cargo run --release -p yo-opt --example find [count]` builds every small expression
//! of two bytes and a few constants, and simplifies each. If another expression gives
//! the same numbers and costs less than what is left, the pair is a missing rule. It is
//! printed as `pattern => result;`, the largest gains first.
//!
//! The numbers prove the pair for bytes only, so read a result before you add it. The
//! tests of the catalogs then check all small widths, and an SMT solver the wide ones.

use std::{
    cmp::Reverse,
    collections::HashMap,
    env,
    hash::{BuildHasher, BuildHasherDefault, DefaultHasher},
};

use yo_opt::{cost, simp};
use yo_yl::{Access, Blk, Builder, Class, Func, Op, Param, Scalar, Ty, Val, eval};

const INT: Scalar = Scalar::I8;

/// How many pairs of numbers tell most expressions apart. All pairs decide at the end.
const SAMPLES: usize = 256;

/// Operations with their spelling, where `x` and `y` stand for the operands.
const OPS: [(Op, &str); 33] = [
    (Op::Add, "(x + y)"),
    (Op::Sub, "(x - y)"),
    (Op::Mul, "(x * y)"),
    (Op::And, "(x & y)"),
    (Op::Or, "(x | y)"),
    (Op::Xor, "(x ^ y)"),
    (Op::Shl, "(x << y)"),
    (Op::LShr, "(x >> y)"),
    (Op::AShr, "(x >>s y)"),
    (Op::UMin, "min(x, y)"),
    (Op::UMax, "max(x, y)"),
    (Op::SMin, "min.s(x, y)"),
    (Op::SMax, "max.s(x, y)"),
    (Op::MulHiU, "mulhi(x, y)"),
    (Op::MulHiS, "mulhi.s(x, y)"),
    (Op::UAddSat, "add_sat(x, y)"),
    (Op::USubSat, "sub_sat(x, y)"),
    (Op::SAddSat, "add_sat.s(x, y)"),
    (Op::SSubSat, "sub_sat.s(x, y)"),
    (Op::UDiv, "(x / y)"),
    (Op::URem, "(x % y)"),
    (Op::SDiv, "(x /s y)"),
    (Op::SRem, "(x %s y)"),
    (Op::Popcnt, "popcnt(x)"),
    (Op::Clz, "clz(x)"),
    (Op::Ctz, "ctz(x)"),
    (Op::BitRev, "bitrev(x)"),
    (Op::Eq, "(x == y)"),
    (Op::Ne, "(x != y)"),
    (Op::Ult, "(x < y)"),
    (Op::Ule, "(x <= y)"),
    (Op::Slt, "(x <s y)"),
    (Op::Sle, "(x <=s y)"),
];

/// Conversions of Booleans.
const CASTS: [(Op, &str); 2] = [(Op::Zext, "zext(x)"), (Op::Sext, "sext(x)")];

/// An expression. Operands are numbers of others.
struct Term {
    op: Op,
    args: Vec<usize>,
    ty: Scalar,
    text: String,

    /// Its value for each sample, or `None` where it has none.
    vals: Vec<Option<u8>>,
}

/// Returns the numbers of a sample. The first ones are at the limits of the type.
fn sample(k: usize) -> [u64; 2] {
    const EDGES: [u64; 8] = [0, 1, 2, 7, 127, 128, 254, 255];

    if k < 64 {
        [EDGES[k % 8], EDGES[k / 8]]
    } else {
        // Half of the second numbers can be distances of shifts.
        let mask = if k.is_multiple_of(2) { 7 } else { 255 };

        [(k * 151 + 43) as u64 & 255, (k * 89 + 11) as u64 * 7 & mask]
    }
}

/// The expressions that were built, each with other values.
#[derive(Default)]
struct Search {
    terms: Vec<Term>,

    /// The cheapest expression for a hash of the values, with its cost.
    best: HashMap<u64, (u32, usize)>,
}

impl Search {
    /// Builds an expression.
    fn term(&self, op: Op, text: &str, args: &[usize]) -> Term {
        let from = self.terms[args[args.len() - 1]].ty;
        let ty = match op {
            Op::Zext | Op::Sext => INT,
            Op::Eq | Op::Ne | Op::Ult | Op::Ule | Op::Slt | Op::Sle => Scalar::BOOL,
            _ => from,
        };

        let vals = (0..SAMPLES).map(|k| {
            let mut vals = [0; 3];

            for (slot, &a) in vals.iter_mut().zip(args) {
                *slot = u64::from(self.terms[a].vals[k]?);
            }

            eval(op, from, ty, &vals[..args.len()]).map(|v| v as u8)
        });
        let vals = vals.collect();

        // Letters of names are part of words, so only single ones are operands.
        let mut out = String::new();
        let mut last = ' ';

        for (k, c) in text.char_indices() {
            let next = text[k + 1..].chars().next().unwrap_or(' ');
            let alone = !last.is_alphanumeric() && !next.is_alphanumeric();

            match (c, alone) {
                ('x', true) => out.push_str(&self.terms[args[0]].text),
                ('y', true) => out.push_str(&self.terms[args[1]].text),
                ('z', true) => out.push_str(&self.terms[args[2]].text),
                _ => out.push(c),
            }

            last = c;
        }

        Term {
            op,
            args: args.to_vec(),
            ty,
            text: out,
            vals,
        }
    }

    /// Adds an expression that costs `price`, unless a cheaper one has the same values.
    fn add(&mut self, term: Term, price: u32) {
        let key = key(&term);
        let old = self.best.get(&key);

        if old.is_none_or(|(c, _)| price < *c) {
            self.best.insert(key, (price, self.terms.len()));
            self.terms.push(term);
        }
    }

    /// Appends an expression to a kernel.
    fn build(&self, term: &Term, b: &mut Builder, vars: [Val; 2]) -> Val {
        let args: Vec<Val> = (term.args.iter())
            .map(|&a| self.build(&self.terms[a], b, vars))
            .collect();

        match (term.op, &args[..]) {
            (Op::Load, _) => vars[usize::from(term.text == "y")],
            (Op::Const, _) => b.bits(Ty::scalar(term.ty), u64::from(term.vals[0].unwrap_or(0))),
            (Op::Zext | Op::Sext, &[v]) => b.cast(term.op, v, INT),
            (Op::Select, &[c, x, y]) => b.select(c, x, y),
            _ => b.elem(term.op, &args, Default::default()),
        }
    }

    /// Returns what an expression costs after it was simplified.
    fn price(&self, term: &Term) -> u32 {
        let mut b = Builder::new("find");
        let input = b.param(Param::ptr("x", INT, Access::Read));
        let output = b.param(Param::ptr("y", INT, Access::Write));

        let slots = [0, 1].map(|k| b.int(Ty::I32, k));
        let vars = slots.map(|k| b.load(Ty::scalar(INT), input, k));
        let mut v = self.build(term, &mut b, vars);

        // A Boolean is no number in memory, and the conversion could join a rule.
        if term.ty == Scalar::BOOL {
            let [x, y] = [7, 9].map(|k| b.int(Ty::scalar(INT), k));
            v = b.select(v, x, y);
        }

        b.store(output, slots[0], v);

        price(&simp(&b.finish()).0)
    }

    /// Returns whether two expressions agree on all numbers where the first has a value.
    fn agree(&self, a: &Term, b: &Term) -> bool {
        let mut pairs = (0..1u64 << 16).map(|k| [k & 255, k >> 8]);

        pairs.all(|vals| {
            self.eval(a, vals)
                .is_none_or(|v| self.eval(b, vals) == Some(v))
        })
    }

    fn eval(&self, term: &Term, vars: [u64; 2]) -> Option<u64> {
        let mut vals = [0; 3];
        let mut from = term.ty;

        match term.op {
            Op::Load => return Some(vars[usize::from(term.text == "y")]),
            Op::Const => return term.vals[0].map(u64::from),
            _ => {}
        }

        for (slot, &a) in vals.iter_mut().zip(&term.args) {
            from = self.terms[a].ty;
            *slot = self.eval(&self.terms[a], vars)?;
        }

        eval(term.op, from, term.ty, &vals[..term.args.len()])
    }
}

/// Returns a hash of the type and values.
fn key(term: &Term) -> u64 {
    BuildHasherDefault::<DefaultHasher>::default().hash_one((term.ty, &term.vals))
}

/// Returns the cost of all operations but the loads and the store.
fn price(f: &Func) -> u32 {
    let mut out = 0;

    f.walk(Blk::ENTRY, &mut |v| {
        let op = f.inst(v).op;

        if !matches!(op, Op::Load | Op::Store) {
            out += cost(op);
        }
    });

    out
}

fn main() {
    let count = env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(100);
    let mut s = Search::default();

    for (name, k) in [("x", 0), ("y", 1)] {
        let vals = (0..SAMPLES).map(|i| Some(sample(i)[k] as u8)).collect();
        let term = Term {
            op: Op::Load,
            args: Vec::new(),
            ty: INT,
            text: name.into(),
            vals,
        };

        s.add(term, 0);
    }

    for (text, v) in [("0", 0), ("1", 1), ("-1", 255), ("4", 4)] {
        let term = Term {
            op: Op::Const,
            args: Vec::new(),
            ty: INT,
            text: text.into(),
            vals: vec![Some(v); SAMPLES],
        };

        s.add(term, 0);
    }

    let mut level = vec![0, s.terms.len()];
    let mut found = Vec::new();

    // Each round uses the expressions of the last one.
    for round in 0..2 {
        let (new, len) = (level[round], level[round + 1]);
        let mut next = Vec::new();

        for (op, text) in OPS {
            let is_unary = !text.contains('y');

            for a in 0..len {
                for b in if is_unary { a..a + 1 } else { 0..len } {
                    // At least one operand is new. In round 1, the other is a leaf.
                    let fits = a.max(b) >= new && (round == 0 || is_unary || a.min(b) < level[1]);

                    // Rules for other divisors mostly tell that they are not zero.
                    let is_number = s.terms[b].op == Op::Const && s.terms[b].text != "0";
                    let divides = is_number || !op.has(Class::TRAP);

                    let twice = op.has(Class::COMM) && a > b;
                    let is_logic = matches!(op, Op::And | Op::Or | Op::Xor);
                    let typed =
                        s.terms[a].ty == s.terms[b].ty && (is_logic || s.terms[a].ty == INT);

                    if fits && divides && !twice && typed {
                        let args = if is_unary { vec![a] } else { vec![a, b] };
                        next.push(s.term(op, text, &args));
                    }
                }
            }
        }

        for c in (0..len).filter(|&c| s.terms[c].ty == Scalar::BOOL) {
            next.extend(CASTS.map(|(op, text)| s.term(op, text, &[c])));

            for a in 0..level[1] {
                for b in 0..level[1] {
                    next.push(s.term(Op::Select, "(x ? y : z)", &[c, a, b]));
                }
            }
        }

        // What is seldom defined can be replaced by nearly everything.
        next.retain(|t| t.vals.iter().flatten().count() > SAMPLES / 4);

        for term in next {
            let price = s.price(&term);

            let key = key(&term);

            // A copy without values saves most of the memory.
            let slim = Term {
                args: term.args.clone(),
                text: term.text.clone(),
                vals: Vec::new(),
                ..term
            };

            s.add(term, price);
            found.push((price, key, slim));
        }

        level.push(s.terms.len());
    }

    // Later expressions can be cheaper, so the search for the best one waits until here.
    found.retain(|(price, key, term)| {
        let (best, k) = s.best[key];

        // The same rule comes with both variables exchanged.
        let first = term.text.find(['x', 'y']).unwrap_or(0);
        let is_new = !term.text[first..].starts_with('y');

        best < *price && is_new && s.agree(term, &s.terms[k])
    });
    found.sort_by_key(|(price, key, term)| (Reverse(price - s.best[key].0), term.text.len()));
    println!("{} candidates", found.len());

    for (price, key, term) in found.iter().take(count) {
        let (best, k) = s.best[key];

        println!("{:3}  {} => {};", price - best, term.text, s.terms[k].text);
    }
}
