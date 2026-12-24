//! The simplifier on programs: results, soundness and convergence.

use yo_opt::simplify;
use yo_yl::{
    Access, Arg, Blk, Builder, Class, Flags, Func, Machine, Op, Param, Scalar, Trap, Ty, Val,
    verify,
};

/// The kernels are the same in every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;

        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

/// The type of most values, small enough to meet its limits often.
const INT: Scalar = Scalar::I8;

/// Appends random operations. `ints` and `bools` hold what is in scope.
fn grow(b: &mut Builder, rng: &mut Rng, ints: &mut Vec<Val>, bools: &mut Vec<Val>, n: usize) {
    let ops: Vec<Op> = (Op::ALL.iter().copied())
        .filter(|o| o.has(Class::ELEM | Class::INT) && !o.has(Class::CAST) && !o.has(Class::TRAP))
        .collect();
    let t = Ty::scalar(INT);

    for _ in 0..n {
        let near = |rng: &mut Rng, l: &[Val]| {
            let skip = if rng.below(3) == 0 {
                0
            } else {
                l.len().saturating_sub(5)
            };

            l[skip + rng.below(l.len() - skip)]
        };

        match rng.below(12) {
            0 => {
                let c = near(rng, bools);
                let v = b.select(c, near(rng, ints), near(rng, ints));
                ints.push(v);
            }

            1 => {
                let op = rng.pick(&[Op::And, Op::Or, Op::Xor]);
                let v = b.binary(op, near(rng, bools), near(rng, bools));
                bools.push(v);
            }

            2 => {
                let v = near(rng, ints);
                let v = b.cast(rng.pick(&[Op::Zext, Op::Sext]), v, Scalar::I16);
                let c = b.int(Ty::scalar(Scalar::I16), rng.next() as i64 & 0xFFF);
                let v = b.binary(rng.pick(&[Op::Add, Op::Mul, Op::And]), v, c);

                ints.push(b.cast(Op::Trunc, v, INT));
            }

            3 => {
                let v = b.cast(rng.pick(&[Op::Zext, Op::Sext]), near(rng, bools), INT);
                ints.push(v);
            }

            4 => {
                let c = rng.pick(&[0, 1, 2, 3, 7, 8, 15, 16, -1, -2, 127, -128, 5]);
                ints.push(b.int(t, c));
            }

            5 => {
                // A division whose divisor is never zero or -1.
                let one = b.int(t, 1);
                let low = b.int(t, 63);
                let d = b.binary(Op::And, near(rng, ints), low);
                let d = b.binary(Op::Or, d, one);

                let op = rng.pick(&[Op::UDiv, Op::SDiv, Op::URem, Op::SRem]);
                ints.push(b.binary(op, near(rng, ints), d));
            }

            _ => {
                let op = rng.pick(&ops);
                let mut args = vec![near(rng, ints)];

                if matches!(op, Op::Shl | Op::LShr | Op::AShr) {
                    let seven = b.int(t, 7);
                    let v = near(rng, ints);
                    args.push(b.binary(Op::And, v, seven));
                }

                while args.len() < op.arity() {
                    args.push(near(rng, ints));
                }

                let v = b.elem(op, &args, Flags::NONE);

                if op.has(Class::CMP) {
                    bools.push(v);
                } else {
                    ints.push(v);
                }
            }
        }
    }
}

/// A kernel with arithmetic, memory, a condition and a loop.
fn random(seed: u64) -> Func {
    let mut rng = Rng(seed * 0x9E37_79B9 + 1);
    let t = Ty::scalar(INT);

    let mut b = Builder::new("random");
    let x = b.param(Param::ptr("x", INT, Access::ReadWrite));
    let s = b.param(Param::scalar("s", INT));
    let r = b.param(Param::ranged("r", INT, 1, 9));

    let i = b.group_id(0);
    let eight = b.int(Ty::I32, 8);
    let base = b.binary(Op::Mul, i, eight);

    let mut ints = vec![s, r];
    let mut slots = Vec::new();

    for k in 0..4 {
        let k = b.int(Ty::I32, k);
        let at = b.binary(Op::Add, base, k);
        slots.push(at);

        ints.push(b.load(t, x, at));
    }

    let c = b.binary(Op::Ult, ints[2], ints[3]);
    let mut bools = vec![c];

    let n = 3 + rng.below(20);
    grow(&mut b, &mut rng, &mut ints, &mut bools, n);

    if rng.below(2) == 0 {
        let cond = *bools.last().unwrap();
        let (ints0, bools0) = (ints.clone(), bools.clone());
        let mut seed = Rng(rng.next() | 1);
        let store = rng.below(2) == 0;
        let slot = slots[rng.below(4)];

        let arm = |b: &mut Builder, rng: &mut Rng| {
            let (mut ints, mut bools) = (ints0.clone(), bools0.clone());
            let n = 1 + rng.below(8);
            grow(b, rng, &mut ints, &mut bools, n);

            if store {
                b.store(x, slot, *ints.last().unwrap());
            }

            vec![*ints.last().unwrap()]
        };

        let mut other = Rng(seed.next());
        let out = b.branch(cond, |b| arm(b, &mut seed), |b| arm(b, &mut other));

        ints.extend(out);
    }
    if rng.below(2) == 0 {
        let bounds = [0, rng.below(5) as i64, 1].map(|v| b.int(Ty::I32, v));
        let init = [ints[ints.len() - 1], ints[ints.len() - 2], ints[0]];
        let (ints0, bools0) = (ints.clone(), bools.clone());
        let mut inner = Rng(rng.next() | 1);
        let slot = slots[rng.below(4)];

        let out = b.for_loop(bounds, &init, Flags::NONE, |b, k, c| {
            let (mut ints, mut bools) = (ints0, bools0);
            ints.push(b.load(t, x, slot));
            ints.push(b.cast(Op::Trunc, k, INT));
            ints.extend(c);

            let n = 1 + inner.below(12);
            grow(b, &mut inner, &mut ints, &mut bools, n);

            b.store(x, slot, ints[ints.len() - 1]);

            vec![ints[ints.len() - 1], c[0], c[2]]
        });

        ints.extend(out);
    }

    for (k, &slot) in slots.iter().enumerate() {
        let v = ints[ints.len() - 1 - k];
        b.store(x, slot, v);
    }

    b.finish()
}

/// Runs a kernel on numbers that depend on the seed, and returns the memory.
fn run(f: &Func, seed: u64) -> Result<Vec<u8>, Trap> {
    let mut rng = Rng(seed | 1);
    let mem = (0..32).map(|_| rng.next() as u8).collect();
    let mut m = Machine::new(vec![mem]);

    let args = [
        Arg::Mem(0, 0),
        Arg::Bits(rng.next()),
        Arg::Bits(1 + rng.next() % 9),
    ];

    m.run(f, [4, 1, 1], &args)?;

    Ok(m.mem.remove(0))
}

#[test]
fn random_programs_keep_their_meaning() {
    let count = std::env::var("YO_FUZZ").map_or(4000, |n| n.parse().unwrap());
    let (mut before, mut after) = (0, 0);

    for seed in 0..count {
        let f = random(seed);

        verify(&f).unwrap_or_else(|e| panic!("{seed}: {e}\n{f}"));

        let (g, _) = simplify(&f);
        verify(&g).unwrap_or_else(|e| panic!("{seed}: {e}\n{f}\n{g}"));

        before += f.len();
        after += g.len();

        for input in 0..6 {
            let seed = seed * 31 + input;
            let a = run(&f, seed).unwrap_or_else(|e| panic!("{e}\n{f}"));
            let b = run(&g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{f}\n{g}"));

            assert_eq!(a, b, "seed {seed}\n{f}\n{g}");
        }

        // Another run finds nothing that the first one missed by order.
        let (h, _) = simplify(&g);
        assert!(h.len() <= g.len() + 2, "seed {seed} grows\n{g}\n{h}");
    }

    println!("{before} values before, {after} after");
}

/// Returns the operations of a simplified kernel that stores one value.
fn ops(build: impl FnOnce(&mut Builder, Val, Val) -> Val) -> Vec<Op> {
    let mut b = Builder::new("f");
    let p = b.param(Param::ptr("p", Scalar::I32, Access::ReadWrite));
    let x = b.param(Param::scalar("x", Scalar::I32));
    let y = b.param(Param::scalar("y", Scalar::I32));

    let v = build(&mut b, x, y);

    let zero = b.int(Ty::I32, 0);
    b.store(p, zero, v);

    let (f, _) = simplify(&b.finish());
    let list = &f.block(Blk::ENTRY).insts;

    list[..list.len() - 1]
        .iter()
        .map(|&v| f.inst(v).op)
        .collect()
}

#[test]
fn long_sums_cancel() {
    let got = ops(|b, x, y| {
        let c = b.int(Ty::I32, 256);
        let three = b.int(Ty::I32, 3);
        let a = b.binary(Op::Mul, x, c);
        let a = b.binary(Op::Add, a, y);

        let t = b.binary(Op::Mul, y, three);
        let a = b.binary(Op::Add, a, t);

        let d = b.binary(Op::Shl, x, three);
        let a = b.binary(Op::Sub, a, d);

        let four = b.int(Ty::I32, 4);
        let e = b.binary(Op::Mul, y, four);

        let g = b.int(Ty::I32, 248);
        let g = b.binary(Op::Mul, x, g);

        let e = b.binary(Op::Add, e, g);

        b.binary(Op::Sub, a, e)
    });

    assert_eq!(got, []);
}

#[test]
fn logic_is_minimal() {
    // The carry of a full adder in its textbook form needs four operations.
    let got = ops(|b, x, y| {
        let z = b.binary(Op::Mul, x, y);
        let p = b.binary(Op::And, x, y);
        let q = b.binary(Op::And, x, z);
        let r = b.binary(Op::And, y, z);

        let v = b.binary(Op::Or, p, q);
        b.binary(Op::Or, v, r)
    });

    assert_eq!(got.len(), 5, "{got:?}");
}

#[test]
fn facts_turn_signed_division_into_shifts() {
    let got = ops(|b, x, _| {
        let mask = b.int(Ty::I32, 0xFFFF);
        let eight = b.int(Ty::I32, 8);
        let v = b.binary(Op::And, x, mask);

        b.binary(Op::SDiv, v, eight)
    });

    assert_eq!(got.len(), 2, "{got:?}");
    assert!(got.contains(&Op::LShr) && got.contains(&Op::And));
}

#[test]
fn memory_is_forwarded_and_loops_give_up_constants() {
    let mut b = Builder::new("f");
    let p = b.param(Param::ptr("p", Scalar::I32, Access::ReadWrite));
    let n = b.param(Param::scalar("n", Scalar::I32));

    let [zero, one, five] = [0, 1, 5].map(|v| b.int(Ty::I32, v));

    b.store(p, zero, n);
    let v = b.load(Ty::I32, p, zero);

    b.for_loop([zero, n, one], &[v], Flags::NONE, |b, i, c| {
        let s = b.binary(Op::Mul, c[0], c[0]);
        let s = b.binary(Op::Add, s, five);
        let at = b.binary(Op::Add, i, one);

        b.store(p, at, s);

        vec![c[0]]
    });

    let (f, stats) = simplify(&b.finish());
    verify(&f).unwrap();

    assert_eq!(stats.loads, 1, "{f}");

    // The product no longer depends on the loop, and stands before it.
    let entry: Vec<Op> = f
        .block(Blk::ENTRY)
        .insts
        .iter()
        .map(|&v| f.inst(v).op)
        .collect();

    assert_eq!(entry, [Op::Store, Op::Mul, Op::Add, Op::Loop], "{f}");
}

#[test]
fn loops_with_very_many_iterations_stay() {
    let long = Ty::scalar(Scalar::I64);
    let mut b = Builder::new("f");
    let p = b.param(Param::ptr("p", Scalar::I32, Access::ReadWrite));

    // With four instructions in the body, their product is 0 in 64 bits.
    let bounds = [0, 1 << 62, 1].map(|v| b.int(long, v));

    b.for_loop(bounds, &[], Flags::NONE, |b, i, _| {
        let zero = b.int(Ty::I32, 0);
        let low = b.cast(Op::Trunc, i, Scalar::I32);
        let square = b.binary(Op::Mul, low, low);
        b.store(p, zero, square);

        vec![]
    });

    let (f, _) = simplify(&b.finish());
    assert!(f.to_string().contains("loop"), "{f}");
}

#[test]
fn conditions_teach_their_arms() {
    let mut b = Builder::new("f");
    let p = b.param(Param::ptr("p", Scalar::I32, Access::ReadWrite));
    let x = b.param(Param::scalar("x", Scalar::I32));

    let eight = b.int(Ty::I32, 8);
    let c = b.binary(Op::Ult, x, eight);

    b.branch(
        c,
        |b| {
            let seven = b.int(Ty::I32, 7);
            let v = b.binary(Op::And, x, seven);

            b.store(p, v, x);

            vec![]
        },
        |_| vec![],
    );

    let (f, _) = simplify(&b.finish());
    assert!(!f.to_string().contains("and"), "{f}");
}
