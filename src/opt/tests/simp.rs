//! The simplifier on programs: results, soundness and convergence.

mod rand;

use rand::{Rng, random};
use yo_opt::simp;
use yo_yl::{
    Access, Arg, Blk, Builder, Class, Flags, Func, Machine, Op, Param, Scalar, Trap, Ty, Val,
    verify,
};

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

        let (g, _) = simp(&f);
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
        let (h, _) = simp(&g);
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

    let (f, _) = simp(&b.finish());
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

    let (f, stats) = simp(&b.finish());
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

    let (f, _) = simp(&b.finish());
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

    let (f, _) = simp(&b.finish());
    assert!(!f.to_string().contains("and"), "{f}");
}

#[test]
fn control_flow_without_a_purpose_goes() {
    let mut b = Builder::new("f");
    let p = b.param(Param::ptr("p", Scalar::I32, Access::ReadWrite));
    let n = b.param(Param::scalar("n", Scalar::I32));
    let c = b.param(Param::scalar("c", Scalar::BOOL));
    let [zero, one, five] = [0, 1, 5].map(|v| b.int(Ty::I32, v));

    // Only one of the sums has a user.
    let out = b.for_loop([zero, n, one], &[zero, one], Flags::NONE, |b, i, s| {
        vec![b.binary(Op::Add, s[0], i), b.binary(Op::Mul, s[1], i)]
    });
    b.store(p, zero, out[0]);

    // Nothing needs this loop, and this one runs once.
    b.for_loop([zero, n, one], &[zero], Flags::NONE, |b, i, s| {
        vec![b.binary(Op::Xor, s[0], i)]
    });
    b.for_loop([zero, one, one], &[], Flags::NONE, |b, i, _| {
        b.store(p, one, i);
        vec![]
    });

    // One result is equal in both arms, and nothing needs the other one.
    let out = b.branch(
        c,
        |b| {
            b.store(p, five, n);
            vec![n, zero]
        },
        |_| vec![n, one],
    );
    let two = b.int(Ty::I32, 2);
    b.store(p, two, out[0]);

    // Empty arms.
    b.branch(c, |_| vec![], |_| vec![]);

    let (f, _) = simp(&b.finish());
    verify(&f).unwrap();

    let mut flow = Vec::new();

    f.walk(Blk::ENTRY, &mut |v| {
        if f.inst(v).op.has(Class::FLOW) && f.inst(v).op != Op::Yield {
            flow.push((f.inst(v).op, f.results(v).len()));
        }
    });

    assert_eq!(flow, [(Op::Loop, 1), (Op::If, 0)], "{f}");
}
