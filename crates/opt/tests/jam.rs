//! Loops that are joined or split to suit the registers of a CPU.

#[path = "../benches/kern/mod.rs"]
#[allow(dead_code, reason = "only the devices are used here")]
mod kern;
#[allow(dead_code, reason = "only the numbers are used here")]
mod rand;

use rand::Rng;
use yo_opt::{Level, optimize, simp};
use yo_yl::{
    Access, Arg, Blk, Builder, Flags, Func, Machine, Op, Param, ParamKind, Scalar, Trap, Ty, Val,
    verify,
};

/// The elements of each buffer.
const COUNT: usize = 64;

/// Starts a kernel with two buffers that may be the same, one that is not, and the end of
/// its loops.
fn start() -> (Builder, [Val; 3], Val) {
    let mut b = Builder::new("f");

    let ptrs = [false, false, true].map(|noalias| {
        let mut p = Param::ptr("p", Scalar::I32, Access::ReadWrite);
        p.kind = ParamKind::Ptr {
            access: Access::ReadWrite,
            noalias,
            align: 4,
        };

        b.param(p)
    });
    let n = b.param(Param::ranged("n", Scalar::I32, 0, 9));

    (b, ptrs, n)
}

/// Loops next to each other, with accesses to memory between them.
fn random(seed: u64) -> Func {
    let mut rng = Rng(seed * 0x9E37_79B9 + 1);
    let (mut b, ptrs, n) = start();

    let [zero, one, two] = [0, 1, 2].map(|v| b.int(Ty::I32, v));
    let mut vals = vec![n, one];

    for _ in 0..2 + rng.below(4) {
        let count = rng.pick(&[1, 1, 1, 2, 2, 3, 5, 20]);
        let init: Vec<Val> = (0..count).map(|_| rng.pick(&vals)).collect();
        let step = rng.pick(&[one, one, one, two]);
        let ptr = rng.pick(&ptrs);
        let mixed = rng.below(3) == 0;
        let mut inner = Rng(rng.next() | 1);

        let out = b.for_loop([zero, n, step], &init, Flags::NONE, |b, i, c| {
            let mut next = Vec::new();

            for k in 0..c.len() {
                let by = b.int(Ty::I32, inner.below(8) as i64);
                let at = b.elem(Op::Add, &[i, by], Flags::NSW);
                let v = b.load(Ty::I32, ptr, at);
                let op = inner.pick(&[Op::Add, Op::Xor, Op::Mul]);

                // Some values depend on another one of the last iteration.
                let from = if mixed && inner.below(4) == 0 {
                    c[inner.below(c.len())]
                } else {
                    c[k]
                };
                next.push(b.binary(op, from, v));
            }

            next
        });
        vals.extend(out);

        // Something between two loops, which may keep them apart.
        let at = b.int(Ty::I32, rng.below(16) as i64);
        let ptr = rng.pick(&ptrs);
        let skip = vals.len().saturating_sub(count);

        match rng.below(3) {
            0 => b.store(ptr, at, vals[skip + rng.below(count)]),
            1 => vals.push(b.load(Ty::I32, ptr, at)),
            _ => {}
        }
    }

    for (k, &v) in vals.iter().enumerate().take(32) {
        let at = b.int(Ty::I32, 32 + k as i64);
        b.store(ptrs[2], at, v);
    }

    b.finish()
}

/// Runs a kernel, and returns the memory.
fn run(f: &Func, seed: u64) -> Result<Vec<Vec<u8>>, Trap> {
    let mut rng = Rng(seed * 77 + 5);
    let mem = (0..3).map(|_| (0..COUNT * 4).map(|_| rng.below(256) as u8).collect());
    let mut m = Machine::new(mem.collect());

    let args = [
        Arg::Mem(0, 0),
        Arg::Mem(rng.below(2), 0),
        Arg::Mem(2, 0),
        Arg::Bits(rng.below(10) as u64),
    ];
    m.run(f, [1, 1, 1], &args)?;

    Ok(m.mem)
}

/// Returns how many values each loop carries.
fn loops(f: &Func) -> Vec<usize> {
    let mut out = Vec::new();

    f.walk(Blk::ENTRY, &mut |v| {
        if f.inst(v).op == Op::Loop {
            out.push(f.args(v).len() - 3);
        }
    });

    out
}

/// Optimizes a kernel for a CPU.
fn cpu(f: &Func) -> Func {
    verify(f).unwrap();
    let (g, _) = optimize(f, &kern::cpu(), Level::Balanced).unwrap();
    verify(&g).unwrap_or_else(|e| panic!("{e}\n{f}\n{g}"));

    g
}

#[test]
fn random_loops_keep_their_meaning() {
    let cases = std::env::var("YO_FUZZ").map_or(4000, |n| n.parse().unwrap());
    let (mut joined, mut split) = (0, 0);

    for seed in 0..cases {
        let f = random(seed);
        let g = cpu(&f);

        for input in 0..6 {
            let seed = seed * 31 + input;
            let a = run(&f, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{f}"));
            let b = run(&g, seed).unwrap_or_else(|e| panic!("{seed}: {e}\n{f}\n{g}"));

            assert_eq!(a, b, "seed {seed}\n{f}\n{g}");
        }

        let (before, after) = (loops(&simp(&f).0), loops(&g));
        joined += u64::from(after.len() < before.len());
        split += u64::from(after.len() > before.len());
    }

    // Both cases have to arise often.
    println!("{joined} kernels with joined loops, {split} with split ones");
    assert!(joined * 8 > cases && split * 8 > cases, "{joined} {split}");
}

/// Sums of `count` rows of `x`, each in a loop of its own, or all in one.
fn sums(count: usize, together: bool, store: bool) -> Vec<usize> {
    let (mut b, [x, _, y], n) = start();
    let [zero, one] = [0, 1].map(|v| b.int(Ty::I32, v));
    let rows: Vec<i64> = (0..count as i64).collect();
    let step = if together { count } else { 1 };

    for rows in rows.chunks(step) {
        let init = vec![zero; rows.len()];

        let out = b.for_loop([zero, n, one], &init, Flags::NONE, |b, i, c| {
            let mut next = Vec::new();

            for (&row, &sum) in rows.iter().zip(c) {
                let start = b.int(Ty::I32, 16 * row);
                let at = b.elem(Op::Add, &[i, start], Flags::NSW);
                let v = b.load(Ty::I32, x, at);
                next.push(b.binary(Op::Add, sum, v));
            }

            next
        });

        for (&row, v) in rows.iter().zip(out) {
            let at = b.int(Ty::I32, row);
            b.store(if store { x } else { y }, at, v);
        }
    }

    loops(&cpu(&b.finish()))
}

#[test]
fn loops_suit_the_registers() {
    // Those with one sum each are joined, as far as registers go.
    assert_eq!(sums(4, false, false), [4]);
    assert_eq!(sums(16, false, false), [12, 4]);

    // One with too many is split, and one that fits stays.
    assert_eq!(sums(12, true, false), [12]);
    assert_eq!(sums(16, true, false), [8, 8]);
    assert_eq!(sums(24, true, false), [12, 12]);
}

#[test]
fn writes_keep_loops_apart() {
    // Each loop reads what stands behind the one before.
    assert_eq!(sums(4, false, true), [1; 4]);
}
