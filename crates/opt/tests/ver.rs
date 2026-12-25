//! Kernels that check bounds, at each end of an array.

#[path = "../benches/kern/mod.rs"]
#[allow(dead_code, reason = "only the devices are used here")]
mod kern;

use yo_opt::{Level, optimize};
use yo_yl::{Access, Arg, Blk, Builder, Func, Machine, Op, Param, Scalar, Trap, Ty, verify};

/// The elements of each group.
const SIZE: u32 = 16;

/// `y[at] = x[at + by] + 1` where `at` is less than the extent, which is no positive number
/// if a test passes such a one. With `total`, the kernel writes the sum as well.
fn kernel(signed: bool, by: i64, total: bool) -> Func {
    let mut b = Builder::new("bounds");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I32, Access::ReadWrite));
    let n = b.param(Param::scalar("n", Scalar::I32));
    let start = b.param(Param::scalar("start", Scalar::I32));

    let t = b.tile(Scalar::I32, &[SIZE]);
    let (group, size) = (b.group_id(0), b.int(Ty::I32, i64::from(SIZE)));
    let base = b.binary(Op::Mul, group, size);
    let base = b.binary(Op::Add, base, start);
    let (base, lane) = (b.splat(base, t), b.iota(t));
    let at = b.binary(Op::Add, base, lane);

    let less = if signed { Op::Slt } else { Op::Ult };
    let end = b.splat(n, t);
    let by = b.int(t, by);
    let from = b.binary(Op::Add, at, by);

    let mask = b.binary(Op::Ult, from, end);
    let v = b.load_mask(t, x, from, mask);
    let one = b.int(t, 1);
    let v = b.binary(Op::Add, v, one);

    // A signed comparison alone would let a negative index pass.
    let zero = b.int(t, 0);
    let mask = b.binary(less, at, end);
    let above = b.binary(Op::Sle, zero, at);
    let mask = if signed {
        b.binary(Op::And, mask, above)
    } else {
        mask
    };
    b.store_mask(y, at, v, mask);

    if total {
        let sum = b.reduce(Op::Add, v, 1);
        let last = b.int(Ty::I32, 79);
        b.store(y, last, sum);
    }

    b.finish()
}

fn run(f: &Func, n: i32, start: i32) -> Result<Vec<Vec<u8>>, Trap> {
    let mem = [3, 5].map(|by| (0..80 * 4).map(|k| (k * by % 251) as u8).collect());
    let mut m = Machine::new(mem.into());

    let args = [
        Arg::Mem(0, 0),
        Arg::Mem(1, 0),
        Arg::Bits(u64::from(n as u32)),
        Arg::Bits(u64::from(start as u32)),
    ];
    m.run(f, [4, 1, 1], &args)?;

    Ok(m.mem)
}

#[test]
fn versions_agree_at_every_extent() {
    let near = i32::MAX - 20;

    for (signed, by, total) in [
        (false, 0, false),
        (false, 1, false),
        (false, -1, true),
        (true, 0, false),
        (true, 0, true),
    ] {
        let f = kernel(signed, by, total);
        verify(&f).unwrap();
        let (g, _) = optimize(&f, &kern::cpu(), Level::Balanced).unwrap();

        for n in [0, 1, 15, 16, 17, 31, 40, 63, 64, 70, -1, i32::MIN] {
            for start in [0, 3, 64, 200, -16, -5, near, i32::MIN] {
                // Some groups would write outside.
                let Ok(want) = run(&f, n, start) else {
                    continue;
                };

                let got = run(&g, n, start).unwrap_or_else(|e| panic!("{n} {start}: {e}\n{g}"));
                assert_eq!(got, want, "{signed} {by} {total}, {n} from {start}\n{g}");
            }
        }
    }
}

#[test]
fn groups_beyond_the_end_do_nothing() {
    let ifs = |total| {
        let (f, _) = optimize(&kernel(false, 0, total), &kern::cpu(), Level::Balanced).unwrap();

        let mut out = 0;
        f.walk(Blk::ENTRY, &mut |v| {
            out += u32::from(f.inst(v).op == Op::If)
        });

        out
    };

    // A kernel with another effect has to run in any case.
    assert_eq!(ifs(false), 2);
    assert_eq!(ifs(true), 1);
}
