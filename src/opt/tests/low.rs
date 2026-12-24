//! Versions, packing and lowering, against the interpretation of the original.

use yo_device::{Caps, Kind};
use yo_opt::{Level, Report, optimize};
use yo_yl::{
    Access, Arg, Builder, Flags, Func, Machine, Op, Param, ParamKind, Scalar, Ty, Val, verify,
};

fn cpu() -> Caps {
    Caps {
        name: "test".into(),
        kind: Kind::Cpu,
        vector_bits: 256,
        max_threads: 1,
        subgroups: (1, 1),
        shared_bytes: 0,
        f16: false,
        f64: true,
        small_ints: true,
        i64: true,
        atomic_f32: true,
        native_math: false,
        tag: String::new(),
    }
}

fn ptr(b: &mut Builder, name: &str, elem: Scalar) -> Val {
    let mut p = Param::ptr(name, elem, Access::ReadWrite);
    p.kind = ParamKind::Ptr {
        access: Access::ReadWrite,
        noalias: true,
        align: 64,
    };

    b.param(p)
}

/// Returns the type and the indices of `n` elements that belong to one group.
fn range(b: &mut Builder, n: u32) -> (Ty, Val) {
    let t = b.tile(Scalar::I32, &[n]);
    let i = b.group_id(0);
    let size = b.int(Ty::I32, i64::from(n));

    let base = b.elem(Op::Mul, &[i, size], Flags::NSW | Flags::NUW);
    let base = b.splat(base, t);
    let lane = b.iota(t);

    (t, b.elem(Op::Add, &[base, lane], Flags::NSW | Flags::NUW))
}

/// Checks that every level computes what the kernel itself does. Its arguments are
/// all buffers, then `rest`. Returns the fully optimized kernel.
fn compare(f: &Func, grid: u32, mem: &[Vec<u8>], rest: &[Arg]) -> (Func, Report) {
    verify(f).unwrap_or_else(|e| panic!("{e}\n{f}"));

    let mut args: Vec<Arg> = (0..mem.len()).map(|k| Arg::Mem(k, 0)).collect();
    args.extend_from_slice(rest);

    let run = |f: &Func| {
        let mut m = Machine::new(mem.to_vec());
        m.run(f, [grid, 1, 1], &args)
            .unwrap_or_else(|e| panic!("{e}\n{f}"));

        m.mem
    };

    let want = run(f);

    let [_, full] = [Level::None, Level::Full].map(|level| {
        let (g, report) = optimize(f, &cpu(), level).unwrap();
        verify(&g).unwrap_or_else(|e| panic!("{e}\n{f}\n{g}"));
        assert!(run(&g) == want, "{level:?}\n{f}\n{g}");

        (g, report)
    });

    full
}

/// Returns bytes that look random.
fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;

    (0..n)
        .map(|_| {
            x = x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(99);

            (x >> 33) as u8
        })
        .collect()
}

#[test]
fn bounds_get_a_version_without_masks() {
    for extent in [0u64, 1, 63, 64, 100, 128, 192] {
        let mut b = Builder::new("add");
        let x = ptr(&mut b, "x", Scalar::I32);
        let y = ptr(&mut b, "y", Scalar::I32);
        let n = b.param(Param::ranged("n", Scalar::I32, 0, i64::from(i32::MAX)));

        let (t, at) = range(&mut b, 64);
        let n = b.splat(n, t);
        let ok = b.binary(Op::Slt, at, n);

        let v = b.load_mask(t, x, at, ok);
        let v = b.binary(Op::Add, v, at);
        b.store_mask(y, at, v, ok);

        let bytes = extent as usize * 4;
        let mem = [noise(bytes, 1), noise(bytes, 2)];
        let (g, report) = compare(&b.finish(), 3, &mem, &[Arg::Bits(extent)]);

        assert!(report.versioned, "{g}");
        assert!(g.to_string().contains(": <8 x i32>"));
    }
}

#[test]
fn bounds_of_a_widened_offset_get_a_version() {
    let mut b = Builder::new("offset");
    let x = ptr(&mut b, "x", Scalar::I32);
    let offset = b.param(Param::scalar("offset", Scalar::I16));
    let n = b.param(Param::scalar("n", Scalar::I32));

    let t = b.tile(Scalar::I32, &[16]);
    let offset = b.splat(offset, t.with(Scalar::I16));
    let offset = b.cast(Op::Zext, offset, Scalar::I32);
    let lane = b.iota(t);
    let at = b.binary(Op::Add, lane, offset);

    let n = b.splat(n, t);
    let ok = b.binary(Op::Slt, at, n);
    let v = b.load_mask(t, x, at, ok);
    let v = b.binary(Op::Add, v, lane);
    b.store_mask(x, at, v, ok);

    let f = b.finish();

    for offset in [0, 3, 16, 17, 40] {
        let rest = [Arg::Bits(offset), Arg::Bits(32)];
        let (g, report) = compare(&f, 1, &[noise(32 * 4, 1)], &rest);

        assert!(report.versioned, "{g}");
    }
}

#[test]
fn narrow_elements_are_computed_in_words() {
    for (bits, ops) in [
        (1, vec![Op::And, Op::Xor, Op::Or]),
        (2, vec![Op::Add, Op::Xor]),
        (4, vec![Op::Add, Op::Sub, Op::And]),
    ] {
        let e = Scalar::int(bits);
        let mut b = Builder::new("narrow");
        let x = ptr(&mut b, "x", e);
        let y = ptr(&mut b, "y", e);

        let (t, at) = range(&mut b, 256);
        let mut v = b.load(t.with(e), x, at);
        let w = b.load(t.with(e), y, at);

        for op in ops {
            v = b.binary(op, v, w);
        }

        let c = b.int(t.with(e), 5);
        v = b.binary(Op::Xor, v, c);
        b.store(y, at, v);

        let bytes = 256 * 2 * bits as usize / 8;
        let mem = [noise(bytes, 3), noise(bytes, 4)];
        let (g, report) = compare(&b.finish(), 2, &mem, &[]);

        assert!(report.packed, "{g}");
        assert!(!g.to_string().contains(&format!("x i{bits}>")), "{g}");
    }
}

#[test]
fn ones_are_counted_in_words() {
    let mut b = Builder::new("count");
    let x = ptr(&mut b, "x", Scalar::BOOL);
    let y = ptr(&mut b, "y", Scalar::I32);

    let (t, at) = range(&mut b, 512);
    let v = b.load(t.with(Scalar::BOOL), x, at);
    let v = b.cast(Op::Zext, v, Scalar::I32);
    let s = b.reduce(Op::Add, v, 1);

    let i = b.group_id(0);
    b.store(y, i, s);

    let (g, report) = compare(&b.finish(), 2, &[noise(128, 9), vec![0; 8]], &[]);

    assert!(report.packed && g.to_string().contains("popcnt"), "{g}");
}

/// A kernel on narrow elements in rows: logic, choices, repeated rows, and sums of all
/// kinds. Some of its rows do not fill words.
fn narrow(seed: u64) -> Func {
    let mut state = seed * 0x9E37_79B9 + 7;
    let mut pick = |n: usize| {
        state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(99);

        (state >> 33) as usize % n
    };

    let bits = [1, 1, 2, 4][pick(4)];
    let e = Scalar::int(bits);
    let rows = [1, 2, 4][pick(3)];
    let cols = [32, 64, 16, 40, 24][pick(5)];

    let mut b = Builder::new("narrow");
    let x = ptr(&mut b, "x", e);
    let z = ptr(&mut b, "z", e);
    let out = ptr(&mut b, "out", Scalar::I32);
    let row = b.tile(Scalar::I32, &[1, cols]);
    let t = b.tile(Scalar::I32, &[rows, cols]);

    // The point has rows of its own, and one that it shares.
    let i = b.group_id(0);
    let size = b.int(Ty::I32, i64::from(rows * cols));
    let base = b.elem(Op::Mul, &[i, size], Flags::NSW | Flags::NUW);
    let start = b.splat(base, t);
    let lane = b.iota(t);
    let at = b.elem(Op::Add, &[start, lane], Flags::NSW | Flags::NUW);
    let shared = b.iota(row);

    let own = b.load(t.with(e), x, at);
    let one = b.load(row.with(e), x, shared);
    let one = b.broadcast(one, t);
    let some = b.int(t.with(e), 0b0110_1101);
    let mut vals = vec![own, one, some];

    for _ in 0..1 + pick(6) {
        let [p, q, r] = [0; 3].map(|_| vals[pick(vals.len())]);

        vals.push(match pick(9) {
            k @ 0..3 => b.binary([Op::And, Op::Or, Op::Xor][k], p, q),
            k @ 3..5 if bits > 1 => b.binary([Op::Add, Op::Sub][k - 3], p, q),
            k if bits > 1 => b.binary([Op::Or, Op::Sub][k % 2], q, r),
            8 => b.select(p, q, r),
            k => b.binary([Op::Eq, Op::Ne, Op::Ult, Op::Ule, Op::Eq][k - 3], p, q),
        });
    }

    let v = *vals.last().expect("it has values");
    b.store(z, at, v);

    let wide = match pick(3) {
        0 => b.cast(Op::Zext, v, Scalar::I32),
        1 => b.cast(Op::Sext, v, Scalar::I32),
        _ if bits > 1 => b.cast(Op::Sext, v, Scalar::I32),

        _ => {
            let (yes, no) = (b.int(t, 1), b.int(t, -1));
            b.select(v, yes, no)
        }
    };

    if pick(2) == 0 {
        let sum = b.reduce(Op::Add, wide, 3);
        b.store(out, i, sum);
    } else {
        let sums = b.reduce(Op::Add, wide, 2);
        let few = b.ty(sums);
        let size = b.int(Ty::I32, i64::from(rows));
        let base = b.binary(Op::Mul, i, size);
        let base = b.splat(base, few);
        let lane = b.iota(few);
        let at = b.binary(Op::Add, base, lane);
        b.store(out, at, sums);
    }

    b.finish()
}

#[test]
fn random_narrow_kernels_keep_their_meaning() {
    let count = std::env::var("YO_FUZZ").map_or(1000, |n| n.parse().unwrap());
    let mut packed = 0;

    for seed in 0..count {
        let f = narrow(seed);
        let mem = [noise(512, seed), vec![0; 512], vec![0; 64]];
        let (_, report) = compare(&f, 2, &mem, &[]);

        packed += u64::from(report.packed);
    }

    assert!(packed > count / 3, "{packed} of {count}");
}

#[test]
fn unaligned_narrow_elements_keep_their_neighbors() {
    for bits in [1, 2, 4] {
        let e = Scalar::int(bits);
        let mut b = Builder::new("odd");
        let x = ptr(&mut b, "x", e);
        let y = ptr(&mut b, "y", e);

        let (t, at) = range(&mut b, 12);
        let v = b.load(t.with(e), x, at);
        let three = b.int(t, 3);
        let to = b.binary(Op::Add, at, three);
        b.store(y, to, v);

        compare(&b.finish(), 3, &[noise(32, 5), noise(32, 6)], &[]);
    }
}

#[test]
fn small_floats_compute_in_single_precision() {
    for e in [Scalar::F16, Scalar::BF16] {
        let mut b = Builder::new("small");
        let x = ptr(&mut b, "x", e);
        let y = ptr(&mut b, "y", e);

        let (t, at) = range(&mut b, 32);
        let v = b.load(t.with(e), x, at);
        let w = b.load(t.with(e), y, at);

        let s = b.binary(Op::FAdd, v, w);
        let p = b.binary(Op::FMul, s, v);
        let c = b.binary(Op::FLt, p, w);
        let p = b.select(c, p, v);
        b.store(y, at, p);

        // Finite numbers only, as the bits of a NaN are free.
        let mut mem = [noise(64, 7), noise(64, 8)];

        for high in mem.iter_mut().flat_map(|m| m.iter_mut().skip(1).step_by(2)) {
            *high = *high & 0xBF & !0x30 | 0x10;
        }

        compare(&b.finish(), 1, &mem, &[]);
    }
}
