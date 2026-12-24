//! Versions, packing and lowering, against the interpretation of the original.

use yo_device::{Caps, Kind};
use yo_opt::{Level, optimize};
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

/// The elements of a tile that this group owns.
fn range(b: &mut Builder, n: u32) -> (Ty, Val) {
    let t = b.tile(Scalar::I32, &[n]);
    let i = b.group_id(0);
    let size = b.int(Ty::I32, i64::from(n));
    let base = b.elem(Op::Mul, &[i, size], Flags::NSW | Flags::NUW);
    let base = b.splat(base, t);
    let lane = b.iota(t);
    (t, b.elem(Op::Add, &[base, lane], Flags::NSW | Flags::NUW))
}

fn compare(f: &Func, grid: u32, mem: &[Vec<u8>], rest: &[Arg]) -> (Func, yo_opt::Report) {
    verify(f).unwrap_or_else(|e| panic!("{e}\n{f}"));
    let run = |f: &Func| {
        let mut args: Vec<Arg> = (0..mem.len()).map(|k| Arg::Mem(k, 0)).collect();
        args.extend_from_slice(rest);
        let mut m = Machine::new(mem.to_vec());
        m.run(f, [grid, 1, 1], &args)
            .unwrap_or_else(|e| panic!("{e}\n{f}"));
        m.mem
    };
    let want = run(f);
    let mut out = None;
    for level in [Level::None, Level::Full] {
        let (g, report) = optimize(f, &cpu(), level).unwrap();
        verify(&g).unwrap_or_else(|e| panic!("{e}\n{f}\n{g}"));
        assert!(run(&g) == want, "{level:?}\n{f}\n{g}");
        out = Some((g, report));
    }
    out.unwrap()
}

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
        let f = b.finish();
        let bytes = extent as usize * 4;
        let mem = [noise(bytes, 1), noise(bytes, 2)];
        let (g, report) = compare(&f, 3, &mem, &[Arg::Bits(extent)]);
        assert!(report.versioned, "{g}");
        assert!(g.to_string().contains(": <8 x i32>"));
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
        for m in &mut mem {
            m.iter_mut()
                .skip(1)
                .step_by(2)
                .for_each(|b| *b = *b & 0xBF & !0x30 | 0x10);
        }
        compare(&b.finish(), 1, &mem, &[]);
    }
}
