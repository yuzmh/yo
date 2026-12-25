//! Versions, packing and lowering, against the interpretation of the original.

use yo_device::{Caps, Kind};
use yo_opt::{Level, Report, lower, optimize, simp};
use yo_yl::{
    Access, Arg, Blk, Builder, Flags, Func, Machine, Op, Param, ParamKind, Scalar, Ty, Val, verify,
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

fn gpu() -> Caps {
    Caps {
        kind: Kind::Gpu,
        max_threads: 256,
        ..cpu()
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

    let [_, full] = [Level::None, Level::Balanced].map(|level| {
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
fn elements_of_a_byte_are_found_at_any_address() {
    // GPUs read whole words at multiples of their size, and these begin at an odd byte.
    for bits in [1, 2, 4] {
        let e = Scalar::int(bits);
        let mut b = Builder::new("odd");
        let x = b.param(Param::ptr("x", e, Access::ReadWrite));
        let i = b.group_id(0);

        let v = b.load(Ty::scalar(e), x, i);
        let one = b.int(Ty::scalar(e), 1);
        let v = b.binary(Op::Xor, v, one);
        b.store(x, i, v);

        let f = b.finish();
        let g = lower(&f, &gpu());

        g.walk(Blk::ENTRY, &mut |v| {
            if matches!(g.inst(v).op, Op::Load | Op::Atomic) {
                assert_eq!(g.ty(v), Ty::scalar(Scalar::I8), "{g}");
            }
        });

        let run = |f: &Func| {
            let mut m = Machine::new(vec![noise(8, 5)]);
            m.run(f, [7 * 8 / bits, 1, 1], &[Arg::Mem(0, 1)]).unwrap();

            m.mem
        };

        assert_eq!(run(&g), run(&f), "{g}");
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

/// Runs a kernel that fills its second buffer from the first, as it is and lowered.
/// Returns what the first element is that differs, and the lowered kernel.
fn lowered(f: &Func, caps: &Caps, vals: &[u8], out: usize) -> (Func, Option<usize>) {
    verify(f).unwrap_or_else(|e| panic!("{e}\n{f}"));

    let raw = lower(f, caps);
    let (g, _) = simp(&raw);

    let run = |f: &Func| {
        verify(f).unwrap_or_else(|e| panic!("{e}\n{f}"));

        let mut m = Machine::new(vec![vals.to_vec(), vec![0; out]]);
        m.run(f, [1, 1, 1], &[Arg::Mem(0, 0), Arg::Mem(1, 0)])
            .unwrap_or_else(|e| panic!("{e}\n{f}"));

        m.mem.remove(1)
    };

    let want = run(f);
    assert!(run(&raw) == run(&g));

    let bad = run(&g).iter().zip(&want).position(|(a, b)| a != b);

    (g, bad)
}

/// Returns the lower bytes of each number.
fn bytes(elem: Scalar, vals: &[u64]) -> Vec<u8> {
    let size = elem.bits() as usize / 8;

    vals.iter()
        .flat_map(|v| v.to_le_bytes()[..size].to_vec())
        .collect()
}

/// Divides all values by a constant in every way, with a limit if they have one.
fn check_quotients(elem: Scalar, d: u64, vals: &[u64], limit: Option<u64>) {
    let bits = elem.bits();
    let signed = |v: u64| (v << (64 - bits)) as i64 >> (64 - bits);
    let mask = elem.mask();

    let mut b = Builder::new("div");
    let x = ptr(&mut b, "x", elem);
    let y = ptr(&mut b, "y", elem);

    let count = vals.len() as u32;
    let t = b.tile(Scalar::I32, &[count]);
    let at = b.iota(t);
    let mut v = b.load(t.with(elem), x, at);
    let by = b.int(t.with(elem), d as i64);

    if let Some(limit) = limit {
        let limit = b.int(t.with(elem), limit as i64);
        v = b.binary(Op::UMin, v, limit);
    }

    let mut outs = Vec::new();

    // Numbers without a remainder.
    for (div, rem) in [(Op::UDiv, Op::URem), (Op::SDiv, Op::SRem)] {
        let r = b.binary(rem, v, by);
        let whole = b.binary(Op::Sub, v, r);

        outs.push(b.binary(div, v, by));
        outs.push(r);
        outs.push(b.elem(div, &[whole, by], Flags::EXACT));
    }

    // Comparisons need a remainder of their own, or else use the one above.
    for (rem, rest) in [
        (Op::URem, 0),
        (Op::SRem, 0),
        (Op::URem, 1),
        (Op::URem, d - 1),
    ] {
        for op in [Op::Eq, Op::Ne] {
            let r = b.binary(rem, v, by);
            let rest = b.int(t.with(elem), rest as i64);
            let c = b.binary(op, r, rest);
            outs.push(b.cast(Op::Zext, c, elem));
        }
    }

    let total = outs.len();

    for (k, v) in outs.into_iter().enumerate() {
        let first = b.int(t, (k * vals.len()) as i64);
        let at = b.binary(Op::Add, at, first);
        b.store(y, at, v);
    }

    // The least number has no quotient by -1.
    let vals: Vec<u64> = (vals.iter())
        .map(|&v| {
            let least = signed(v & mask) == signed(1 << (bits - 1));

            if signed(d) == -1 && least { 1 } else { v }
        })
        .collect();

    let size = bits as usize / 8;
    let out = total * vals.len() * size;
    let (g, bad) = lowered(&b.finish(), &gpu(), &bytes(elem, &vals), out);

    if let Some(at) = bad {
        let (k, at) = (at / size / vals.len(), at / size % vals.len());

        panic!("case {k} of {:x} by {d:x} in {elem}\n{g}", vals[at]);
    }
}

#[test]
fn bytes_are_divided_by_all_constants() {
    let vals: Vec<u64> = (0..256).collect();

    for d in 1..256 {
        check_quotients(Scalar::I8, d, &vals, None);
    }
}

/// Returns the numbers where a wrong factor shows first: around the multiples of the
/// divisor that are closest to the limits, and some others.
fn hard(elem: Scalar, d: u64, seed: u64) -> Vec<u64> {
    let mask = elem.mask();
    let half = mask >> 1;
    let size = d.min((!d + 1) & mask);
    let mut out = vec![0, 1, half, half + 1, mask];

    for d in [d, size] {
        for top in [mask, half, half + 1, 1 << (elem.bits() / 2)] {
            for k in 0..3 {
                let v = (top / d).wrapping_sub(k).wrapping_mul(d);
                out.extend([v.wrapping_sub(1), v, v.wrapping_add(1)]);
                out.extend([!v, v.wrapping_neg(), 1u64.wrapping_sub(v)]);
            }
        }
    }

    let noise = noise(32 * 8, seed);
    let words = noise.as_chunks().0.iter().map(|&w| u64::from_le_bytes(w));
    out.extend(words.enumerate().map(|(k, w)| w >> (k % 64)));

    for v in &mut out {
        *v &= mask;
    }

    out
}

#[test]
fn words_are_divided_by_constants() {
    for elem in [Scalar::I16, Scalar::I32, Scalar::I64] {
        let bits = elem.bits();
        let mask = elem.mask();

        // Small ones, those around powers of two, and others of all sizes.
        let mut all: Vec<u64> = (1..66).collect();
        all.extend([100, 125, 625, 641, 1000, 10_000, 28_672]);

        for k in 6..bits {
            all.extend([(1 << k) - 1, 1 << k, (1 << k) + 1, 3 << (k - 1)]);
        }

        let noise = noise(100 * 8, bits.into());
        let words = noise.as_chunks().0.iter().map(|&w| u64::from_le_bytes(w));
        all.extend(words.enumerate().map(|(k, w)| w >> (k as u32 % bits)));

        for d in all {
            for d in [d & mask, d.wrapping_neg() & mask] {
                if d != 0 {
                    check_quotients(elem, d, &hard(elem, d, d), None);
                }
            }
        }
    }
}

#[test]
fn known_limits_make_quotients_one_product() {
    for d in [3, 7, 11, 100, 641, 6700] {
        for limit in [255, 65_535, 1 << 20, i32::MAX as u64] {
            let mut vals = hard(Scalar::I32, d, d);
            vals.extend(vals.clone().iter().map(|v| v % (limit + 1)));
            vals.extend((0..4 * d).map(|k| limit - k % limit));

            check_quotients(Scalar::I32, d, &vals, Some(limit));
        }
    }

    let mut b = Builder::new("limit");
    let x = ptr(&mut b, "x", Scalar::I32);
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let mask = b.int(Ty::I32, 0xFFFF);
    let v = b.binary(Op::And, v, mask);
    let seven = b.int(Ty::I32, 7);
    let q = b.binary(Op::UDiv, v, seven);
    b.store(x, i, q);

    let (g, _) = simp(&lower(&b.finish(), &gpu()));
    let text = g.to_string();
    assert!(
        text.contains("mulhi_u") && !text.contains("shr") && !text.contains("sub"),
        "{text}"
    );
}

#[test]
fn carryless_products_are_made_of_others() {
    for elem in [Scalar::I8, Scalar::I16, Scalar::I32, Scalar::I64] {
        for op in [Op::ClMul, Op::ClMulHi] {
            let mut b = Builder::new("clmul");
            let x = ptr(&mut b, "x", elem);
            let y = ptr(&mut b, "y", elem);

            let t = b.tile(Scalar::I32, &[256]);
            let at = b.iota(t);
            let v = b.load(t.with(elem), x, at);
            let last = b.int(t, 255);
            let back = b.binary(Op::Sub, last, at);
            let w = b.load(t.with(elem), x, back);
            let out = b.binary(op, v, w);
            b.store(y, at, out);

            let size = elem.bits() as usize / 8;
            let mut vals = noise(256 * size, 21);
            vals[..4 * size].fill(0xFF);
            vals[252 * size..].fill(0xFF);

            let (g, bad) = lowered(&b.finish(), &gpu(), &vals, 256 * size);
            assert_eq!(bad, None, "{op:?} of {elem}\n{g}");
            assert_eq!(count(&g, op) == 0, elem.bits() > 8, "{g}");
        }
    }
}

#[test]
fn lanes_are_chosen_and_packed_without_memory() {
    for lanes in [4, 8, 16, 32, 64] {
        for elem in [Scalar::I8, Scalar::I32] {
            for op in [Op::Lookup, Op::Compress] {
                let mut b = Builder::new("lanes");
                let x = ptr(&mut b, "x", elem);
                let y = ptr(&mut b, "y", elem);
                let ty = Ty::vector(elem, lanes);

                let i = b.group_id(0);
                let size = b.int(Ty::I32, lanes.into());
                let at = b.binary(Op::Mul, i, size);
                let next = b.binary(Op::Add, at, size);
                let v = b.load(ty, x, at);
                let w = b.load(ty, x, next);

                let out = if op == Op::Lookup {
                    let last = b.int(ty, i64::from(lanes) - 1);
                    let index = b.binary(Op::And, w, last);
                    b.lookup(v, index)
                } else {
                    let half = b.int(ty, 100);
                    let keep = b.binary(Op::Slt, w, half);
                    b.compress(v, keep)
                };
                b.store(y, at, out);

                let bytes = (lanes * elem.bits() / 8) as usize;
                let (g, bad) = lowered(&b.finish(), &gpu(), &noise(2 * bytes, 4), bytes);
                assert_eq!(bad, None, "{op:?} of {lanes} {elem}\n{g}");

                let is_weak = op == Op::Compress || lanes > 4 && bytes > 8;
                assert_eq!(count(&g, op) == 0, is_weak, "{g}");
            }
        }
    }
}

/// Returns how often an operation stands in a kernel, whatever its type.
fn count(f: &Func, op: Op) -> usize {
    let mut out = 0;
    f.walk(Blk::ENTRY, &mut |v| out += usize::from(f.inst(v).op == op));

    out
}

/// Lowers a kernel for a GPU that replaces a number by what `body` makes of it.
fn divided(body: impl FnOnce(&mut Builder, Val) -> Val) -> Func {
    let mut b = Builder::new("div");
    let x = ptr(&mut b, "x", Scalar::I32);
    let i = b.group_id(0);

    let v = b.load(Ty::I32, x, i);
    let out = body(&mut b, v);
    let out = b.resize(out, false, Scalar::I32);
    b.store(x, i, out);

    lower(&b.finish(), &gpu())
}

#[test]
fn divisions_that_llvm_does_as_well_stay() {
    let by = |op, d, flags| {
        divided(move |b, v| {
            let d = b.int(Ty::I32, d);
            b.elem(op, &[v, d], flags)
        })
    };

    for op in [Op::UDiv, Op::SDiv, Op::URem, Op::SRem] {
        assert_eq!(count(&by(op, 7, Flags::NONE), op), 0);
        assert_eq!(count(&by(op, 16, Flags::NONE), op), 1);
    }

    for op in [Op::UDiv, Op::SDiv] {
        assert_eq!(count(&by(op, 7, Flags::EXACT), op), 1);
    }

    // A comparison decides with one product, but not for all remainders with a sign.
    for (op, rest, stays) in [
        (Op::URem, 0, 1),
        (Op::URem, 2, 1),
        (Op::SRem, 0, 1),
        (Op::SRem, 2, 0),
    ] {
        let f = divided(|b, v| {
            let (d, rest) = (b.int(Ty::I32, 7), b.int(Ty::I32, rest));
            let r = b.binary(op, v, d);
            let c = b.binary(Op::Eq, r, rest);

            b.cast(Op::Zext, c, Scalar::I32)
        });

        assert_eq!(count(&f, op), stays, "{f}");
    }
}

#[test]
fn quotients_take_few_operations() {
    // A product, a shift for the sign, and a difference.
    let f = divided(|b, v| {
        let three = b.int(Ty::I32, 3);
        b.binary(Op::SDiv, v, three)
    });
    let (f, _) = simp(&f);

    assert_eq!(count(&f, Op::AShr), 1, "{f}");
    assert_eq!(count(&f, Op::Add), 0, "{f}");

    // Numbers that fit into 32 bits are divided there.
    for op in [Op::UDiv, Op::SDiv, Op::URem, Op::SRem] {
        let cast = if matches!(op, Op::UDiv | Op::URem) {
            Op::Zext
        } else {
            Op::Sext
        };

        let f = divided(|b, v| {
            let v = b.cast(cast, v, Scalar::I64);
            let seven = b.int(Ty::I64, 7);
            b.binary(op, v, seven)
        });

        f.walk(Blk::ENTRY, &mut |v| {
            let inst = f.inst(v);
            let is_wide = matches!(inst.op, Op::MulHiU | Op::MulHiS) && inst.ty == Ty::I64;
            assert!(!is_wide, "{f}");
        });
    }
}

#[test]
fn processors_keep_divisions() {
    let mut b = Builder::new("keep");
    let x = ptr(&mut b, "x", Scalar::I32);
    let i = b.group_id(0);
    let seven = b.int(Ty::I32, 7);
    let q = b.binary(Op::UDiv, i, seven);
    b.store(x, i, q);

    assert!(lower(&b.finish(), &cpu()).to_string().contains("udiv"));
}

/// Checks that an operation on numbers of type `from` gives small floats that are
/// rounded once.
fn check_rounding(op: Op, from: Scalar, to: Scalar, vals: &[u64]) {
    let mut b = Builder::new("round");
    let x = ptr(&mut b, "x", from);
    let y = ptr(&mut b, "y", to);

    let count = vals.len() / op.arity();
    let t = b.tile(Scalar::I32, &[count as u32]);
    let lane = b.iota(t);

    let args: Vec<Val> = (0..op.arity())
        .map(|k| {
            let first = b.int(t, (k * count) as i64);
            let at = b.binary(Op::Add, lane, first);

            b.load(t.with(from), x, at)
        })
        .collect();

    let v = if op == Op::Fma {
        b.elem(op, &args, Flags::NONE)
    } else {
        b.cast(op, args[0], to)
    };

    b.store(y, lane, v);

    let (g, bad) = lowered(&b.finish(), &cpu(), &bytes(from, vals), count * 2);

    if let Some(at) = bad {
        let args: Vec<u64> = (0..op.arity()).map(|k| vals[at / 2 + k * count]).collect();

        panic!("{op:?} of {args:x?} from {from} to {to}\n{g}");
    }
}

#[test]
fn conversions_to_small_floats_round_once() {
    // Numbers half way between two small ones, a little more, and a little less.
    let mut reals: Vec<f64> = vec![0.0, -0.0, f64::INFINITY, f64::MAX, f64::MIN_POSITIVE];

    for (digits, exps) in [(11, -26..18), (8, -136..130)] {
        for e in exps {
            for k in [0, 1, 2, 3, (1 << digits) - 1] {
                let v = (f64::from((2 << digits) + 2 * k + 1)) * 2f64.powi(e - digits);

                for tiny in [0.0, 2f64.powi(-52), 2f64.powi(-26), 2f64.powi(-25)] {
                    reals.extend([v * (1.0 + tiny), -v * (1.0 - tiny)]);
                }
            }
        }
    }

    let bits: Vec<u64> = reals.iter().map(|v| v.to_bits()).collect();

    for to in [Scalar::F16, Scalar::BF16] {
        for part in bits.chunks(4096) {
            check_rounding(Op::FCast, Scalar::F64, to, part);
        }
    }

    for from in [Scalar::I8, Scalar::I16, Scalar::I32, Scalar::I64] {
        let mask = from.mask();
        let mut ints = vec![0, 1, mask, mask >> 1, (mask >> 1) + 1];

        for e in 0..from.bits() {
            for k in [0, 1, 2, 126, 127] {
                let v = (257u64 + 2 * k) << e >> 8;

                for v in [v.wrapping_sub(1), v, v + 1] {
                    ints.extend([v & mask, v.wrapping_neg() & mask]);
                }
            }
        }

        for to in [Scalar::F16, Scalar::BF16] {
            for op in [Op::SToF, Op::UToF] {
                check_rounding(op, from, to, &ints);
            }
        }
    }
}

#[test]
fn fused_operations_of_small_floats_round_once() {
    for (elem, one, digits) in [(Scalar::F16, 0x3C00u64, 10), (Scalar::BF16, 0x3F80, 7)] {
        let sign = 1u64 << 15;
        let infinity = 0x7FFF & !((1 << digits) - 1);
        let mut all: [Vec<u64>; 3] = Default::default();

        let mut add = |vals: [u64; 3]| {
            for (to, v) in all.iter_mut().zip(vals) {
                to.push(v);
            }
        };

        // Products around the middle between two numbers, and tiny summands.
        for k in 0..1 << digits {
            let a = one + k;
            let b = one + (k * 37 + 1) % (1 << digits);
            let step = 1 << digits;

            for c in [0, 1, one - 14 * step, one - 11 * step, one + 13 * step] {
                add([a, b, c]);
                add([a, b, c | sign]);
                add([a | sign, b, c]);
                add([a, one + (1 << (digits - 1)), c]);
                add([a, c, one | k & 1]);
            }
        }

        // Any others that are finite.
        let noise = noise(3 * 2 * 8192, 11);

        for v in noise.as_chunks::<6>().0 {
            let v = [0, 2, 4].map(|k| u64::from(v[k]) | u64::from(v[k + 1]) << 8);

            if v.iter().all(|v| v & infinity != infinity) {
                add(v);
            }
        }

        let count = all[0].len();

        for first in (0..count).step_by(2048) {
            let last = (first + 2048).min(count);
            let part = all.each_ref().map(|v| &v[first..last]).concat();
            check_rounding(Op::Fma, elem, elem, &part);
        }
    }
}
