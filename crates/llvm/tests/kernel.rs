//! Memory, atomics, control flow, and what LLVM is told about a kernel.

mod jit;

use jit::{compare, noise};
use yo_yl::{
    Access, Builder, Flags, Func, Inst, Op, Param, ParamKind, Scalar, Space, Ty, Val, verify,
};

fn ptr(b: &mut Builder, name: &str, elem: Scalar) -> Val {
    b.param(Param::ptr(name, elem, Access::ReadWrite))
}

/// The first element of the vector that a grid point owns.
fn start(b: &mut Builder, lanes: u32) -> Val {
    let i = b.group_id(0);
    let n = b.int(Ty::I32, i64::from(lanes));

    b.elem(Op::Mul, &[i, n], Flags::NSW | Flags::NUW)
}

/// Reads and writes contiguous or scattered elements, all or some of them.
fn copy(elem: Scalar, lanes: u32, scattered: bool, masked: bool) -> Func {
    let mut b = Builder::new("copy");
    let x = ptr(&mut b, "x", elem);
    let y = ptr(&mut b, "y", elem);
    let ty = Ty::vector(elem, lanes);
    let ints = ty.with(Scalar::I32);

    let first = start(&mut b, lanes);
    let all = b.splat(first, ints);
    let lane = b.iota(ints);
    let forward = b.binary(Op::Add, all, lane);
    let last = b.int(ints, i64::from(lanes) - 1);
    let back = b.binary(Op::Sub, last, lane);
    let back = b.binary(Op::Add, all, back);

    let (from, to) = if scattered {
        (back, forward)
    } else {
        (first, first)
    };
    let three = b.int(ints, 3);
    let mask = b.binary(Op::And, forward, three);
    let mask = b.binary(Op::Ne, mask, three);

    let v = if masked {
        b.load_mask(ty, x, from, mask)
    } else {
        b.load(ty, x, from)
    };
    if masked {
        b.store_mask(y, to, v, mask);
    } else {
        b.store(y, to, v);
    }

    b.finish()
}

#[test]
fn loads_and_stores_agree() {
    let types = [
        Scalar::I8,
        Scalar::I16,
        Scalar::I32,
        Scalar::I64,
        Scalar::F16,
        Scalar::BF16,
        Scalar::F32,
        Scalar::F64,
    ];

    for elem in types {
        for lanes in [1, 4, 8] {
            for form in 0..4 {
                let f = copy(elem, lanes, form & 1 == 1, form & 2 == 2);
                let mem = [noise(3 * 8 * 8, 1), noise(3 * 8 * 8, 2)];
                compare(&f, [3, 1, 1], &mem, &[]);
            }
        }
    }
}

#[test]
fn whole_bytes_of_narrow_elements_agree() {
    for (bits, lanes) in [
        (1, 8),
        (1, 32),
        (1, 64),
        (2, 4),
        (2, 16),
        (4, 2),
        (4, 32),
        (4, 6),
    ] {
        let f = copy(Scalar::int(bits), lanes, false, false);
        compare(&f, [5, 1, 1], &[noise(80, 3), noise(80, 4)], &[]);
    }
}

#[test]
fn parts_of_bytes_are_refused() {
    let ctx = llvr::Context::new();
    for (bits, lanes, masked) in [(1, 1, false), (1, 7, false), (4, 8, true), (12, 1, false)] {
        let f = copy(Scalar::int(bits), lanes, false, masked);
        assert!(yo_llvm::translate(&ctx, &f, "").is_err());
    }
}

/// Local memory of any element type, on the stack or outside of it.
#[test]
fn private_memory_agrees() {
    let types = [1, 4, 12, 16, 32].map(Scalar::int);
    for elem in types.into_iter().chain([Scalar::BF16, Scalar::F32]) {
        for count in [8, 40_000] {
            for lanes in [1, 8] {
                let mut b = Builder::new("local");
                let x = ptr(&mut b, "x", Scalar::I32);
                let small = b.alloc(Space::Private, Scalar::I32, 8);
                let own = b.alloc(Space::Private, elem, count);

                let ty = Ty::vector(elem, lanes);
                let at = start(&mut b, lanes);
                let v = b.load(ty.with(Scalar::I32), x, at);
                let narrow = Scalar::int(elem.bits());
                let w = b.cast(Op::Trunc, v, narrow);
                let w = b.cast(Op::Bitcast, w, elem);
                let end = b.int(Ty::I32, i64::from(count - lanes));
                let zero = b.int(Ty::I32, 0);
                b.store(own, end, w);
                b.store(small, zero, v);

                let w = b.load(ty, own, end);
                let w = b.cast(Op::Bitcast, w, narrow);
                let w = b.resize(w, true, Scalar::I32);
                let u = b.load(ty.with(Scalar::I32), small, zero);
                let w = b.binary(Op::Xor, w, u);
                b.store(x, at, w);

                let f = b.finish();
                assert_eq!(yo_llvm::scratch(&f) > 0, count > 8 && elem.bits() >= 1);
                compare(&f, [4, 1, 1], &[noise(128, 5)], &[]);
            }
        }
    }
}

/// Every grid point changes the same few elements.
#[test]
fn atomics_agree() {
    use Op::*;

    let ints = [Select, Add, Mul, And, Or, Xor, UMin, UMax, SMin, SMax];
    let reals = [Select, FAdd, FMul, FMin, FMax];
    let types = [
        Scalar::I8,
        Scalar::I16,
        Scalar::I32,
        Scalar::I64,
        Scalar::F32,
        Scalar::F64,
    ];

    for elem in types {
        let ops = if elem.is_int() { &ints[..] } else { &reals[..] };
        for &op in ops {
            for lanes in [1, 4] {
                let ty = Ty::vector(elem, lanes);
                let mut b = Builder::new("atomic");
                let x = ptr(&mut b, "x", elem);
                let y = ptr(&mut b, "y", elem);
                let z = ptr(&mut b, "z", elem);
                let at = start(&mut b, lanes);
                let v = b.load(ty, y, at);
                let zero = b.int(Ty::I32, 0);
                let inst = Inst::new(Atomic, ty, &[x, zero, v]).with_sub(op as u8);
                let old = b.push(inst);
                b.store(z, at, old);

                // Small whole numbers, so that no rounding depends on the order.
                let mut c = Builder::new("");
                let bytes = elem.bits() as usize / 8;
                let mem: Vec<u8> = (0..16)
                    .flat_map(|k| {
                        let v = k * 7 % 11 - 5;
                        let ty = Ty::scalar(elem);
                        let v = if elem.is_int() {
                            c.int(ty, v)
                        } else {
                            c.real(ty, v as f64)
                        };
                        c.func().bits(v).unwrap().to_le_bytes()[..bytes].to_vec()
                    })
                    .collect();
                compare(
                    &b.finish(),
                    [3, 1, 1],
                    &[mem.clone(), mem.clone(), mem],
                    &[],
                );
            }
        }
    }
}

#[test]
fn compare_and_exchange_agrees() {
    for elem in [Scalar::I32, Scalar::F32] {
        let mut b = Builder::new("cas");
        let x = ptr(&mut b, "x", elem);
        let y = ptr(&mut b, "y", elem);
        let i = b.group_id(0);
        let zero = b.int(Ty::I32, 0);
        let new = b.load(Ty::scalar(elem), y, i);
        let old = b.bits(Ty::scalar(elem), 0x0101_0101);
        let inst = (b.func_mut()).make(Op::Cas, Ty::scalar(elem), &[x, zero, old, new]);
        let was = b.push(inst);
        b.store(y, i, was);
        compare(&b.finish(), [3, 1, 1], &[vec![1; 4], noise(12, 8)], &[]);
    }
}

/// Counts with bounds and steps for which the counter comes close to its limits.
#[test]
fn loops_agree() {
    let bounds = [-128i64, -127, -1, 0, 1, 5, 126, 127];

    for constant in [false, true] {
        let mut b = Builder::new("count");
        let y = ptr(&mut b, "y", Scalar::I32);
        let i8 = Ty::scalar(Scalar::I8);
        let given = ["lo", "hi", "step"].map(|n| b.param(Param::ranged(n, Scalar::I8, -128, 127)));
        let zero = b.int(Ty::I32, 0);
        let one = b.int(Ty::I32, 1);
        let step = if constant { b.int(i8, 1) } else { given[2] };

        let init = [zero, one];
        let out = b.for_loop([given[0], given[1], step], &init, Flags::NONE, |b, k, c| {
            let k = b.cast(Op::Sext, k, Scalar::I32);
            let sum = b.binary(Op::Add, c[0], k);
            let mix = b.binary(Op::Mul, c[1], sum);
            // The second takes the old value of the first.
            vec![sum, b.binary(Op::Add, mix, c[0])]
        });
        for (k, v) in out.into_iter().enumerate() {
            let at = b.int(Ty::I32, k as i64);
            b.store(y, at, v);
        }
        let f = b.finish();

        for lo in bounds {
            for hi in bounds {
                for step in [1, 3, 127] {
                    if (lo + hi + step) % 3 == 0 {
                        let args = [lo, hi, step].map(|v| v as u64 & 0xFF);
                        compare(&f, [1, 1, 1], &[vec![0; 8]], &args);
                    }
                }
            }
        }
    }
}

/// Loops and conditions inside of each other, with values that cross them.
#[test]
fn nested_flow_agrees() {
    let mut b = Builder::new("nest");
    let x = ptr(&mut b, "x", Scalar::I32);
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let [zero, one, four, big] = [0, 1, 4, 1000].map(|c| b.int(Ty::I32, c));

    let out = b.repeat(&[v, zero], |b, c| {
        let odd = b.binary(Op::And, c[0], one);
        let odd = b.binary(Op::Ne, odd, zero);
        let next = b.branch(
            odd,
            |b| {
                let (v, n) = (c[0], c[1]);
                b.for_loop([zero, four, one], &[v, n], Flags::PARALLEL, |b, k, c| {
                    let v = b.binary(Op::Add, c[0], k);
                    vec![c[1], v]
                })
            },
            |b| {
                let half = b.binary(Op::LShr, c[0], one);
                vec![half, c[1]]
            },
        );
        let n = b.binary(Op::Add, next[1], one);
        let more = b.binary(Op::Ult, n, big);
        let some = b.binary(Op::Ne, next[0], zero);

        (b.binary(Op::And, more, some), vec![next[0], n])
    });
    let sum = b.binary(Op::Add, out[0], out[1]);
    b.store(x, i, sum);

    compare(&b.finish(), [16, 1, 1], &[noise(64, 3)], &[]);
}

#[test]
fn grid_points_know_their_place() {
    let mut b = Builder::new("place");
    let y = ptr(&mut b, "y", Scalar::I32);
    let id = [0, 1, 2].map(|k| b.group_id(k));
    let grid = [0, 1, 2].map(|k| b.grid(k));
    let row = b.binary(Op::Mul, id[2], grid[1]);
    let row = b.binary(Op::Add, row, id[1]);
    let at = b.binary(Op::Mul, row, grid[0]);
    let at = b.binary(Op::Add, at, id[0]);
    let v = b.binary(Op::Mul, at, grid[2]);
    b.store(y, at, v);

    compare(&b.finish(), [5, 3, 2], &[vec![0; 120]], &[]);
}

/// Numbers arrive with garbage above their width.
#[test]
fn numbers_are_unpacked() {
    for elem in [
        Scalar::BOOL,
        Scalar::I8,
        Scalar::F16,
        Scalar::BF16,
        Scalar::F32,
        Scalar::F64,
    ] {
        let mut b = Builder::new("number");
        let y = ptr(&mut b, "y", Scalar::I64);
        let v = b.param(Param::scalar("v", elem));
        let v = b.cast(Op::Bitcast, v, Scalar::int(elem.bits()));
        let v = b.resize(v, false, Scalar::I64);
        let zero = b.int(Ty::I32, 0);
        b.store(y, zero, v);

        compare(
            &b.finish(),
            [1, 1, 1],
            &[vec![0; 8]],
            &[0xDEAD_BEEF_1234_5671],
        );
    }
}

#[test]
fn llvm_learns_every_promise() {
    let mut b = Builder::new("promise");
    let kind = |access| ParamKind::Ptr {
        access,
        noalias: true,
        align: 64,
    };
    let mut x = Param::ptr("x", Scalar::F32, Access::Read);
    x.kind = kind(Access::Read);
    let mut y = Param::ptr("y", Scalar::F32, Access::Write);
    y.kind = kind(Access::Write);
    let (x, y) = (b.param(x), b.param(y));
    let n = b.param(Param::ranged("n", Scalar::I32, 4, 100));

    let i = b.group_id(0);
    let sixteen = b.int(Ty::I32, 16);
    let at = b.elem(Op::Mul, &[i, sixteen], Flags::NSW | Flags::NUW);
    let one = b.int(Ty::I32, 1);
    let next = b.elem(Op::Or, &[at, one], Flags::DISJOINT);
    let half = b.elem(Op::LShr, &[at, one], Flags::EXACT);
    let ty = Ty::vector(Scalar::F32, 8);
    let v = b.load(ty, x, at);
    let [zero, step] = [0, 1].map(|c| b.int(Ty::I32, c));
    let out = b.for_loop([zero, n, step], &[v], Flags::PARALLEL, |b, k, c| {
        let k = b.binary(Op::Add, k, half);
        let w = b.push(Inst::new(Op::Load, ty, &[x, k]).with_flags(Flags::INVARIANT));
        vec![b.elem(Op::FAdd, &[c[0], w], Flags::FAST)]
    });
    let w = b.elem(Op::FMul, &[out[0], v], Flags::CONTRACT | Flags::NSZ);
    b.store(y, next, w);

    let f = b.finish();
    verify(&f).unwrap();
    let text = jit::text(&f);
    for want in [
        "ptr noalias noundef nonnull readonly align 64",
        "ptr noalias noundef nonnull writeonly align 64",
        "i32 noundef range(i32 4, 101)",
        "mul nuw nsw i32",
        "or disjoint i32",
        "lshr exact i32",
        "zext nneg i32",
        "getelementptr inbounds nuw float",
        "load <8 x float>, ptr %",
        "align 64, !llvm.access.group",
        "!noundef",
        "!invariant.load",
        "fadd nnan ninf nsz arcp contract afn <8 x float>",
        "fmul nsz contract <8 x float>",
        "!llvm.access.group",
        "!\"llvm.loop.parallel_accesses\"",
        "!\"llvm.loop.mustprogress\"",
        "willreturn",
    ] {
        assert!(text.contains(want), "no `{want}` in\n{text}");
    }
}
