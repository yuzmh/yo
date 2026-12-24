//! Whole kernels, against the interpreter.

mod run;

use std::thread;

use run::{Rng, compare, compile, device, flushed, interpret, is_too_large, launch};
use yo_device::Device;
use yo_opt::{Level, optimize};
use yo_vulkan::Vulkan;
use yo_yl::{
    Access, Builder, Flags, Func, Inst, Op, Param, ParamKind, Scalar, Space, Ty, Val, verify,
};

const I32: Scalar = Scalar::I32;

fn ptr(b: &mut Builder, name: &str, elem: Scalar) -> Val {
    b.param(Param::ptr(name, elem, Access::ReadWrite))
}

/// Runs a kernel that needs no lowering.
fn direct(device: &Vulkan, f: &Func, grid: [u32; 3], mem: &[Vec<u8>], rest: &[u64]) {
    let want = interpret(f, grid, mem, rest);
    let code = compile(device, f);
    let got = launch(device, &*code, grid, mem, rest);

    assert!(got == want, "{f}\n{got:?}\n{want:?}");
}

fn ints(vals: impl IntoIterator<Item = i32>) -> Vec<u8> {
    vals.into_iter().flat_map(i32::to_le_bytes).collect()
}

fn floats(vals: impl IntoIterator<Item = f32>) -> Vec<u8> {
    vals.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn to_floats(bytes: &[u8]) -> Vec<f32> {
    let (words, _) = bytes.as_chunks();

    words.iter().map(|&w| f32::from_le_bytes(w)).collect()
}

/// The indices of a tile whose elements belong to this point of the grid.
fn range(b: &mut Builder, dims: &[u32]) -> (Ty, Val) {
    let t = b.tile(I32, dims);
    let i = b.group_id(0);
    let size = b.int(Ty::I32, i64::from(dims.iter().product::<u32>()));
    let base = b.elem(Op::Mul, &[i, size], Flags::NSW | Flags::NUW);
    let base = b.splat(base, t);
    let lane = b.iota(t);

    (t, b.elem(Op::Add, &[base, lane], Flags::NSW | Flags::NUW))
}

#[test]
fn grids_of_any_shape_run_every_point_once() {
    let Some(device) = device() else { return };
    let mut b = Builder::new("grid");
    let x = ptr(&mut b, "x", I32);
    let [i, j, k] = [0, 1, 2].map(|d| b.group_id(d));
    let [w, h] = [0, 1].map(|d| b.grid(d));
    let at = b.binary(Op::Mul, k, h);
    let at = b.binary(Op::Add, at, j);
    let at = b.binary(Op::Mul, at, w);
    let at = b.binary(Op::Add, at, i);
    let old = b.load(Ty::I32, x, at);
    let new = b.binary(Op::Add, old, at);
    b.store(x, at, new);
    let f = b.finish();
    let code = compile(device, &f);

    for grid in [
        [1, 1, 1],
        [1, 100, 1],
        [65, 1, 1],
        [3, 5, 7],
        [1, 1, 70],
        [9, 9, 1],
        [1, 9, 17],
        [70, 2, 3],
    ] {
        let mem = [ints(
            (0..grid.iter().product::<u32>()).map(|k| k as i32 * 3),
        )];
        let want = interpret(&f, grid, &mem, &[]);
        assert_eq!(launch(device, &*code, grid, &mem, &[]), want, "{grid:?}");
    }
}

#[test]
fn numbers_of_all_types_are_arguments() {
    let Some(device) = device() else { return };
    let types = [
        Scalar::BOOL,
        Scalar::int(5),
        Scalar::I8,
        Scalar::I16,
        I32,
        Scalar::I64,
        Scalar::F16,
        Scalar::BF16,
        Scalar::F32,
        Scalar::F64,
    ];

    // The longer list does not fit into push constants.
    for copies in [1, 5] {
        let mut b = Builder::new("args");
        let x = ptr(&mut b, "x", Scalar::I64);
        let elems = types.repeat(copies);
        let params: Vec<Val> = (elems.iter())
            .map(|&e| b.param(Param::scalar("p", e)))
            .collect();

        for (k, (&p, e)) in params.iter().zip(&elems).enumerate() {
            let v = b.cast(Op::Bitcast, p, Scalar::int(e.bits()));
            let v = b.resize(v, false, Scalar::I64);
            let at = b.int(Ty::I32, k as i64);
            b.store(x, at, v);
        }

        let mut rng = Rng(9);
        let rest: Vec<u64> = (elems.iter())
            .map(|e| match *e {
                Scalar::F16 => 0x3555,
                Scalar::F64 => 1.7f64.to_bits(),
                Scalar::F32 => u64::from(0.3f32.to_bits()),
                e => rng.next() & e.mask(),
            })
            .collect();
        direct(
            device,
            &b.finish(),
            [1, 1, 1],
            &[vec![0; elems.len() * 8]],
            &rest,
        );
    }
}

#[test]
fn loops_count_as_the_interpreter_does() {
    let Some(device) = device() else { return };
    let cases: [(Scalar, i64, i64, i64); 9] = [
        (I32, 0, 10, 1),
        (I32, 5, 5, 1),
        (I32, 7, 3, 2),
        (I32, -9, 8, 3),
        (I32, i64::from(i32::MAX) - 7, i64::from(i32::MAX), 5),
        (I32, i64::from(i32::MIN), i64::from(i32::MIN) + 9, 4),
        (Scalar::I8, -128, 127, 100),
        (Scalar::I8, 120, 127, 1),
        (Scalar::I64, i64::MAX - 10, i64::MAX, 3),
    ];

    let all = cases.iter().flat_map(|&case| [(case, false), (case, true)]);

    for ((elem, lo, hi, step), known) in all {
        let mut b = Builder::new("loop");
        let x = ptr(&mut b, "x", Scalar::I64);
        // Bounds that the driver cannot see, or that the backend knows.
        let params = [(); 3].map(|()| b.param(Param::scalar("n", elem)));
        let bounds = if known {
            [lo, hi, step].map(|v| b.int(Ty::scalar(elem), v))
        } else {
            params
        };
        let init = b.int(Ty::I64, 1);
        let out = b.for_loop(bounds, &[init, init], Flags::NONE, |b, i, c| {
            let i = b.resize(i, true, Scalar::I64);
            let k = b.int(Ty::I64, 31);
            let v = b.binary(Op::Mul, c[0], k);
            vec![b.binary(Op::Add, v, i), c[0]]
        });

        for (k, v) in out.into_iter().enumerate() {
            let at = b.int(Ty::I32, k as i64);
            b.store(x, at, v);
        }

        let rest = [lo, hi, step].map(|v| v as u64 & elem.mask());
        direct(device, &b.finish(), [1, 1, 1], &[vec![0; 16]], &rest);
    }
}

#[test]
fn repeated_blocks_carry_values() {
    let Some(device) = device() else { return };
    let mut b = Builder::new("collatz");
    let x = ptr(&mut b, "x", I32);
    let i = b.group_id(0);
    let one = b.int(Ty::I32, 1);
    let zero = b.int(Ty::I32, 0);
    let start = b.binary(Op::Add, i, one);
    let out = b.repeat(&[start, zero], |b, c| {
        let [half, triple] = [2, 3].map(|n| b.int(Ty::I32, n));
        let odd = b.binary(Op::And, c[0], one);
        let odd = b.binary(Op::Ne, odd, zero);
        let next = b.branch(
            odd,
            |b| {
                let v = b.binary(Op::Mul, c[0], triple);
                vec![b.binary(Op::Add, v, one)]
            },
            |b| vec![b.binary(Op::UDiv, c[0], half)],
        );
        let count = b.binary(Op::Add, c[1], one);
        let go = b.binary(Op::Ult, one, next[0]);
        (go, vec![next[0], count])
    });
    b.store(x, i, out[1]);

    direct(device, &b.finish(), [200, 1, 1], &[vec![0; 800]], &[]);
}

#[test]
fn vectors_and_masks_reach_memory() {
    let Some(device) = device() else { return };
    let mut rng = Rng(4);

    for elem in [
        Scalar::I8,
        Scalar::I16,
        I32,
        Scalar::I64,
        Scalar::F16,
        Scalar::BF16,
        Scalar::F32,
        Scalar::F64,
    ] {
        let mut b = Builder::new("vector");
        let (x, y) = (ptr(&mut b, "x", elem), ptr(&mut b, "y", elem));
        let ty = Ty::vector(elem, 7);
        let index = ty.with(I32);
        let i = b.group_id(0);
        let seven = b.int(Ty::I32, 7);
        let base = b.binary(Op::Mul, i, seven);

        let near = b.load(ty, x, base);
        let lane = b.iota(index);
        let bases = b.splat(base, index);

        let six = b.int(index, 6);
        let back = b.binary(Op::Sub, six, lane);
        let back = b.binary(Op::Add, bases, back);

        let two = b.int(index, 2);
        let mask = b.binary(Op::And, back, two);
        let mask = b.binary(Op::Ne, mask, two);

        let far = b.load_mask(ty, x, back, mask);
        let v = b.select(mask, far, near);

        let first = b.push(Inst::new(Op::Extract, Ty::scalar(elem), &[near]).with_imm(3));
        let v = b.push(Inst::new(Op::Insert, ty, &[v, first]).with_imm(5));

        b.store_mask(y, back, v, mask);
        b.store(x, base, v);

        let bytes = 7 * 9 * elem.bits() as usize / 8;
        // Small bytes make no NaN, whose bits may change.
        let mem = [(); 2].map(|()| rng.bytes(bytes).iter().map(|v| v & 0x3F).collect());
        direct(device, &b.finish(), [9, 1, 1], &mem, &[]);
    }
}

/// An address inside of a buffer leads to elements on both sides.
#[test]
fn indices_below_zero_reach_back() {
    let Some(device) = device() else { return };
    let mut b = Builder::new("back");
    let x = ptr(&mut b, "x", I32);
    let i = b.group_id(0);
    let ten = b.int(Ty::I32, 10);
    let at = b.binary(Op::Sub, i, ten);
    let v = b.load(Ty::I32, x, at);
    let v = b.binary(Op::Add, v, i);
    b.store(x, at, v);

    let code = compile(device, &b.finish());
    let mem = device.alloc(80).unwrap();
    device.write(mem, 0, &ints(0..20)).unwrap();
    device.launch(&*code, [20, 1, 1], &[mem.addr + 40]).unwrap();
    let mut out = vec![0; 80];
    device.read(mem, 0, &mut out).unwrap();
    assert_eq!(out, ints((0..20).map(|k| 2 * k)));
    device.free(mem);
}

const MONOIDS: &[Op] = &[
    Op::Add,
    Op::Mul,
    Op::And,
    Op::Or,
    Op::Xor,
    Op::UMin,
    Op::UMax,
    Op::SMin,
    Op::SMax,
    Op::Select,
    Op::FAdd,
    Op::FMul,
    Op::FMin,
    Op::FMax,
];

#[test]
fn atomics_lose_nothing() {
    let Some(device) = device() else { return };

    for elem in [
        Scalar::I8,
        Scalar::I16,
        I32,
        Scalar::I64,
        Scalar::F16,
        Scalar::BF16,
        Scalar::F32,
        Scalar::F64,
    ] {
        for &op in MONOIDS {
            if op != Op::Select && op.has(yo_yl::Class::FLOAT) != elem.is_float() {
                continue;
            }

            let mut b = Builder::new("atomic");
            let x = ptr(&mut b, "x", elem);
            let i = b.group_id(0);
            let (five, three) = (b.int(Ty::I32, 5), b.int(Ty::I32, 3));

            // Many threads meet at five elements, with small whole numbers.
            let at = b.binary(Op::URem, i, five);
            let v = b.binary(Op::URem, at, three);

            let one = b.int(Ty::I32, 1);
            let v = b.binary(Op::Add, v, one);

            let v = if elem == Scalar::BF16 {
                // The upper half of single precision.
                let v = b.cast(Op::UToF, v, Scalar::F32);
                let v = b.cast(Op::Bitcast, v, I32);
                let sixteen = b.int(Ty::I32, 16);
                let v = b.binary(Op::LShr, v, sixteen);
                let v = b.cast(Op::Trunc, v, Scalar::I16);

                b.cast(Op::Bitcast, v, elem)
            } else if elem.is_float() {
                b.cast(Op::UToF, v, elem)
            } else {
                b.resize(v, false, elem)
            };

            b.push(Inst::new(Op::Atomic, Ty::scalar(elem), &[x, at, v]).with_sub(op as u8));

            // Products of many numbers above 1 leave the range of floats.
            let n = if op == Op::FMul { 15 } else { 1000 };
            let one = yo_yl::eval(Op::UToF, I32, elem, &[1]).unwrap_or(1);
            let start = if elem.is_float() { one } else { 1 };

            let size = elem.bits() as usize / 8;
            let mem = [start.to_le_bytes()[..size].repeat(6)];
            direct(device, &b.finish(), [n, 1, 1], &mem, &[]);
        }
    }
}

#[test]
fn a_pointer_that_reads_sees_what_another_writes() {
    let Some(device) = device() else { return };

    let mut b = Builder::new("chain");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I32, Access::Write));

    let i = b.group_id(0);
    let one = b.int(Ty::I32, 1);
    let bounds = [0, 5, 1].map(|k| b.int(Ty::I32, k));

    b.for_loop(bounds, &[], Flags::NONE, |b, _, _| {
        let old = b.load(Ty::I32, x, i);
        let new = b.binary(Op::Add, old, one);
        b.store(y, i, new);

        vec![]
    });

    let f = b.finish();

    for level in [Level::None, Level::Balanced] {
        let (g, _) = optimize(&f, device.caps(), level).unwrap();
        let code = compile(device, &g);

        let mem = device.alloc(16).unwrap();
        device.write(mem, 0, &ints([0, 10, 20, 30])).unwrap();
        device
            .launch(&*code, [4, 1, 1], &[mem.addr, mem.addr])
            .unwrap();

        let mut out = [0; 16];
        device.read(mem, 0, &mut out).unwrap();
        device.free(mem);

        assert_eq!(out[..], ints([5, 15, 25, 35]), "{level:?}\n{g}");
    }
}

#[test]
fn exchanges_only_take_what_they_expect() {
    let Some(device) = device() else { return };

    for elem in [Scalar::I8, I32, Scalar::I64, Scalar::F32] {
        let mut b = Builder::new("cas");
        let mut param = Param::ptr("x", elem, Access::ReadWrite);

        if let ParamKind::Ptr { align, .. } = &mut param.kind {
            *align = 8;
        }

        let (x, y) = (b.param(param), ptr(&mut b, "y", elem));
        let i = b.group_id(0);

        let old = b.bits(Ty::scalar(elem), 3);
        let new = b.bits(Ty::scalar(elem), 9);
        let args = [x, i, old, new];

        let cas = b.func_mut().make(Op::Cas, Ty::scalar(elem), &args);
        let seen = b.push(cas);
        b.store(y, i, seen);

        let size = elem.bits() as usize / 8;
        let x: Vec<u8> = (0..100u64)
            .flat_map(|k| (k % 4).to_le_bytes()[..size].to_vec())
            .collect();
        let y = vec![0; x.len()];
        direct(device, &b.finish(), [100, 1, 1], &[x, y], &[]);
    }
}

/// A kernel whose threads pass numbers to each other through shared memory.
#[test]
fn groups_share_memory_across_barriers() {
    let Some(device) = device() else { return };
    let threads = 128;

    for elem in [
        Scalar::BOOL,
        Scalar::int(4),
        Scalar::I8,
        Scalar::I16,
        I32,
        Scalar::I64,
        Scalar::F16,
        Scalar::F32,
        Scalar::F64,
    ] {
        let mut b = Builder::new("rotate");
        let y = ptr(&mut b, "y", Scalar::I64);
        b.func_mut().threads = threads;
        let shared = b.alloc(Space::Shared, elem, threads);
        let count = b.alloc(Space::Shared, I32, 1);
        let lid = b.push(Inst::new(Op::LocalId, Ty::I32, &[]));
        let group = b.group_id(0);
        let v = b.binary(Op::Add, lid, group);

        let v = if elem.is_float() {
            b.cast(Op::UToF, v, elem)
        } else {
            b.resize(v, false, elem)
        };

        b.store(shared, lid, v);
        let zero = b.int(Ty::I32, 0);
        let first = b.binary(Op::Eq, lid, zero);
        b.branch(
            first,
            |b| {
                b.store(count, zero, zero);
                vec![]
            },
            |_| vec![],
        );
        b.push(Inst::new(Op::Barrier, Ty::VOID, &[]));

        // The next thread, and the sum of all numbers.
        let one = b.int(Ty::I32, 1);
        let last = b.int(Ty::I32, i64::from(threads) - 1);
        let next = b.binary(Op::Add, lid, one);
        let next = b.binary(Op::And, next, last);

        let got = b.load(Ty::scalar(elem), shared, next);

        let sum = Inst::new(Op::Atomic, Ty::I32, &[count, zero, lid]);
        b.push(sum.with_sub(Op::Add as u8));
        b.push(Inst::new(Op::Barrier, Ty::VOID, &[]));

        let sum = b.load(Ty::I32, count, zero);

        let got = b.cast(Op::Bitcast, got, Scalar::int(elem.bits()));
        let got = b.resize(got, false, Scalar::I64);
        let sum = b.resize(sum, false, Scalar::I64);
        let got = b.binary(Op::Add, got, sum);

        let size = b.int(Ty::I32, i64::from(threads));
        let at = b.binary(Op::Mul, group, size);
        let at = b.binary(Op::Add, at, lid);
        b.store(y, at, got);

        let f = b.finish();
        verify(&f).unwrap();

        let code = compile(device, &f);
        let n = threads as usize * 3;
        let out = launch(device, &*code, [3, 1, 1], &[vec![0; n * 8]], &[]);

        for (k, c) in out[0].as_chunks().0.iter().enumerate() {
            let k = k as u32;
            let v = (k % threads + 1) % threads + k / threads;

            let bits = if elem.is_float() {
                yo_yl::eval(Op::UToF, I32, elem, &[u64::from(v)]).unwrap()
            } else {
                u64::from(v) & elem.mask()
            };

            let want = bits + u64::from(threads * (threads - 1) / 2);
            assert_eq!(u64::from_le_bytes(*c), want, "{k}\n{f}");
        }
    }
}

/// Kernels whose elements are widths from 1 to many subgroups.
#[test]
fn sums_over_any_number_of_threads() {
    let Some(device) = device() else { return };
    let mut rng = Rng(12);

    for n in [
        1, 2, 3, 31, 32, 33, 63, 64, 65, 100, 128, 200, 256, 1000, 2048,
    ] {
        for (elem, ops) in [
            (I32, vec![Op::Add, Op::Xor, Op::UMin, Op::SMax, Op::Mul]),
            (Scalar::I64, vec![Op::Add, Op::SMin]),
            (Scalar::I8, vec![Op::Add, Op::SMin, Op::UMax]),
            (Scalar::F32, vec![Op::FAdd, Op::FMin, Op::FMax]),
            (Scalar::F16, vec![Op::FMin, Op::FMax]),
        ] {
            let mut b = Builder::new("reduce");
            let x = ptr(&mut b, "x", elem);
            let (t, at) = range(&mut b, &[n]);
            let v = b.load(t.with(elem), x, at);
            let out = ptrs_after(&mut b, v, &ops);
            let group = b.group_id(0);

            for (k, v) in out.into_iter().enumerate() {
                // The results follow the elements.
                let base = b.int(Ty::I32, i64::from(3 * n) + 3 * k as i64);
                let at = b.binary(Op::Add, base, group);
                b.store(x, at, v);
            }

            // Whole numbers, so that the order of a sum does not matter.
            let count = 3 * (n as usize + ops.len());
            let size = elem.bits() as usize / 8;
            let mem = (0..count)
                .flat_map(|_| {
                    let v = rng.next() >> 58;
                    let bits = if elem.is_float() {
                        yo_yl::eval(Op::UToF, I32, elem, &[v]).unwrap()
                    } else {
                        v
                    };

                    bits.to_le_bytes()[..size].to_vec()
                })
                .collect();

            let f = b.finish();

            if !is_too_large(device, &f) {
                compare(device, &f, [3, 1, 1], &[mem], &[]);
            }
        }
    }
}

fn ptrs_after(b: &mut Builder, v: Val, ops: &[Op]) -> Vec<Val> {
    ops.iter().map(|&op| b.reduce(op, v, 1)).collect()
}

/// Minimum and maximum order the zeros, and ignore NaN.
#[test]
fn extremes_of_special_numbers() {
    let Some(device) = device() else { return };
    let nan = f32::NAN;
    let rows: [&[f32]; 6] = [
        &[0.0, -0.0],
        &[nan],
        &[nan, 5.0, -3.0],
        &[f32::INFINITY, nan, -0.0, 0.0],
        &[f32::NEG_INFINITY, 1e-45, -1e-45],
        &[1e-45, nan, 2e-45],
    ];

    for row in rows {
        for op in [Op::FMin, Op::FMax] {
            let mut b = Builder::new("extreme");
            let x = ptr(&mut b, "x", Scalar::F32);
            let y = ptr(&mut b, "y", Scalar::F32);
            let (t, at) = range(&mut b, &[64]);
            let v = b.load(t.with(Scalar::F32), x, at);
            let v = b.reduce(op, v, 1);
            let zero = b.int(Ty::I32, 0);
            b.store(y, zero, v);

            let f = b.finish();
            let mem = [floats((0..64).map(|k| row[k * 7 % row.len()])), vec![0; 4]];

            let want = to_floats(&interpret(&f, [1, 1, 1], &mem, &[])[1])[0];
            let (g, _) = yo_opt::optimize(&f, device.caps(), yo_opt::Level::Balanced).unwrap();
            let code = compile(device, &g);
            let got = to_floats(&launch(device, &*code, [1, 1, 1], &mem, &[])[1])[0];

            let bits = [got, want].map(|v| match device.keeps_denormals(Scalar::F32) {
                true => u64::from(v.to_bits()),
                false => flushed(Scalar::F32, u64::from(v.to_bits())),
            });

            let same = bits[0] == bits[1] || got.is_nan() && want.is_nan();
            assert!(same, "{op:?} of {row:?} is {want}, not {got}");
        }
    }
}

fn permute(b: &mut Builder, v: Val, order: &[u32]) -> Val {
    let ty = b.ty(v);
    let dims = b.func().shape(ty).dims().to_vec();
    let to: Vec<u32> = order.iter().map(|&k| dims[k as usize]).collect();
    let to = b.tile(ty.elem(), &to);
    let axes = order.iter().enumerate();
    let imm = axes.fold(0, |c, (k, a)| c | a << (4 * k));

    b.push(Inst::new(Op::Permute, to, &[v]).with_imm(imm))
}

/// A kernel on tiles, with everything that moves elements between threads.
fn random(seed: u64) -> (Func, u32) {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A) + 11);
    let mut b = Builder::new("tiles");
    let rows = rng.pick(&[1, 2, 3, 4, 8, 16]);
    let cols = rng.pick(&[1, 2, 5, 8, 11, 16, 40, 64]);
    let n = rows * cols;

    let x = b.param(Param::ptr("x", I32, Access::Read));
    let y = ptr(&mut b, "y", I32);
    let (t, at) = range(&mut b, &[rows, cols]);
    let lane = b.iota(t);
    let first = b.load(t, x, at);
    let mut vals = vec![lane, first];

    for _ in 0..2 + rng.below(9) {
        let (v, w) = (rng.pick(&vals), rng.pick(&vals));
        let new = match rng.below(14) {
            0 => {
                let s = b.reduce(rng.pick(&[Op::Add, Op::Xor, Op::SMax]), v, 3);
                b.splat(s, t)
            }

            1 => {
                let r = b.reduce(rng.pick(&[Op::Add, Op::UMin]), v, 1);
                b.broadcast(r, t)
            }

            2 => {
                let r = b.reduce(Op::Add, v, 2);
                let column = b.tile(I32, &[rows, 1]);
                let r = b.push(Inst::new(Op::Reshape, column, &[r]));
                b.broadcast(r, t)
            }

            3 => {
                let p = permute(&mut b, v, &[1, 0]);
                b.push(Inst::new(Op::Reshape, t, &[p]))
            }

            4 => b.push(Inst::new(Op::Scan, t, &[v]).with_sub(Op::Add as u8)),

            5 => {
                b.store(y, at, v);
                b.load(t, y, at)
            }

            6 => {
                // Reads the elements backwards.
                let end = b.int(t, i64::from(n) - 1);
                let twice = b.binary(Op::Add, lane, lane);
                let back = b.binary(Op::Add, at, end);
                let back = b.binary(Op::Sub, back, twice);
                b.load(t, rng.pick(&[x, y]), back)
            }

            7 => {
                let c = b.binary(Op::Slt, v, w);
                let z = b.load_mask(t, x, at, c);
                b.select(c, z, v)
            }

            8 => {
                let bounds = [0, 3, 1].map(|k| b.int(Ty::I32, k));
                b.for_loop(bounds, &[v], Flags::NONE, |b, k, c| {
                    let k = b.splat(k, t);
                    let s = b.binary(Op::Mul, c[0], w);
                    vec![b.binary(Op::Add, s, k)]
                })[0]
            }

            9 => {
                let s = b.reduce(Op::Add, v, 3);
                let zero = b.int(Ty::I32, 0);
                let c = b.binary(Op::Slt, s, zero);
                b.branch(c, |_| vec![w], |b| vec![b.binary(Op::Xor, v, w)])[0]
            }

            10 => {
                let c = b.binary(Op::Ult, w, v);
                b.store_mask(y, at, v, c);
                b.load(t, y, at)
            }

            11 => {
                let eight = b.int(t, 8);
                let v = b.binary(Op::LShr, v, eight);
                b.binary(Op::UMin, v, w)
            }

            k => b.binary([Op::Add, Op::Mul][k - 12], v, w),
        };

        vals.push(new);
    }

    b.store(y, at, *vals.last().expect("there are some"));

    (b.finish(), n)
}

#[test]
fn random_kernels_on_tiles() {
    let Some(device) = device() else { return };
    let count = std::env::var("YO_FUZZ").map_or(300, |n| n.parse().unwrap());
    let from = std::env::var("YO_SEED").map_or(0, |n| n.parse().unwrap());

    thread::scope(|s| {
        for part in 0..4 {
            s.spawn(move || {
                for seed in (from + part..from + count).step_by(4) {
                    let (f, n) = random(seed);
                    let bytes = n as usize * 3 * 4;
                    let mem = [Rng(seed + 5).bytes(bytes), vec![7; bytes]];
                    println!("seed {seed}");

                    let is_carried = yo_opt::distribute(&f, device.caps())
                        .is_err_and(|e| e.0.contains("carries"));

                    if !is_carried && !is_too_large(device, &f) {
                        compare(device, &f, [3, 1, 1], &mem, &[]);
                    }
                }
            });
        }
    });
}

/// A kernel on numbers of several types, with nested blocks.
///
/// With `zeros`, quotients may have a divisor of zero. The driver llvmpipe gives 0 for those
/// whose divisor it finds to be the constant 0, also in a shader of `glslc`, where infinity
/// is right.
fn random_numbers(seed: u64, zeros: bool) -> Func {
    let mut rng = Rng(seed * 0x9E37_79B9 + 5);
    let mut b = Builder::new("numbers");
    let (x, y) = (ptr(&mut b, "x", I32), ptr(&mut b, "y", I32));
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let mut vals = vec![i, v];
    grow(&mut b, &mut rng, &mut vals, 2, zeros);

    let mut out = i;
    for &v in vals.iter().rev().take(6) {
        out = b.binary(Op::Xor, out, v);
    }

    b.store(y, i, out);

    b.finish()
}

/// Adds words that follow from `vals`, through other types and inner blocks.
fn grow(b: &mut Builder, rng: &mut Rng, vals: &mut Vec<Val>, depth: usize, zeros: bool) {
    for _ in 0..3 + rng.below(5) {
        let (v, w) = (rng.pick(vals), rng.pick(vals));
        let new = match rng.below(if depth == 0 { 6 } else { 9 }) {
            0 | 1 => {
                let elem = Scalar::int(rng.pick(&[1, 3, 8, 16, 24, 32, 48, 64]));
                let [p, q] = [v, w].map(|v| b.resize(v, true, elem));
                let op = rng.pick(&[
                    Op::Add,
                    Op::Sub,
                    Op::Mul,
                    Op::MulHiU,
                    Op::MulHiS,
                    Op::And,
                    Op::Or,
                    Op::Xor,
                    Op::UMin,
                    Op::SMax,
                    Op::SAddSat,
                    Op::USubSat,
                ]);
                let out = b.binary(op, p, q);
                b.resize(out, rng.below(2) == 0, I32)
            }

            2 => {
                let op = rng.pick(&[Op::Popcnt, Op::Clz, Op::Ctz, Op::BitRev]);
                b.unary(op, v)
            }

            3 => {
                let c = b.binary(rng.pick(&[Op::Slt, Op::Ule, Op::Eq]), v, w);
                b.select(c, w, v)
            }

            4 => {
                // Whole numbers that single precision holds exactly.
                let mask = b.int(Ty::I32, 0xFFF);
                let [p, q] = [v, w].map(|v| {
                    let v = b.binary(Op::And, v, mask);
                    b.cast(Op::SToF, v, Scalar::F32)
                });
                let op = rng.pick(&[Op::FAdd, Op::FMul, Op::FMax, Op::FSub, Op::FDiv]);

                let q = if op == Op::FDiv && !zeros {
                    let one = b.real(Ty::F32, 1.0);
                    b.binary(Op::FMax, q, one)
                } else {
                    q
                };

                let out = b.binary(op, p, q);
                b.cast(Op::FToS, out, I32)
            }

            5 => {
                let elem = Scalar::int(rng.pick(&[8, 32]));
                let slots = b.alloc(Space::Private, elem, 4);
                let three = b.int(Ty::I32, 3);

                for k in 0..4 {
                    let k = b.int(Ty::I32, k);
                    let v = b.binary(Op::Add, v, k);
                    let v = b.resize(v, false, elem);
                    b.store(slots, k, v);
                }

                let at = b.binary(Op::And, w, three);
                let out = b.load(Ty::scalar(elem), slots, at);
                b.resize(out, true, I32)
            }

            6 => {
                let bounds = [0, rng.below(5) as i64, 1 + rng.below(2) as i64];
                let bounds = bounds.map(|k| b.int(Ty::I32, k));
                b.for_loop(bounds, &[v, w], Flags::NONE, |b, k, c| {
                    let mut inner = vals.clone();
                    inner.extend([k, c[0], c[1]]);
                    grow(b, rng, &mut inner, depth - 1, zeros);
                    vec![inner[inner.len() - 1], c[0]]
                })[0]
            }

            7 => {
                let c = b.binary(Op::Slt, v, w);
                let mut other = Rng(rng.next());
                let (mut p, mut q) = (vals.clone(), vals.clone());
                b.branch(
                    c,
                    |b| {
                        grow(b, rng, &mut p, depth - 1, zeros);
                        vec![p[p.len() - 1]]
                    },
                    |b| {
                        grow(b, &mut other, &mut q, depth - 1, zeros);
                        vec![q[q.len() - 1]]
                    },
                )[0]
            }

            _ => {
                let limit = b.int(Ty::I32, rng.below(6) as i64);
                let (zero, one) = (b.int(Ty::I32, 0), b.int(Ty::I32, 1));
                b.repeat(&[zero, v], |b, c| {
                    let mut inner = vals.clone();
                    inner.extend(c);
                    grow(b, rng, &mut inner, depth - 1, zeros);
                    let next = b.binary(Op::Add, c[0], one);
                    let go = b.binary(Op::Slt, next, limit);
                    (go, vec![next, inner[inner.len() - 1]])
                })[1]
            }
        };

        vals.push(new);
    }
}

#[test]
fn random_kernels_on_numbers() {
    let Some(device) = device() else { return };
    let count = std::env::var("YO_FUZZ").map_or(200, |n| n.parse().unwrap());
    let zeros = !device.caps().name.contains("llvmpipe");

    thread::scope(|s| {
        for part in 0..4 {
            s.spawn(move || {
                for seed in (part..count).step_by(4) {
                    let f = random_numbers(seed, zeros);
                    let mem = [Rng(seed + 5).bytes(400), vec![0; 400]];
                    println!("seed {seed}");
                    compare(device, &f, [100, 1, 1], &mem, &[]);
                }
            });
        }
    });
}

/// Functions, from the driver and from polynomials.
#[test]
fn functions_are_close() {
    let Some(device) = device() else { return };
    let xs: Vec<f32> = (0..4000).map(|k| (k as f32 - 2000.0) / 40.0).collect();
    type Exact = fn(f64) -> f64;

    let cases: [(Op, Exact); 8] = [
        (Op::Exp, f64::exp),
        (Op::Exp2, f64::exp2),
        (Op::Log, f64::ln),
        (Op::Log2, f64::log2),
        (Op::Sin, f64::sin),
        (Op::Cos, f64::cos),
        (Op::Tanh, f64::tanh),
        (Op::Pow, |x| x.powf(1.5)),
    ];

    // Vulkan only asks for eleven digits of a sine.
    for (flags, share) in [(Flags::NONE, 2e-7), (Flags::AFN, 5e-4)] {
        for (op, exact) in cases {
            let mut b = Builder::new("function");
            let x = ptr(&mut b, "x", Scalar::F32);
            let i = b.group_id(0);
            let v = b.load(Ty::F32, x, i);
            let power = b.real(Ty::F32, 1.5);
            let args = [v, power];
            let v = b.elem(op, &args[..op.arity()], flags);
            b.store(x, i, v);
            let (f, _) = yo_opt::optimize(&b.finish(), device.caps(), Default::default()).unwrap();

            let code = compile(device, &f);
            let grid = [xs.len() as u32, 1, 1];
            let out = launch(device, &*code, grid, &[floats(xs.iter().copied())], &[]);
            // The error of a power grows with the logarithm.
            let share = if op == Op::Pow { 5e-6 } else { share };

            for (&x, y) in xs.iter().zip(to_floats(&out[0])) {
                let want = exact(f64::from(x));
                let error = (f64::from(y) - want).abs();
                let ok = want.is_nan() && y.is_nan()
                    || error <= share * want.abs().max(1.0)
                    || f64::from(y) == want
                    || want.abs() > 3.4e38 && y.is_infinite();
                assert!(ok, "{op:?} {flags:?} of {x} is {want}, not {y}\n{f}");
            }
        }
    }
}

#[test]
fn powers_have_the_special_cases_of_ieee() {
    let Some(device) = device() else { return };
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let vals = [
        0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 2.5, inf, -inf, nan, 1e9,
    ];
    let pairs: Vec<(f32, f32)> = (vals.iter()).flat_map(|&x| vals.map(|y| (x, y))).collect();

    let mut b = Builder::new("pow");
    let (x, y) = (ptr(&mut b, "x", Scalar::F32), ptr(&mut b, "y", Scalar::F32));
    let i = b.group_id(0);
    let (v, w) = (b.load(Ty::F32, x, i), b.load(Ty::F32, y, i));
    let v = b.binary(Op::Pow, v, w);
    b.store(x, i, v);

    let code = compile(device, &b.finish());
    let mem = [
        floats(pairs.iter().map(|p| p.0)),
        floats(pairs.iter().map(|p| p.1)),
    ];
    let out = launch(device, &*code, [pairs.len() as u32, 1, 1], &mem, &[]);

    for (&(x, y), got) in pairs.iter().zip(to_floats(&out[0])) {
        let want = x.powf(y);
        let near = (got - want).abs() <= 1e-5 * want.abs();
        let same = got == want && got.is_sign_negative() == want.is_sign_negative();
        assert!(
            same || near || got.is_nan() && want.is_nan(),
            "{x}^{y} is {want}, not {got}"
        );
    }
}
