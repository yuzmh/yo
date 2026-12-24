//! Construction, verification, printing and interpretation.

use yo_yl::{
    Access, Arg, Builder, Flags, Inst, Machine, Op, Param, Scalar, Shape, Trap, Ty, eval,
    f16_to_f32, f32_to_bf16, f32_to_f16, verify,
};

#[test]
fn types_are_packed() {
    assert_eq!(size_of::<Ty>(), 4);
    assert_eq!(size_of::<Inst>(), 20);

    let v = Ty::vector(Scalar::int(4), 16);
    assert_eq!((v.elem().bits(), v.lanes()), (4, 16));
    assert!(v.is_vector() && !v.is_scalable() && !v.is_tile());

    assert!(Ty::scalable(Scalar::F32, 4).is_scalable());
}

#[test]
fn shapes_broadcast() {
    let s = |d: &[u32]| Shape::new(d).unwrap();

    assert_eq!(s(&[4, 1]).broadcast(&s(&[3])), Some(s(&[4, 3])));
    assert_eq!(s(&[4, 2]).broadcast(&s(&[3])), None);
    assert_eq!(s(&[4, 3]).strides_from(&s(&[4, 1]))[..2], [1, 0]);
    assert!(Shape::new(&[1 << 20, 1 << 20]).is_none());
}

#[test]
fn softmax_like_kernel_runs() {
    let mut b = Builder::new("mean");
    let x = b.param(Param::ptr("x", Scalar::F32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::F32, Access::Write));
    let row = b.tile(Scalar::I32, &[4]);

    // Each grid point reads the next four elements.
    let base = b.group_id(0);
    let four = b.int(Ty::I32, 4);
    let base = b.binary(Op::Mul, base, four);
    let base = b.splat(base, row);
    let lane = b.iota(row);
    let idx = b.binary(Op::Add, base, lane);

    let v = b.load(row.with(Scalar::F32), x, idx);
    let sum = b.reduce(Op::FAdd, v, 1);
    let sum = b.splat(sum, row);
    let v = b.binary(Op::FDiv, v, sum);
    b.store(y, idx, v);

    let f = b.finish();
    verify(&f).unwrap();
    assert!(f.to_string().contains("reduce.fadd"), "{f}");

    let input: Vec<u8> = (1..=8).flat_map(|v| (v as f32).to_le_bytes()).collect();
    let mut m = Machine::new(vec![input, vec![0; 32]]);
    m.run(&f, [2, 1, 1], &[Arg::Mem(0, 0), Arg::Mem(1, 0)])
        .unwrap();

    let out: Vec<f32> = m.mem[1]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    assert_eq!(out[..4], [0.1, 0.2, 0.3, 0.4]);
    assert_eq!(out[7], 8.0 / 26.0);
}

#[test]
fn control_flow_runs() {
    // Counts the steps of the Collatz sequence.
    let mut b = Builder::new("collatz");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
    let i = b.group_id(0);
    let n = b.load(Ty::I32, x, i);

    let zero = b.int(Ty::I32, 0);
    let one = b.int(Ty::I32, 1);
    let three = b.int(Ty::I32, 3);

    let out = b.repeat(&[n, zero], |b, c| {
        let odd = b.binary(Op::And, c[0], one);
        let odd = b.binary(Op::Ne, odd, zero);

        let next = b.branch(
            odd,
            |b| {
                let v = b.binary(Op::Mul, c[0], three);

                vec![b.binary(Op::Add, v, one)]
            },
            |b| vec![b.binary(Op::LShr, c[0], one)],
        );

        let steps = b.binary(Op::Add, c[1], one);
        let go = b.binary(Op::Ult, one, next[0]);

        (go, vec![next[0], steps])
    });

    b.store(x, i, out[1]);

    let f = b.finish();
    verify(&f).unwrap();

    let mut m = Machine::new(vec![[27u32, 6].map(u32::to_le_bytes).concat()]);
    m.run(&f, [2, 1, 1], &[Arg::Mem(0, 0)]).unwrap();

    assert_eq!(m.mem[0], [111u32, 8].map(u32::to_le_bytes).concat());
}

#[test]
fn loops_end_at_the_greatest_number() {
    let mut b = Builder::new("last");
    let x = b.param(Param::ptr("x", Scalar::I64, Access::Write));

    // Two steps, the second of which leaves 64 bits.
    let zero = b.int(Ty::I64, 0);
    let one = b.int(Ty::I64, 1);
    let bounds = [i64::MAX - 5, i64::MAX, 4].map(|v| b.int(Ty::I64, v));

    let out = b.for_loop(bounds, &[zero], Flags::NONE, |b, _, c| {
        vec![b.binary(Op::Add, c[0], one)]
    });

    b.store(x, zero, out[0]);

    let f = b.finish();
    verify(&f).unwrap();

    let mut m = Machine::new(vec![vec![0; 8]]);
    m.run(&f, [1, 1, 1], &[Arg::Mem(0, 0)]).unwrap();

    assert_eq!(m.mem[0], 2u64.to_le_bytes());
}

#[test]
fn mistakes_are_found() {
    let mut b = Builder::new("bad");
    let x = b.param(Param::ptr("x", Scalar::F32, Access::ReadWrite));
    let c = b.int(Ty::BOOL, 1);
    let zero = b.int(Ty::I32, 0);

    // A value of one arm is used after the condition.
    let mut leak = zero;

    b.branch(
        c,
        |b| {
            leak = b.group_id(0);
            vec![]
        },
        |_| vec![],
    );

    let v = b.load(Ty::F32, x, leak);
    b.store(x, zero, v);

    let err = verify(&b.finish()).unwrap_err();
    assert!(err.rule.contains("not visible"), "{err}");
}

#[test]
fn poison_and_bounds_trap() {
    let mut b = Builder::new("trap");
    let x = b.param(Param::ptr("x", Scalar::I8, Access::ReadWrite));
    let i = b.group_id(0);

    let v = b.load(Ty::scalar(Scalar::I8), x, i);
    let w = b.elem(Op::Add, &[v, v], Flags::NUW);
    b.store(x, i, w);

    let f = b.finish();

    let run = |bytes: Vec<u8>, points: u32| {
        let mut m = Machine::new(vec![bytes]);

        m.run(&f, [points, 1, 1], &[Arg::Mem(0, 0)])
    };

    assert_eq!(run(vec![1, 127], 2), Ok(()));
    assert!(matches!(run(vec![1, 128], 2), Err(Trap::Undefined(_))));
    assert!(matches!(run(vec![1], 2), Err(Trap::Bounds(_, 1))));
}

#[test]
fn half_precision_rounds_once() {
    // Every half converts to single and back, and midpoints go to even.
    for v in 0..=u16::MAX {
        let x = f16_to_f32(v);

        if !x.is_nan() {
            assert_eq!(f32_to_f16(x), v);
        }
    }

    assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3C00);
    assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
    assert_eq!(f32_to_f16(65520.0), 0x7C00);
    assert_eq!(f32_to_f16(2f32.powi(-25)), 0);
    assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8)), 0x3F80);
}

#[test]
fn integers_become_small_floats_with_one_rounding() {
    let convert = |op, from, to, v: i64| eval(op, from, to, &[v as u64 & from.mask()]);
    let middle = (1i64 << 62) + (1 << 54);

    // Double precision takes both neighbors for the middle, which goes to even.
    for (v, bits) in [
        (middle - 1, 0x5E80),
        (middle, 0x5E80),
        (middle + 1, 0x5E81),
        (-middle, 0xDE80),
        (-middle - 1, 0xDE81),
        (i64::MIN, 0xDF00),
        (0, 0),
    ] {
        let got = convert(Op::SToF, Scalar::I64, Scalar::BF16, v);
        assert_eq!(got, Some(bits), "{v}");
    }

    let unsigned = |to, v| convert(Op::UToF, Scalar::I64, to, v);
    assert_eq!(unsigned(Scalar::BF16, -1), Some(0x5F80));
    assert_eq!(unsigned(Scalar::F16, -1), Some(0x7C00));
    assert_eq!(unsigned(Scalar::F16, 65_519), Some(0x7BFF));
    assert_eq!(unsigned(Scalar::F32, (1 << 24) + 1), Some(0x4B80_0000));
}

#[test]
fn small_integers_match_wide_arithmetic() {
    let t = Scalar::int(4);
    let s = |v: u64| (v as i64) << 60 >> 60;

    for a in 0..16u64 {
        for b in 0..16u64 {
            let e = |op| eval(op, t, t, &[a, b]);

            assert_eq!(e(Op::Mul), Some(a * b % 16));
            assert_eq!(e(Op::MulHiU), Some(a * b / 16));
            assert_eq!(e(Op::MulHiS), Some((s(a) * s(b) >> 4) as u64 & 15));
            assert_eq!(e(Op::SAddSat), Some((s(a) + s(b)).clamp(-8, 7) as u64 & 15));
            assert_eq!(e(Op::Slt), Some(u64::from(s(a) < s(b))));
            assert_eq!(e(Op::Shl), (b < 4).then(|| a << b & 15));
        }

        let zeros = u64::from((a as u32).leading_zeros()) - 28;
        assert_eq!(eval(Op::Clz, t, t, &[a]), Some(zeros));
    }
}
