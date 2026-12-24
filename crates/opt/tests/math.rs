//! The functions of single precision that lowering expands, run by the interpreter
//! and compared with double precision.
//!
//! The error is counted in units in the last place (ulp) of the exact result. The
//! bounds are the greatest errors of all numbers, rounded up, and for the power those
//! of some hundred million pairs. To be quick, the tests take every 4093rd number, and
//! the power some pairs of all magnitudes.

use yo_device::{Caps, Kind};
use yo_opt::{Level, lower, optimize};
use yo_yl::{
    Access, Arg, Builder, Flags, Func, Machine, Op, Param, Scalar, eval, f16_to_f32, f32_to_bf16,
    f32_to_f16,
};

/// The distance of the tested bit patterns. It is odd, so that all lower bits occur.
const STEP: usize = 4093;

/// The numbers that one run of a kernel takes.
const LANES: usize = 4096;

/// The greatest angle that approximated sines and cosines reduce well.
const ANGLE: f32 = (1 << 20) as f32;

/// A function of the C library.
type Exact = fn(f32) -> f32;

/// Every function of one operand.
const FUNCTIONS: [(Op, Exact); 7] = [
    (Op::Exp, f32::exp),
    (Op::Exp2, f32::exp2),
    (Op::Log, f32::ln),
    (Op::Log2, f32::log2),
    (Op::Sin, f32::sin),
    (Op::Cos, f32::cos),
    (Op::Tanh, f32::tanh),
];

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

/// Returns a lowered kernel that replaces the numbers of its first buffer by the
/// result of a function. The second buffer has the other operand of a power.
fn kernel(op: Op, flags: Flags) -> Func {
    kernel_for(&cpu(), op, flags)
}

/// Returns the same for a device.
fn kernel_for(caps: &Caps, op: Op, flags: Flags) -> Func {
    let mut b = Builder::new("math");
    let x = b.param(Param::ptr("x", Scalar::F32, Access::ReadWrite));
    let y = b.param(Param::ptr("y", Scalar::F32, Access::Read));

    let t = b.tile(Scalar::I32, &[LANES as u32]);
    let at = b.iota(t);
    let v = b.load(t.with(Scalar::F32), x, at);
    let w = b.load(t.with(Scalar::F32), y, at);

    let out = b.elem(op, &[v, w][..op.arity()], flags);
    b.store(x, at, out);

    let f = lower(&b.finish(), caps);
    let text = f.to_string();
    assert!(!text.contains(&format!("= {op:?}")), "{text}");

    f
}

/// Runs a kernel on up to [`LANES`] numbers.
fn run(f: &Func, x: &[f32], y: &[f32]) -> Vec<f32> {
    let bytes = |vals: &[f32]| {
        let mut out: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        out.resize(LANES * 4, 0);

        out
    };

    let mut m = Machine::new(vec![bytes(x), bytes(y)]);
    m.run(f, [1, 1, 1], &[Arg::Mem(0, 0), Arg::Mem(1, 0)])
        .unwrap_or_else(|e| panic!("{e}\n{f}"));

    m.mem[0]
        .as_chunks()
        .0
        .iter()
        .take(x.len())
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

/// Returns the error of a result in ulp. Infinity counts as the first number that is
/// too large for single precision.
fn error(got: f32, want: f64) -> f64 {
    if got.is_nan() || want.is_nan() {
        let same = got.is_nan() && want.is_nan();
        return if same { 0.0 } else { f64::INFINITY };
    }

    let limit = 2f64.powi(128);
    let got = f64::from(got).clamp(-limit, limit);
    let want = want.clamp(-limit, limit);

    // Numbers below the normal range have the distance of the least normal ones.
    let exp = (want.abs().to_bits() >> 52) as i32 - 1023;
    let ulp = 2f64.powi(exp.clamp(-126, 127) - 23);

    (got - want).abs() / ulp
}

/// Checks a function of one operand on all numbers up to `most`.
fn check(op: Op, flags: Flags, exact: fn(f64) -> f64, most: f32, bound: f64) {
    let f = kernel(op, flags);

    let all: Vec<f32> = (0..=u32::MAX)
        .step_by(STEP)
        .map(f32::from_bits)
        .filter(|x| x.is_nan() || x.abs() <= most)
        .collect();

    let mut worst = (0.0, 0.0);

    for x in all.chunks(LANES) {
        for (&x, got) in x.iter().zip(run(&f, x, &[])) {
            let e = error(got, exact(f64::from(x)));

            if e > worst.0 {
                worst = (e, x);
            }
        }
    }

    println!("{op:?}: {:.4} ulp at {:e}", worst.0, worst.1);
    assert!(worst.0 <= bound, "{op:?}: {worst:?}");
}

/// Returns whether two results are the same, or both NaN.
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan()
}

/// Returns pairs whose power has a result of any magnitude. A `part` of 64 has a base
/// near 1 if it is odd, where the logarithm is the hardest, and else any.
fn pairs(part: u32) -> (Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..LANES as u32)
        .map(|k| {
            let bits = (k * 64 + part) * 8093;

            if part % 2 == 1 {
                0.5f32.to_bits() + bits % (1 << 24)
            } else {
                (bits % f32::INFINITY.to_bits()).max(1)
            }
        })
        .map(f32::from_bits)
        .collect();

    let y = x
        .iter()
        .enumerate()
        .map(|(k, x)| ((k * 37 % 301) as f32 - 150.0) / x.log2())
        .map(|y| y.clamp(-1e30, 1e30))
        .collect();

    (x, y)
}

#[test]
fn exponentials_are_exact_to_one_ulp() {
    check(Op::Exp, Flags::NONE, f64::exp, f32::INFINITY, 0.90);
    check(Op::Exp2, Flags::NONE, f64::exp2, f32::INFINITY, 0.96);
}

#[test]
fn logarithms_are_exact_to_two_ulp() {
    check(Op::Log, Flags::NONE, f64::ln, f32::INFINITY, 0.83);
    check(Op::Log2, Flags::NONE, f64::log2, f32::INFINITY, 1.31);
}

#[test]
fn waves_of_all_angles_are_exact_to_two_ulp() {
    check(Op::Sin, Flags::NONE, f64::sin, f32::INFINITY, 1.58);
    check(Op::Cos, Flags::NONE, f64::cos, f32::INFINITY, 1.75);
}

#[test]
fn approximated_waves_of_small_angles_are_exact_to_three_ulp() {
    check(Op::Sin, Flags::AFN, f64::sin, ANGLE, 2.36);
    check(Op::Cos, Flags::AFN, f64::cos, ANGLE, 2.29);
}

#[test]
fn waves_of_the_hardest_angles_are_exact() {
    // These are closest to a multiple of a quarter turn, for their size.
    let hard = [
        16_367_173.0 * 2f32.powi(72),
        11_704_193.0 * 2f32.powi(8),
        13_176_795.0,
        10_669_923.0 * 2f32.powi(3),
        f32::MAX,
        // The limits of the reduction for small angles.
        262_144.0,
        262_144.03,
        262_143.98,
    ];

    let x: Vec<f32> = hard.iter().flat_map(|&x| [x, -x]).collect();

    for (op, exact) in [(Op::Sin, f64::sin as fn(f64) -> f64), (Op::Cos, f64::cos)] {
        // Alone, and next to numbers that need no reduction.
        let f = kernel(op, Flags::NONE);
        let all = run(&f, &x, &[]);

        for (&x, got) in x.iter().zip(all) {
            let e = error(got, exact(f64::from(x)));
            assert!(
                e <= 1.60,
                "{op:?} of {x:e} is {got:e}, with an error of {e}"
            );
            assert_eq!(run(&f, &[1.0, x], &[])[1], got);
        }
    }
}

#[test]
fn tanh_is_exact_to_two_ulp() {
    check(Op::Tanh, Flags::NONE, f64::tanh, f32::INFINITY, 1.38);
}

#[test]
fn powers_are_exact_to_two_ulp() {
    let f = kernel(Op::Pow, Flags::NONE);
    let mut worst = (0.0, 0.0, 0.0);

    for part in 0..64 {
        let (x, y) = pairs(part);

        for ((&x, &y), got) in x.iter().zip(&y).zip(run(&f, &x, &y)) {
            let e = error(got, f64::from(x).powf(f64::from(y)));

            if e > worst.0 {
                worst = (e, x, y);
            }
        }
    }

    println!("pow: {worst:?}");
    assert!(worst.0 <= 2.0, "{worst:?}");
}

#[test]
fn approximated_powers_lose_few_digits() {
    let f = kernel(Op::Pow, Flags::AFN);
    let mut worst = (0.0, 0.0, 0.0);

    for part in 0..64 {
        let (x, y) = pairs(part);

        for ((&x, &y), got) in x.iter().zip(&y).zip(run(&f, &x, &y)) {
            let want = f64::from(x).powf(f64::from(y));

            // The error of the logarithm is multiplied by the exponent of the result.
            let size = 1.0 + want.log2().abs().min(150.0);
            let e = error(got, want) / size;

            if e > worst.0 {
                worst = (e, x, y);
            }
        }
    }

    println!(
        "pow: {:.4} ulp for each bit of the exponent, {worst:?}",
        worst.0
    );
    assert!(worst.0 <= 1.90, "{worst:?}");
}

#[test]
fn powers_of_special_numbers_give_what_the_c_library_gives() {
    let least = f32::from_bits(1);
    let mut vals = vec![0.0, f32::NAN];

    for x in [
        least,
        f32::MIN_POSITIVE,
        0.3,
        0.5,
        1.0 - f32::EPSILON / 2.0,
        1.0,
        1.0 + f32::EPSILON,
        1.5,
        2.0,
        3.0,
        4.0,
        7.5,
        8_388_607.5,
        16_777_215.0,
        16_777_216.0,
        f32::MAX,
        f32::INFINITY,
    ] {
        vals.extend([x, -x]);
    }

    vals.push(-0.0);

    let pairs = |f: fn(f32, f32) -> f32| -> Vec<f32> {
        (vals.iter())
            .flat_map(|&x| vals.iter().map(move |&y| f(x, y)))
            .collect()
    };

    let (x, y) = (pairs(|x, _| x), pairs(|_, y| y));

    let mut gpu = cpu();
    gpu.native_math = true;

    for (caps, flags) in [
        (cpu(), Flags::NONE),
        (cpu(), Flags::AFN),
        (gpu.clone(), Flags::NONE),
        (gpu, Flags::AFN),
    ] {
        let f = kernel_for(&caps, Op::Pow, flags);

        for ((&x, &y), got) in x.iter().zip(&y).zip(run(&f, &x, &y)) {
            let want = x.powf(y);

            // Only other numbers may be a little off, but still have the right sign.
            let special = |v: f32| v == 0.0 || !v.is_finite();
            let most = if flags == Flags::NONE { 2 } else { 300 };
            let near = !(special(x) || x.abs() == 1.0 || special(y) || want.is_nan())
                && got.to_bits().abs_diff(want.to_bits()) <= most;

            assert!(
                same(got, want) || near,
                "{x:?} ^ {y:?} is {got:?}, not {want:?}, with {flags:?}"
            );
        }
    }
}

#[test]
fn special_numbers_give_what_the_c_library_gives() {
    let least = f32::from_bits(1);
    let x = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        least,
        -least,
    ];

    for (op, exact) in FUNCTIONS {
        for flags in [Flags::NONE, Flags::AFN] {
            let f = kernel(op, flags);

            for (x, got) in x.iter().zip(run(&f, &x, &[])) {
                // The bits tell the zeros apart. Those of a NaN are free.
                let want = exact(*x);
                assert!(same(got, want), "{op:?} of {x:?} is {got:?}, not {want:?}");
            }
        }
    }
}

#[test]
fn optimized_expansions_give_the_same_bits() {
    let mut b = Builder::new("both");
    let x = b.param(Param::ptr("x", Scalar::F32, Access::ReadWrite));
    let y = b.param(Param::ptr("y", Scalar::F32, Access::Read));

    let t = b.tile(Scalar::I32, &[LANES as u32]);
    let at = b.iota(t);
    let v = b.load(t.with(Scalar::F32), x, at);
    let w = b.load(t.with(Scalar::F32), y, at);
    let v = b.binary(Op::Pow, v, w);
    let v = b.unary(Op::Sin, v);
    b.store(x, at, v);

    let f = b.finish();
    let simple = lower(&f, &cpu());
    let (full, _) = optimize(&f, &cpu(), Level::Balanced).unwrap();
    let (x, y) = pairs(0);

    for (a, b) in run(&simple, &x, &y).into_iter().zip(run(&full, &x, &y)) {
        assert!(same(a, b), "{a} {b}\n{full}");
    }
}

#[test]
fn functions_of_small_floats_are_exact() {
    for elem in [Scalar::F16, Scalar::BF16] {
        for has_half in [false, true] {
            let mut caps = cpu();
            caps.f16 = has_half;

            for (op, _) in FUNCTIONS.into_iter().chain([(Op::Pow, f32::abs as Exact)]) {
                check_small(&caps, elem, op);
            }
        }
    }
}

/// Checks a function on every third small float. It may take the second nearest result
/// if the exact one is almost half way.
fn check_small(caps: &Caps, elem: Scalar, op: Op) {
    let mut b = Builder::new("small");
    let x = b.param(Param::ptr("x", elem, Access::ReadWrite));

    let count = 1 << 14;
    let t = b.tile(Scalar::I32, &[count]);
    let at = b.iota(t);
    let v = b.load(t.with(elem), x, at);
    let w = b.real(t.with(elem), 1.7);

    let out = b.elem(op, &[v, w][..op.arity()], Flags::NONE);
    b.store(x, at, out);

    let f = lower(&b.finish(), caps);
    let text = f.to_string();
    assert!(!text.contains(&format!("= {op:?}")), "{text}");

    let vals: Vec<u16> = (0..count).map(|k| (k * 3) as u16).collect();
    let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut m = Machine::new(vec![bytes]);
    m.run(&f, [1, 1, 1], &[Arg::Mem(0, 0)]).unwrap();

    let is_half = elem == Scalar::F16;
    let power = if is_half {
        f32_to_f16(1.7)
    } else {
        f32_to_bf16(1.7)
    };

    let is_nan = |v: u16| {
        let v = if is_half {
            f16_to_f32(v)
        } else {
            f32::from_bits(u32::from(v) << 16)
        };

        v.is_nan()
    };

    for (&v, got) in vals.iter().zip(m.mem[0].as_chunks().0) {
        let got = u16::from_le_bytes(*got);
        let args = [v, power].map(u64::from);
        let want = eval(op, elem, elem, &args[..op.arity()]).unwrap() as u16;

        let near = got.abs_diff(want) <= 1;
        let nan = is_nan(got) && is_nan(want);
        assert!(near || nan, "{op:?} of {v:x}: {got:x}, not {want:x}");
    }
}
