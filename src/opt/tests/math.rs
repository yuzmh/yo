//! The functions of single precision that lowering expands, run by the interpreter
//! and compared with double precision.
//!
//! The error is counted in units in the last place (ulp) of the exact result. The
//! bounds are the greatest errors of every 37th number, rounded up. To be quick, the
//! tests take every 4093rd, and the power some pairs of all magnitudes.

use yo_device::{Caps, Kind};
use yo_opt::lower;
use yo_yl::{Access, Arg, Builder, Flags, Func, Machine, Op, Param, Scalar};

/// The distance of the tested bit patterns. It is odd, so that all lower bits occur.
const STEP: usize = 4093;

/// The numbers that one run of a kernel takes.
const LANES: usize = 4096;

/// The greatest angle that sine and cosine reduce well.
const ANGLE: f32 = (1 << 20) as f32;

/// A function of the C library.
type Exact = fn(f32) -> f32;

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
    let mut b = Builder::new("math");
    let x = b.param(Param::ptr("x", Scalar::F32, Access::ReadWrite));
    let y = b.param(Param::ptr("y", Scalar::F32, Access::Read));

    let t = b.tile(Scalar::I32, &[LANES as u32]);
    let at = b.iota(t);
    let v = b.load(t.with(Scalar::F32), x, at);
    let w = b.load(t.with(Scalar::F32), y, at);

    let out = b.elem(op, &[v, w][..op.arity()], flags);
    b.store(x, at, out);

    let f = lower(&b.finish(), &cpu());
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
fn check(op: Op, exact: fn(f64) -> f64, most: f32, bound: f64) {
    let f = kernel(op, Flags::NONE);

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

#[test]
fn exponentials_are_exact_to_one_ulp() {
    check(Op::Exp, f64::exp, f32::INFINITY, 0.90);
    check(Op::Exp2, f64::exp2, f32::INFINITY, 0.95);
}

#[test]
fn logarithms_are_exact_to_two_ulp() {
    check(Op::Log, f64::ln, f32::INFINITY, 0.80);
    check(Op::Log2, f64::log2, f32::INFINITY, 1.20);
}

#[test]
fn waves_are_exact_to_three_ulp() {
    check(Op::Sin, f64::sin, ANGLE, 1.90);
    check(Op::Cos, f64::cos, ANGLE, 2.10);
}

#[test]
fn tanh_is_exact_to_two_ulp() {
    check(Op::Tanh, f64::tanh, f32::INFINITY, 1.40);
}

#[test]
fn powers_of_positive_numbers_lose_few_digits() {
    let f = kernel(Op::Pow, Flags::AFN);
    let mut worst = (0.0, 0.0, 0.0);

    // Bases of all exponents, and exponents that give results of all magnitudes.
    for part in 0..64 {
        let x: Vec<f32> = (0..LANES as u32)
            .map(|k| (k * 64 + part) * 8093 % f32::INFINITY.to_bits())
            .map(|bits| f32::from_bits(bits.max(1)))
            .collect();

        let y: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(k, x)| ((k * 37 % 301) as f32 - 150.0) / x.log2())
            .map(|y| y.clamp(-1e30, 1e30))
            .collect();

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
    assert!(worst.0 <= 1.60, "{worst:?}");
}

#[test]
fn special_numbers_give_what_the_c_library_gives() {
    let ops: [(Op, Exact); 7] = [
        (Op::Exp, f32::exp),
        (Op::Exp2, f32::exp2),
        (Op::Log, f32::ln),
        (Op::Log2, f32::log2),
        (Op::Sin, f32::sin),
        (Op::Cos, f32::cos),
        (Op::Tanh, f32::tanh),
    ];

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

    for (op, exact) in ops {
        let f = kernel(op, Flags::NONE);

        for (x, got) in x.iter().zip(run(&f, &x, &[])) {
            let want = exact(*x);

            // The bits tell the zeros apart. Those of a NaN are free.
            let same = got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan();
            assert!(same, "{op:?} of {x:?} is {got:?}, not {want:?}");
        }
    }
}
