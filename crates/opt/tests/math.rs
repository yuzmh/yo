//! The functions that lowering expands, run by the interpreter and compared with a higher
//! precision.
//!
//! The error is counted in units in the last place (ulp) of the exact result. In single
//! precision, the bounds are the greatest errors of all numbers, and for the power those of
//! some hundred million pairs, rounded up. In double precision they have some room above
//! the greatest errors of 33 million numbers or pairs. To be quick, the tests take a
//! quarter of a million.

mod exact;

use exact::Wide;
use yo_device::{Caps, Kind};
use yo_opt::{Level, lower, optimize};
use yo_yl::{Access, Arg, Builder, Flags, Func, Machine, Op, Param, Scalar, eval};

/// The numbers that one run of a kernel takes.
const LANES: usize = 4096;

/// The runs for one function.
const RUNS: u64 = 64;

/// The formats that have functions.
const FORMATS: [Scalar; 2] = [Scalar::F32, Scalar::F64];

/// The greatest angles of both formats that approximated sines and cosines reduce well.
const ANGLES: [f64; 2] = [(1u64 << 20) as f64, (1u64 << 40) as f64];

/// A function of the C library.
type Library = fn(f64) -> f64;

/// Every function of one operand.
const FUNCTIONS: [(Op, Library); 7] = [
    (Op::Exp, f64::exp),
    (Op::Exp2, f64::exp2),
    (Op::Log, f64::ln),
    (Op::Log2, f64::log2),
    (Op::Sin, f64::sin),
    (Op::Cos, f64::cos),
    (Op::Tanh, f64::tanh),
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

/// Returns a kernel that replaces the numbers of its first buffer by the result of an
/// operation. The second buffer has the other operand of a power.
fn plain(elem: Scalar, op: Op, flags: Flags) -> Func {
    let mut b = Builder::new("math");
    let x = b.param(Param::ptr("x", elem, Access::ReadWrite));
    let y = b.param(Param::ptr("y", elem, Access::Read));

    let t = b.tile(Scalar::I32, &[LANES as u32]);
    let at = b.iota(t);
    let v = b.load(t.with(elem), x, at);
    let w = b.load(t.with(elem), y, at);

    let out = b.elem(op, &[v, w][..op.arity()], flags);
    b.store(x, at, out);

    b.finish()
}

/// Returns the same kernel, lowered for a device.
fn kernel(caps: &Caps, elem: Scalar, op: Op, flags: Flags) -> Func {
    let f = lower(&plain(elem, op, flags), caps);
    let text = f.to_string();
    assert!(!text.contains(&format!("= {op:?}")), "{text}");

    f
}

/// Returns a number with the bits of a format.
fn number(elem: Scalar, bits: u64) -> f64 {
    match elem {
        Scalar::F32 => f32::from_bits(bits as u32).into(),
        _ => f64::from_bits(bits),
    }
}

/// Returns the nearest number of a format.
fn round(elem: Scalar, v: f64) -> f64 {
    match elem {
        Scalar::F32 => (v as f32).into(),
        _ => v,
    }
}

/// Runs a kernel on up to [`LANES`] numbers of a format.
fn run(f: &Func, elem: Scalar, x: &[f64], y: &[f64]) -> Vec<f64> {
    let size = elem.bits() as usize / 8;

    let bytes = |vals: &[f64]| {
        let word = |&v: &f64| match elem {
            Scalar::F32 => (v as f32).to_bits().into(),
            _ => v.to_bits(),
        };

        let mut out: Vec<u8> = (vals.iter().map(word))
            .flat_map(|bits: u64| bits.to_le_bytes().into_iter().take(size))
            .collect();
        out.resize(LANES * size, 0);

        out
    };

    let mut m = Machine::new(vec![bytes(x), bytes(y)]);
    m.run(f, [1, 1, 1], &[Arg::Mem(0, 0), Arg::Mem(1, 0)])
        .unwrap_or_else(|e| panic!("{e}\n{f}"));

    (m.mem[0].chunks(size).take(x.len()))
        .map(|bytes| {
            let mut word = [0; 8];
            word[..size].copy_from_slice(bytes);

            number(elem, u64::from_le_bytes(word))
        })
        .collect()
}

/// Returns the error of a result in ulp. Infinity counts as the first number that is
/// too large for the format.
fn error(elem: Scalar, got: f64, want: Wide) -> f64 {
    let hi = want.digits.0;

    if got.is_nan() || hi.is_nan() {
        return if got.is_nan() && hi.is_nan() {
            0.0
        } else {
            f64::INFINITY
        };
    }

    if hi == 0.0 || hi.is_infinite() {
        return if got == hi { 0.0 } else { f64::INFINITY };
    }

    let (digits, least, most) = match elem {
        Scalar::F32 => (23, -126, 128),
        _ => (52, -1022, 1024),
    };

    // Numbers below the normal range have the distance of the least normal ones. The first
    // part may be a power of two whose second one is negative, which hardly matters.
    let size = (hi.abs().to_bits() >> 52) as i32 - 1023 + want.exp;
    let unit = size.clamp(least, most - 1) - digits;

    // Two factors, as one may be out of range. Both numbers become multiples of the unit.
    let limit = 2f64.powi(digits + 1);
    let scale = |v: f64, exp: i32| v * 2f64.powi(exp / 2) * 2f64.powi(exp - exp / 2);
    let got = scale(got, -unit);

    // Beyond the greatest number, everything is as good as infinity.
    if size >= most {
        return (limit - got.abs().min(limit)) + if got * hi < 0.0 { limit } else { 0.0 };
    }

    let more = (want.exp - unit).max(-2000);
    let [hi, lo] = [hi, want.digits.1].map(|v| scale(v, more));
    let got = got.clamp(-limit, limit);

    (got - hi - lo).abs()
}

/// Returns the next of many numbers without a pattern.
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let x = (*state ^ *state >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ x >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);

    x ^ x >> 31
}

/// Returns the greatest error of a kernel among numbers that `pick` makes of random ones,
/// with the operands and the result.
fn worst(
    f: &Func,
    elem: Scalar,
    pick: impl Fn(&mut u64) -> (f64, f64),
    error: impl Fn(f64, f64, f64) -> f64,
) -> (f64, [f64; 3]) {
    let mut out = (0.0, [0.0; 3]);
    let mut state = 1;

    for _ in 0..RUNS {
        let (x, y): (Vec<f64>, Vec<f64>) = (0..LANES)
            .map(|_| pick(&mut state))
            .map(|(x, y)| (round(elem, x), round(elem, y)))
            .unzip();

        for ((&x, &y), got) in x.iter().zip(&y).zip(run(f, elem, &x, &y)) {
            let error = error(got, x, y);

            if error > out.0 {
                out = (error, [x, y, got]);
            }
        }
    }

    out
}

/// Checks a function of one operand up to `most`. Half of the numbers have any bits, and
/// the others lie evenly up to `dense`, where the function changes most.
fn check(
    op: Op,
    flags: Flags,
    exact: fn(f64) -> Wide,
    most: [f64; 2],
    dense: f64,
    bounds: [f64; 2],
) {
    for (elem, (most, bound)) in FORMATS.into_iter().zip(most.into_iter().zip(bounds)) {
        let pick = |state: &mut u64| {
            let bits = random(state);
            let any = number(elem, random(state));
            let even = bits.cast_signed() as f64 / 2f64.powi(63) * dense;

            let is_any = bits & 1 == 0 && (any.is_nan() || any.abs() <= most);
            (if is_any { any } else { even }, 0.0)
        };

        let f = kernel(&cpu(), elem, op, flags);
        let worst = worst(&f, elem, pick, |got, x, _| error(elem, got, exact(x)));

        println!(
            "{op:?}{} of {elem}: {worst:?}",
            if flags == Flags::NONE { "" } else { ".afn" }
        );
        assert!(worst.0 <= bound, "{op:?} of {elem}: {worst:?}");
    }
}

/// Returns whether two results are the same, or both NaN.
fn same(got: f64, want: f64) -> bool {
    got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan()
}

/// Returns a pair whose power has a result of any magnitude. Every second one has a base
/// near 1, where the logarithm is the hardest, and the others any.
fn pair(elem: Scalar, state: &mut u64) -> (f64, f64) {
    let (bits, more) = (random(state), random(state));
    let share = bits as f64 / 2f64.powi(64);

    let x = if bits & 1 == 0 {
        let any = number(elem, more).abs();
        if any > 0.0 && any < f64::INFINITY {
            any
        } else {
            1.5
        }
    } else {
        round(elem, 0.5 + 1.5 * (more as f64 / 2f64.powi(64)))
    };

    let most = if elem == Scalar::F32 { 151.0 } else { 1076.0 };
    let y = (2.0 * share - 1.0) * most / x.log2();

    (x, y.clamp(-1e30, 1e30))
}

const ALL: [f64; 2] = [f64::INFINITY; 2];

/// The most units in the last place that a C library is off. Older ones of GNU reach 2 for
/// `tanh`. An error of the reference would be far greater.
const LIBRARY: f64 = 3.0;

#[test]
fn the_reference_agrees_with_the_c_library() {
    let exact = [
        exact::exp,
        exact::exp2,
        exact::log,
        exact::log2,
        exact::sin,
        exact::cos,
        exact::tanh,
    ];
    let mut state = 7;

    for ((op, library), exact) in FUNCTIONS.into_iter().zip(exact) {
        for _ in 0..1 << 16 {
            let any = f64::from_bits(random(&mut state));
            let some = random(&mut state).cast_signed() as f64 / 2f64.powi(54);

            for x in [any, some, f64::from_bits(any.to_bits() >> 12)] {
                let e = error(Scalar::F64, library(x), exact(x));
                assert!(e <= LIBRARY, "{op:?} of {x:e}: {e}");
            }
        }
    }

    for _ in 0..1 << 16 {
        let (x, y) = pair(Scalar::F64, &mut state);
        let e = error(Scalar::F64, x.powf(y), exact::pow(x, y));
        assert!(e <= LIBRARY, "{x:e} ^ {y:e}: {e}");
    }
}

#[test]
fn exponentials_are_exact_to_one_ulp() {
    check(Op::Exp, Flags::NONE, exact::exp, ALL, 750.0, [0.90, 1.0]);
    check(
        Op::Exp2,
        Flags::NONE,
        exact::exp2,
        ALL,
        1080.0,
        [0.96, 0.95],
    );
}

#[test]
fn logarithms_are_exact_to_two_ulp() {
    check(Op::Log, Flags::NONE, exact::log, ALL, 2.0, [0.83, 0.90]);
    check(Op::Log2, Flags::NONE, exact::log2, ALL, 2.0, [1.31, 1.40]);
}

#[test]
fn waves_of_all_angles_are_exact_to_two_ulp() {
    check(Op::Sin, Flags::NONE, exact::sin, ALL, 10.0, [1.58, 1.60]);
    check(Op::Cos, Flags::NONE, exact::cos, ALL, 10.0, [1.75, 1.60]);
}

#[test]
fn approximated_waves_of_small_angles_are_exact_to_three_ulp() {
    check(Op::Sin, Flags::AFN, exact::sin, ANGLES, 1e6, [2.36, 1.60]);
    check(Op::Cos, Flags::AFN, exact::cos, ANGLES, 1e6, [2.29, 1.60]);
}

#[test]
fn waves_of_the_hardest_angles_are_exact() {
    // These are closest to a multiple of a quarter turn, for their size. The last ones are
    // the limits of the reduction for small angles.
    let single = [
        16_367_173.0 * 2f64.powi(72),
        11_704_193.0 * 2f64.powi(8),
        13_176_795.0,
        10_669_923.0 * 2f64.powi(3),
        f32::MAX.into(),
        262_144.0,
        262_144.03,
        262_143.98,
    ];
    let limit = 2f64.powi(40);
    let double = [
        6_381_956_970_095_103.0 * 2f64.powi(797),
        5_916_243_447_979_695.0 * 2f64.powi(79),
        7_763_785_107_565_477.0 * 2f64.powi(-29),
        6_411_027_962_775_774.0 * 2f64.powi(-47),
        f64::MAX,
        limit,
        limit.next_up(),
        limit.next_down(),
    ];

    for (elem, hard) in FORMATS.into_iter().zip([single, double]) {
        let x: Vec<f64> = (hard.iter())
            .flat_map(|&x| [round(elem, x), -round(elem, x)])
            .collect();

        for (op, exact) in [
            (Op::Sin, exact::sin as fn(f64) -> Wide),
            (Op::Cos, exact::cos),
        ] {
            // Alone, and next to numbers that need no reduction.
            let f = kernel(&cpu(), elem, op, Flags::NONE);
            let all = run(&f, elem, &x, &[]);

            for (&x, got) in x.iter().zip(all) {
                let e = error(elem, got, exact(x));
                assert!(
                    e <= 1.60,
                    "{op:?} of {x:e} is {got:e}, with an error of {e}"
                );
                assert_eq!(run(&f, elem, &[1.0, x], &[])[1], got);
            }
        }
    }
}

#[test]
fn tanh_is_exact_to_two_ulp() {
    check(Op::Tanh, Flags::NONE, exact::tanh, ALL, 2.0, [1.38, 1.50]);
}

#[test]
fn powers_are_exact_to_two_ulp() {
    for (elem, bound) in FORMATS.into_iter().zip([2.0, 1.30]) {
        let f = kernel(&cpu(), elem, Op::Pow, Flags::NONE);
        let pick = |state: &mut u64| pair(elem, state);
        let worst = worst(&f, elem, pick, |got, x, y| {
            error(elem, got, exact::pow(x, y))
        });

        println!("Pow of {elem}: {worst:?}");
        assert!(worst.0 <= bound, "{elem}: {worst:?}");
    }
}

#[test]
fn approximated_powers_lose_few_digits() {
    for (elem, bound) in FORMATS.into_iter().zip([1.90, 2.0]) {
        let f = kernel(&cpu(), elem, Op::Pow, Flags::AFN);
        let pick = |state: &mut u64| pair(elem, state);

        // The error of the logarithm is multiplied by the exponent of the result.
        let each = worst(&f, elem, pick, |got, x, y| {
            let want = exact::pow(x, y);

            error(elem, got, want) / (1.0 + f64::from(want.exp.abs()))
        });

        println!("Pow.afn of {elem}, for each bit of the exponent: {each:?}");
        assert!(each.0 <= bound, "{elem}: {each:?}");
    }
}

#[test]
fn powers_of_special_numbers_give_what_the_c_library_gives() {
    let mut gpu = cpu();
    gpu.native_math = true;

    let singles = [f32::from_bits(1), f32::MIN_POSITIVE, f32::EPSILON, f32::MAX].map(f64::from);
    let doubles = [f64::from_bits(1), f64::MIN_POSITIVE, f64::EPSILON, f64::MAX];

    for (elem, [least, normal, unit, most]) in FORMATS.into_iter().zip([singles, doubles]) {
        let mut vals = vec![0.0, f64::NAN];

        for x in [
            least,
            normal,
            0.3,
            0.5,
            1.0 - unit / 2.0,
            1.0,
            1.0 + unit,
            1.5,
            2.0,
            3.0,
            4.0,
            7.5,
            // The greatest number with a fraction, the greatest odd one, and the next.
            0.5 / unit - 0.5,
            2.0 / unit - 1.0,
            2.0 / unit,
            most,
            f64::INFINITY,
        ] {
            vals.extend([round(elem, x), -round(elem, x)]);
        }

        vals.push(-0.0);

        let (x, y): (Vec<f64>, Vec<f64>) = (vals.iter())
            .flat_map(|&x| vals.iter().map(move |&y| (x, y)))
            .unzip();

        for caps in [cpu(), gpu.clone()] {
            for flags in [Flags::NONE, Flags::AFN] {
                let f = kernel(&caps, elem, Op::Pow, flags);

                for ((&x, &y), got) in x.iter().zip(&y).zip(run(&f, elem, &x, &y)) {
                    let want = match elem {
                        Scalar::F32 => (x as f32).powf(y as f32).into(),
                        _ => x.powf(y),
                    };

                    // Only other numbers may be a little off, but still have the right sign.
                    let special = |v: f64| v == 0.0 || !v.is_finite();
                    let bound = match (flags, elem) {
                        (Flags::NONE, _) => 2.0,
                        (_, Scalar::F32) => 300.0,
                        _ => 3000.0,
                    };
                    let near = !(special(x) || x.abs() == 1.0 || special(y) || want.is_nan())
                        && got.is_sign_negative() == want.is_sign_negative()
                        && error(elem, got.abs(), exact::pow(x.abs(), y)) <= bound;

                    assert!(
                        same(got, want) || near,
                        "{x:?} ^ {y:?} is {got:?}, not {want:?}, with {flags:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn special_numbers_give_what_the_c_library_gives() {
    for (elem, least) in FORMATS
        .into_iter()
        .zip([number(Scalar::F32, 1), number(Scalar::F64, 1)])
    {
        let x = [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            least,
            -least,
        ];

        for (op, library) in FUNCTIONS {
            for flags in [Flags::NONE, Flags::AFN] {
                let f = kernel(&cpu(), elem, op, flags);

                for (x, got) in x.iter().zip(run(&f, elem, &x, &[])) {
                    // The bits tell the zeros apart. Those of a NaN are free.
                    let want = round(elem, library(*x));
                    assert!(
                        same(got, want),
                        "{op:?} of {x:?} is {got:?}, not {want:?}, as {elem}"
                    );
                }
            }
        }
    }
}

#[test]
fn functions_of_double_precision_need_no_device() {
    let mut gpu = cpu();
    (gpu.kind, gpu.native_math) = (Kind::Gpu, true);

    for op in FUNCTIONS.map(|(op, _)| op).into_iter().chain([Op::Pow]) {
        for flags in [Flags::NONE, Flags::AFN] {
            kernel(&gpu, Scalar::F64, op, flags);
        }
    }
}

#[test]
fn optimized_expansions_give_the_same_bits() {
    for elem in FORMATS {
        for op in FUNCTIONS.map(|(op, _)| op).into_iter().chain([Op::Pow]) {
            let f = plain(elem, op, Flags::NONE);
            let simple = lower(&f, &cpu());
            let (full, _) = optimize(&f, &cpu(), Level::Balanced).unwrap();

            let mut state = 3;
            let (x, y): (Vec<f64>, Vec<f64>) = (0..LANES).map(|_| pair(elem, &mut state)).unzip();

            let results = run(&simple, elem, &x, &y)
                .into_iter()
                .zip(run(&full, elem, &x, &y));

            for (a, b) in results {
                assert!(same(a, b), "{a} {b}\n{full}");
            }
        }
    }
}

#[test]
fn functions_of_small_floats_are_exact() {
    for elem in [Scalar::F16, Scalar::BF16] {
        for has_half in [false, true] {
            let mut caps = cpu();
            caps.f16 = has_half;

            for op in FUNCTIONS.map(|(op, _)| op).into_iter().chain([Op::Pow]) {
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

    let power = elem.round(1.7) as u16;
    let is_nan = |v: u16| elem.real(v.into()).is_nan();

    for (&v, got) in vals.iter().zip(m.mem[0].as_chunks().0) {
        let got = u16::from_le_bytes(*got);
        let args = [v, power].map(u64::from);
        let want = eval(op, elem, elem, &args[..op.arity()]).unwrap() as u16;

        let near = got.abs_diff(want) <= 1;
        let nan = is_nan(got) && is_nan(want);
        assert!(near || nan, "{op:?} of {v:x}: {got:x}, not {want:x}");
    }
}
