//! The functions of `yo_yl::math` and those that are operations, compiled, against the C
//! library.
//!
//! Errors count units in the last place (ulp) of the result. Single precision is
//! compared with double precision, so that its errors are exact. The results of the
//! library in double precision have errors of their own, up to about one unit, and so
//! the bounds there are greater than the errors of Yo.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use yo_cpu::Cpu;
use yo_device::Device;
use yo_opt::{Level, optimize};
use yo_yl::{Access, Builder, Flags, Func, Op, Param, Scalar, Val, math};

unsafe extern "C" {
    safe fn erf(x: f64) -> f64;
    safe fn erfc(x: f64) -> f64;
}

/// A function under test.
type Yo = fn(&mut Builder, Val, Flags) -> Val;

/// A function of two operands.
type Yo2 = fn(&mut Builder, Val, Val, Flags) -> Val;

/// The same function of the library.
type Library = fn(f64) -> f64;

/// The elements of a tile.
const TILE: usize = 256;

/// The numbers of a run.
const COUNT: usize = 1 << 20;

/// A kernel that applies a function to elements of two buffers.
fn kernel(elem: Scalar, body: impl Fn(&mut Builder, Val, Val) -> Val) -> Func {
    let mut b = Builder::new("math");
    let [x, y] = ["x", "y"].map(|name| b.param(Param::ptr(name, elem, Access::Read)));
    let z = b.param(Param::ptr("z", elem, Access::Write));

    let ty = b.tile(Scalar::I32, &[TILE as u32]);
    let i = b.group_id(0);
    let i = b.splat(i, ty);
    let size = b.int(ty, TILE as i64);
    let first = b.binary(Op::Mul, i, size);
    let lane = b.iota(ty);
    let at = b.binary(Op::Add, first, lane);

    let [v, w] = [x, y].map(|p| b.load(ty.with(elem), p, at));
    let out = body(&mut b, v, w);
    b.store(z, at, out);

    b.finish()
}

/// Runs a kernel on bits of numbers, each of `size` bytes.
fn run(f: &Func, size: usize, args: [&[u64]; 2]) -> Vec<u64> {
    let cpu = Cpu::with_cache(None, Level::Balanced).unwrap();
    let (g, _) = optimize(f, cpu.caps(), Level::Balanced).unwrap();
    let code = cpu.compile(&g).unwrap();
    let bytes = args[0].len().next_multiple_of(TILE) * size;

    let bufs = [args[0], args[1], &[]].map(|vals| {
        let mut data: Vec<u8> = (vals.iter())
            .flat_map(|v| v.to_le_bytes()[..size].to_vec())
            .collect();
        data.resize(bytes, 0);

        let buf = cpu.alloc(bytes).unwrap();
        cpu.write(buf, 0, &data).unwrap();

        buf
    });

    let grid = [(bytes / size / TILE) as u32, 1, 1];
    cpu.launch(&*code, grid, &bufs.map(|b| b.addr)).unwrap();

    let mut out = vec![0; bytes];
    cpu.read(bufs[2], 0, &mut out).unwrap();

    for buf in bufs {
        cpu.free(buf);
    }

    out.chunks(size)
        .take(args[0].len())
        .map(|c| {
            let mut word = [0; 8];
            word[..size].copy_from_slice(c);
            u64::from_le_bytes(word)
        })
        .collect()
}

/// Returns the distance of two numbers in units of the last place of a format with
/// `digits` of the mantissa, whose least normal exponent is `least`.
fn error(got: f64, want: f64, digits: i32, least: i32) -> f64 {
    if got.is_nan() || want.is_nan() || want.is_infinite() || got.is_infinite() {
        // A number just below the limit may round to infinity.
        let limit = 2f64.powi(1 - least).min(f64::MAX) * 0.999_999;
        let same = got.is_nan() && want.is_nan()
            || got == want
            || got.is_infinite() && got.signum() * want >= limit
            || want.is_infinite() && want.signum() * got >= limit;

        return if same { 0.0 } else { f64::INFINITY };
    }

    if want == 0.0 && got == 0.0 {
        // The sign of a zero matters.
        return if got.signum() == want.signum() {
            0.0
        } else {
            f64::INFINITY
        };
    }

    let e = ((want.to_bits() >> 52 & 0x7FF) as i32 - 1023).max(least);

    // Two steps, as the unit itself may be below the normal range.
    (got - want).abs() / 2f64.powi(e.min(0) - digits + 60) * 2f64.powi(60 - e.max(0))
}

/// Bits of numbers of all magnitudes, or up to `most`, with the special ones.
fn sample(elem: Scalar, seed: u64, most: f64) -> Vec<u64> {
    let special = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1e-310,
        1e-42,
        f64::MAX,
        f64::from(f32::MAX),
    ];

    let bits = |v: f64| match elem {
        Scalar::F32 => u64::from((v as f32).to_bits()),
        _ => v.to_bits(),
    };

    let mut x = seed;
    let mut out: Vec<u64> = special.iter().map(|&v| bits(v)).collect();

    while out.len() < COUNT {
        x = x
            .wrapping_mul(0x5851_F42D_4C95_7F2D)
            .wrapping_add(0x1405_7B7E_F767_814F);
        let r = x ^ x >> 31;

        // Bits give every exponent the same share, and multiples of the limit fill the
        // range where the function changes most.
        out.push(match r % 4 {
            0 => r >> 2 & elem.mask(),
            1 => bits((r >> 11) as f64 / 2f64.powi(52) - 1.0),
            _ => bits(((r >> 11) as f64 / 2f64.powi(52) - 1.0) * most),
        });
    }

    out
}

fn number(elem: Scalar, bits: u64) -> f64 {
    match elem {
        Scalar::F32 => f32::from_bits(bits as u32).into(),
        _ => f64::from_bits(bits),
    }
}

/// Compares a function with one of the library. `most` is where it has its limits, and
/// `bounds` are the greatest errors for both formats.
fn check(
    name: &str,
    body: impl Fn(&mut Builder, Val, Val) -> Val,
    exact: impl Fn(f64, f64) -> f64,
    most: [f64; 2],
    bounds: [f64; 2],
) {
    let formats = [(Scalar::F32, 4, 23, -126), (Scalar::F64, 8, 52, -1022)];

    for (k, (elem, size, digits, least)) in formats.into_iter().enumerate() {
        let [x, y] = [77, 1234].map(|seed| sample(elem, seed, most[k]));
        let mut y = y;
        y.rotate_left(5);

        let out = run(&kernel(elem, &body), size, [&x, &y]);
        let mut worst = (0.0, 0.0, 0.0, 0.0);

        for ((&x, &y), &got) in x.iter().zip(&y).zip(&out) {
            let [x, y, got] = [x, y, got].map(|v| number(elem, v));
            let e = error(got, exact(x, y), digits, least);

            if e > worst.0 {
                worst = (e, x, y, got);
            }
        }

        println!("{name} of {elem}: {worst:?}");
        assert!(worst.0 <= bounds[k], "{name} of {elem}: {worst:?}");
    }
}

fn check1(name: &str, f: Yo, exact: Library, most: [f64; 2], bounds: [f64; 2]) {
    let body = |b: &mut Builder, x, _| f(b, x, Flags::NONE);

    check(name, body, |x, _| exact(x), most, bounds);
}

fn check2(name: &str, f: Yo2, exact: fn(f64, f64) -> f64, most: [f64; 2], bounds: [f64; 2]) {
    let body = |b: &mut Builder, x, y| f(b, x, y, Flags::NONE);

    check(name, body, exact, most, bounds);
}

#[test]
fn operations() {
    let list: [(&str, Yo, Library, [f64; 2]); 7] = [
        (
            "exp",
            |b, v, f| b.elem(Op::Exp, &[v], f),
            f64::exp,
            [100.0, 750.0],
        ),
        (
            "exp2",
            |b, v, f| b.elem(Op::Exp2, &[v], f),
            f64::exp2,
            [150.0, 1080.0],
        ),
        ("log", |b, v, f| b.elem(Op::Log, &[v], f), f64::ln, [3.0; 2]),
        (
            "log2",
            |b, v, f| b.elem(Op::Log2, &[v], f),
            f64::log2,
            [3.0; 2],
        ),
        (
            "sin",
            |b, v, f| b.elem(Op::Sin, &[v], f),
            f64::sin,
            [10.0; 2],
        ),
        (
            "cos",
            |b, v, f| b.elem(Op::Cos, &[v], f),
            f64::cos,
            [10.0; 2],
        ),
        (
            "tanh",
            |b, v, f| b.elem(Op::Tanh, &[v], f),
            f64::tanh,
            [3.0; 2],
        ),
    ];

    for (name, f, exact, most) in list {
        check1(name, f, exact, most, [2.0, 3.0]);
    }

    let pow: Yo2 = |b, x, y, f| b.elem(Op::Pow, &[x, y], f);
    check2("pow", pow, f64::powf, [10.0, 30.0], [2.0, 3.0]);
}

#[test]
fn angles() {
    check1("atan", math::atan, f64::atan, [20.0; 2], [1.9, 3.0]);
    check1("asin", math::asin, f64::asin, [1.0; 2], [1.6, 3.0]);
    check1("acos", math::acos, f64::acos, [1.0; 2], [1.1, 2.0]);
    check2("atan2", math::atan2, f64::atan2, [10.0; 2], [1.8, 4.0]);
}

/// Returns the sine of `pi * x`, some quarter turns ahead. The reduction is exact.
fn wave(x: f64, ahead: f64) -> f64 {
    let y = x % 2.0;
    let quarters = (y * 2.0).round();
    let r = (y - quarters / 2.0) * PI;

    match (quarters + ahead).rem_euclid(4.0) as u32 {
        0 => r.sin(),
        1 => r.cos(),
        2 => -r.sin(),
        _ => -r.cos(),
    }
}

#[test]
fn waves() {
    let sinpi = |x: f64| match wave(x, 0.0) {
        0.0 => 0f64.copysign(x),
        y => y,
    };
    check1("sinpi", math::sinpi, sinpi, [3.0; 2], [1.0, 3.0]);

    let cospi = |x: f64| wave(x, 1.0) + 0.0;
    check1("cospi", math::cospi, cospi, [3.0; 2], [0.9, 3.0]);

    check1("tan", math::tan, f64::tan, [10.0; 2], [3.0, 3.0]);
}

#[test]
fn exponentials() {
    let most = [100.0, 750.0];

    check1("expm1", math::expm1, f64::exp_m1, most, [1.5, 3.0]);
    check1("sinh", math::sinh, f64::sinh, most, [3.0, 4.0]);
    check1("cosh", math::cosh, f64::cosh, most, [1.4, 2.0]);
    check1("log1p", math::log1p, f64::ln_1p, [3.0; 2], [1.4, 2.0]);

    let sigmoid = |x: f64| {
        if x < 0.0 {
            x.exp() / (1.0 + x.exp())
        } else {
            1.0 / (1.0 + (-x).exp())
        }
    };
    check1("sigmoid", math::sigmoid, sigmoid, most, [2.1, 3.0]);

    let softplus = |x: f64| {
        if x < 0.0 {
            x.exp().ln_1p()
        } else {
            x + (-x).exp().ln_1p()
        }
    };
    check1("softplus", math::softplus, softplus, most, [1.7, 3.0]);
}

#[test]
fn roots() {
    check1("cbrt", math::cbrt, f64::cbrt, [100.0; 2], [0.8, 2.0]);
    check1(
        "rsqrt",
        math::rsqrt,
        |x| 1.0 / x.sqrt(),
        [100.0; 2],
        [1.5, 1.0],
    );
    check2("hypot", math::hypot, f64::hypot, [100.0; 2], [1.0, 2.0]);
}

#[test]
fn probabilities() {
    fn exact(x: f64) -> f64 {
        erf(x)
    }

    check1("erf", math::erf, exact, [6.0; 2], [1.1, 2.0]);
}

#[test]
fn gelu_is_close() {
    let body = |b: &mut Builder, x, _| math::gelu(b, x, Flags::NONE);
    let formats = [
        (Scalar::F32, 4, f64::from(f32::EPSILON)),
        (Scalar::F64, 8, f64::EPSILON),
    ];

    for (elem, size, unit) in formats {
        let x = sample(elem, 5, 9.0);
        let out = run(&kernel(elem, body), size, [&x, &x]);
        let mut worst = (0.0, 0.0);

        for (&x, &got) in x.iter().zip(&out) {
            let [x, got] = [x, got].map(|v| number(elem, v));

            if !x.is_finite() || x > 1e30 {
                let want = if x < 0.0 { 0.0 } else { x };
                assert!(got == want || got.is_nan() && x.is_nan(), "{x} gives {got}");
                continue;
            }

            // The tail of negative numbers only has an absolute error, of a tenth of a unit.
            let want = x * erfc(-x * FRAC_1_SQRT_2) / 2.0;
            let e = (got - want).abs() / want.abs().max(0.1) / unit;

            if e > worst.0 {
                worst = (e, x);
            }
        }

        println!("gelu of {elem}: {worst:?}");
        assert!(worst.0 <= 7.5, "gelu of {elem}: {worst:?}");
    }
}
