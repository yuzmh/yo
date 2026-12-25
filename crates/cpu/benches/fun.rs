//! Functions and products of bytes, against plain Rust loops on one thread, and against
//! instructions by hand.
//!
//! Run it with `taskset -c 2` to compare one thread with one thread.

mod kernels;

use std::arch::x86_64::*;

use kernels::{Kernel, median, numbers};
use yo_cpu::Cpu;
use yo_device::{Device, Mem};
use yo_opt::{Level, optimize};
use yo_yl::{Access, Builder, Flags, Func, Op, Scalar, Val, math, word};

unsafe extern "C" {
    safe fn erf(x: f64) -> f64;
    safe fn erff(x: f32) -> f32;
}

/// The elements of each buffer, which fit into the second cache.
const N: usize = 1 << 13;

/// The elements of a tile.
const TILE: usize = 256;

/// An operation, or a function of `yo_yl::math`.
type Yo = fn(&mut Builder, Val, Flags) -> Val;

/// The same function of the library, in both precisions.
type Single = fn(f32) -> f32;
type Double = fn(f64) -> f64;

fn main() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        println!("the loops in Rust need AVX2 and FMA");
        return;
    }

    let cpu = Cpu::with_cache(None, Level::Balanced).unwrap();
    let mem = [0; 3].map(|_| numbers(&cpu, 2 * N));
    println!("nanoseconds per element       yo       rust       hand");

    functions(&cpu, &mem);
    products(&cpu, &mem);
    randoms(&cpu, &mem);
}

/// Prints the time of a kernel on `N` elements, and that of other code.
fn row(cpu: &Cpu, name: &str, f: &Func, mem: &[Mem], rust: impl FnMut(), hand: Option<f64>) {
    let (g, _) = optimize(f, cpu.caps(), Level::Balanced).unwrap();
    let code = cpu.compile(&g).unwrap();
    let args: Vec<u64> = mem.iter().map(|m| m.addr).collect();

    let grid = [(N / TILE) as u32, 1, 1];
    let yo = median(|| cpu.launch(&*code, grid, &args).unwrap());
    let rust = median(rust);
    let [yo, rust] = [yo, rust].map(|t| t / N as f64);

    print!("{name:<20}{yo:>12.3}{rust:>11.3}");

    match hand {
        Some(hand) => println!("{:>11.3}", hand / N as f64),
        None => println!(),
    }
}

/// Returns a kernel that writes what `body` makes of the elements of two buffers.
fn kernel(elem: Scalar, body: impl Fn(&mut Builder, Val, Val, Val) -> Val) -> Func {
    let mut k = Kernel::new("fun");
    let [x, y] = ["x", "y"].map(|name| k.ptr(name, elem, Access::Read));
    let z = k.ptr("z", elem, Access::Write);
    let (ty, at) = k.own(&[TILE as u32]);

    let ty = ty.with(elem);
    let [v, w] = [x, y].map(|p| k.b.load(ty, p, at));
    let out = body(&mut k.b, v, w, at);
    k.b.store(z, at, out);

    k.b.finish()
}

/// Returns buffers as numbers of a type that has no invalid bits.
///
/// # Safety
///
/// Nothing else uses the memory during `'a`, and it has `N` numbers.
unsafe fn slices<'a, T>(mem: &[Mem; 3]) -> (&'a [T], &'a [T], &'a mut [T]) {
    let [x, y, z] = mem.map(|m| m.addr as *mut T);

    // SAFETY: the caller promises that.
    unsafe {
        (
            std::slice::from_raw_parts(x, N),
            std::slice::from_raw_parts(y, N),
            std::slice::from_raw_parts_mut(z, N),
        )
    }
}

fn functions(cpu: &Cpu, mem: &[Mem; 3]) {
    let list: [(&str, Yo, Single, Double); 12] = [
        (
            "exp",
            |b, v, f| b.elem(Op::Exp, &[v], f),
            f32::exp,
            f64::exp,
        ),
        (
            "exp2",
            |b, v, f| b.elem(Op::Exp2, &[v], f),
            f32::exp2,
            f64::exp2,
        ),
        ("log", |b, v, f| b.elem(Op::Log, &[v], f), f32::ln, f64::ln),
        (
            "log2",
            |b, v, f| b.elem(Op::Log2, &[v], f),
            f32::log2,
            f64::log2,
        ),
        (
            "sin",
            |b, v, f| b.elem(Op::Sin, &[v], f),
            f32::sin,
            f64::sin,
        ),
        (
            "cos",
            |b, v, f| b.elem(Op::Cos, &[v], f),
            f32::cos,
            f64::cos,
        ),
        (
            "tanh",
            |b, v, f| b.elem(Op::Tanh, &[v], f),
            f32::tanh,
            f64::tanh,
        ),
        ("atan", math::atan, f32::atan, f64::atan),
        ("expm1", math::expm1, f32::exp_m1, f64::exp_m1),
        ("log1p", math::log1p, f32::ln_1p, f64::ln_1p),
        ("erf", math::erf, |x| erff(x), |x| erf(x)),
        ("cbrt", math::cbrt, f32::cbrt, f64::cbrt),
    ];

    // Numbers of double precision up to 8, in no order.
    let vals = (0..N).map(|k| (k * 37 % N) as f64 / N as f64 * 8.0 + 0.1);
    let bytes: Vec<u8> = vals.flat_map(f64::to_ne_bytes).collect();
    let wide = [0; 3].map(|_| cpu.alloc(bytes.len()).unwrap());
    wide[..2]
        .iter()
        .for_each(|m| cpu.write(*m, 0, &bytes).unwrap());

    for (name, yo, single, double) in list {
        // SAFETY: only this thread uses the memory, for one kernel or loop at a time.
        let (x, _, z) = unsafe { slices::<f32>(mem) };
        let f = kernel(Scalar::F32, |b, v, _, _| yo(b, v, Flags::NONE));
        let rust = || z.iter_mut().zip(x).for_each(|(z, &x)| *z = single(x));
        row(cpu, &format!("{name}, f32"), &f, mem, rust, None);

        // SAFETY: as above.
        let (x, _, z) = unsafe { slices::<f64>(&wide) };
        let f = kernel(Scalar::F64, |b, v, _, _| yo(b, v, Flags::NONE));
        let rust = || z.iter_mut().zip(x).for_each(|(z, &x)| *z = double(x));
        row(cpu, &format!("{name}, f64"), &f, &wide, rust, None);
    }

    for (name, flags) in [("pow", Flags::NONE), ("pow.afn", Flags::AFN)] {
        // SAFETY: as above.
        let (x, y, z) = unsafe { slices::<f64>(&wide) };
        let f = kernel(Scalar::F64, |b, v, w, _| b.elem(Op::Pow, &[v, w], flags));

        let rust = || {
            for ((z, &x), &y) in z.iter_mut().zip(x).zip(y) {
                *z = x.powf(y);
            }
        };
        row(cpu, &format!("{name}, f64"), &f, &wide, rust, None);
    }

    wide.into_iter().for_each(|m| cpu.free(m));
}

fn products(cpu: &Cpu, mem: &[Mem; 3]) {
    // SAFETY: only this thread uses the memory, for one kernel or loop at a time.
    let (x, y, z) = unsafe { slices::<i32>(mem) };

    // One sum for each tile of words, as a layer of a network has them.
    let mut k = Kernel::new("dot");
    let [p, q] = ["x", "y"].map(|name| k.ptr(name, Scalar::I32, Access::Read));
    let out = k.ptr("z", Scalar::I32, Access::Write);
    let (ty, at) = k.own(&[TILE as u32]);

    let [v, w] = [p, q].map(|p| k.b.load(ty, p, at));
    let zero = k.b.int(ty, 0);
    let part = k.b.elem(Op::SDot4, &[v, w, zero], Flags::NONE);
    let sum = k.b.reduce(Op::Add, part, 1);
    let i = k.b.group_id(0);
    k.b.store(out, i, sum);
    let f = k.b.finish();

    // SAFETY: AVX2 was found.
    let hand = median(|| unsafe { dot(x, y, z) });

    let rust = || {
        // SAFETY: AVX2 was found.
        unsafe { plain(x, y, z) }
    };
    row(cpu, "sum of i8 * i8 (x4)", &f, mem, rust, Some(hand));
}

/// The sums of the products of bytes, as LLVM finds them in a loop.
#[target_feature(enable = "avx2")]
fn plain(x: &[i32], y: &[i32], z: &mut [i32]) {
    for ((z, x), y) in z.iter_mut().zip(x.chunks(TILE)).zip(y.chunks(TILE)) {
        *z = (x.iter().zip(y))
            .map(|(x, y)| {
                (x.to_ne_bytes().iter().zip(y.to_ne_bytes()))
                    .map(|(&x, y)| i32::from(x.cast_signed()) * i32::from(y.cast_signed()))
                    .sum::<i32>()
            })
            .sum();
    }
}

/// The same with the instructions of AVX2 for products of 16 bits.
#[target_feature(enable = "avx2")]
fn dot(x: &[i32], y: &[i32], z: &mut [i32]) {
    let load = |v: &[i32]| {
        // SAFETY: the slice has eight words.
        unsafe { _mm256_loadu_si256(v.as_ptr().cast()) }
    };

    for ((z, x), y) in z.iter_mut().zip(x.chunks(TILE)).zip(y.chunks(TILE)) {
        let mut sums = [_mm256_setzero_si256(); 4];

        for (x, y) in x.as_chunks::<32>().0.iter().zip(y.as_chunks::<32>().0) {
            for (sum, (x, y)) in sums
                .iter_mut()
                .zip(x.as_chunks::<8>().0.iter().zip(y.as_chunks::<8>().0))
            {
                let (x, y) = (load(x), load(y));
                let odd = _mm256_madd_epi16(_mm256_srai_epi16::<8>(x), _mm256_srai_epi16::<8>(y));

                let [x, y] = [x, y].map(|v| _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(v)));
                let even = _mm256_madd_epi16(x, y);

                *sum = _mm256_add_epi32(*sum, _mm256_add_epi32(even, odd));
            }
        }

        let all = _mm256_add_epi32(
            _mm256_add_epi32(sums[0], sums[1]),
            _mm256_add_epi32(sums[2], sums[3]),
        );
        let half = _mm_add_epi32(
            _mm256_castsi256_si128(all),
            _mm256_extracti128_si256::<1>(all),
        );
        let half = _mm_add_epi32(half, _mm_unpackhi_epi64(half, half));

        *z = _mm_cvtsi128_si32(half) + _mm_extract_epi32::<1>(half);
    }
}

fn randoms(cpu: &Cpu, mem: &[Mem; 3]) {
    // SAFETY: only this thread uses the memory, for one kernel or loop at a time.
    let (_, _, z) = unsafe { slices::<u32>(mem) };

    let f = kernel(Scalar::I32, |b, _, _, at| {
        let zero = b.int(b.ty(at), 0);
        let [x, ..] = word::philox(b, [at, zero, zero, zero], [zero, zero]);
        x
    });

    let rust = || {
        for (z, k) in z.iter_mut().zip(0..) {
            *z = philox([k, 0, 0, 0], [0, 0])[0];
        }
    };
    row(cpu, "philox, 1 word of 4", &f, mem, rust, None);
}

fn philox(mut x: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let [a, b] = [(x[0], 0xD251_1F53_u64), (x[2], 0xCD9E_8D57)].map(|(x, m)| u64::from(x) * m);

        x = [
            (b >> 32) as u32 ^ x[1] ^ key[0],
            b as u32,
            (a >> 32) as u32 ^ x[3] ^ key[1],
            a as u32,
        ];
        key = [
            key[0].wrapping_add(0x9E37_79B9),
            key[1].wrapping_add(0xBB67_AE85),
        ];
    }

    x
}
