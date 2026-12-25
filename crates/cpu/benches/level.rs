//! Kernels at each level of the optimizer, which take turns.
//!
//! `taskset -c 2 cargo bench -p yo-cpu --bench level` prints the least nanoseconds of a
//! launch at each level, and how much longer `None` and `Max` take than `Balanced`. No
//! ratio of `None` should be below 1. With names of kernels as arguments it runs only
//! those, and with `--code` it prints their code as well.

#[allow(dead_code, reason = "this needs only the kernels")]
#[path = "../../opt/benches/kern/mod.rs"]
mod kern;
mod kernels;

use std::time::Instant;

use kernels::{Kernel, add, add_points, count, dot8, matmul, numbers, softmax, sum};
use yo_cpu::Cpu;
use yo_device::{Code, Device, Level, Mem};
use yo_opt::optimize;
use yo_yl::{Access, Flags, Func, Op, ParamKind, Scalar, Val};

/// The numbers of each buffer. All of them fit into the caches.
const N: usize = 1 << 14;

/// The numbers behind them that nobody uses. Without these, elements with one index lie at
/// one place of their pages, and loads wait for stores to other buffers.
const GAP: usize = 272;

/// How often each level has its turn.
const TURNS: usize = 60;

/// The nanoseconds of a turn.
const TURN: f64 = 5e5;

fn main() {
    let levels = [Level::None, Level::Balanced, Level::Max];
    let cpus = levels.map(|level| Cpu::with_cache(None, level).unwrap());
    let mem: Vec<Mem> = (0..8).map(|_| numbers(&cpus[0], N + GAP)).collect();

    let (flags, names): (Vec<String>, Vec<String>) =
        std::env::args().skip(1).partition(|a| a.starts_with('-'));
    let prints = flags.iter().any(|f| f == "--code");

    println!(
        "{:16} {:>10} {:>10} {:>10} {:>8} {:>8}",
        "kernel", "none", "balanced", "max", "none/b", "max/b"
    );

    let mut logs = [0.0; 2];
    let mut count = 0.0;

    for (name, f, grid, extent) in all() {
        if !names.is_empty() && !names.iter().any(|n| n == name) {
            continue;
        }

        let codes: Vec<Box<dyn Code>> = (cpus.iter().zip(levels))
            .map(|(cpu, level)| {
                let (g, _) = optimize(&f, cpu.caps(), level).unwrap();
                let code = cpu.compile(&g).unwrap();

                if prints {
                    println!("--- {name}, {level:?}\n{g}\n{}", code.text());
                }

                code
            })
            .collect();

        let args = args(&f, &mem, extent);
        let time = |k: usize, times: usize| {
            let start = Instant::now();

            for _ in 0..times {
                cpus[k].launch(&*codes[k], grid, &args).unwrap();
            }

            start.elapsed().as_nanos() as f64 / times as f64
        };

        let first = (0..5).map(|_| time(0, 1)).fold(f64::MAX, f64::min);
        let times = (TURN / first).clamp(1.0, 1e5) as usize;
        let mut best = [f64::MAX; 3];

        for turn in 0..TURNS * 3 {
            // The order changes, as each one warms up the caches for the next.
            let k = (turn + turn / 3) % 3;
            best[k] = best[k].min(time(k, times));
        }

        let [none, balanced, max] = best;
        println!(
            "{name:16} {none:10.0} {balanced:10.0} {max:10.0} {:8.3} {:8.3}",
            none / balanced,
            max / balanced
        );

        logs[0] += (none / balanced).ln();
        logs[1] += (max / balanced).ln();
        count += 1.0;
    }

    let [none, max] = logs.map(|l: f64| (l / count).exp());
    println!("{:49} {none:8.3} {max:8.3}", "geometric mean");
}

/// Returns the words for the parameters of a kernel, whose extents all have one value.
fn args(f: &Func, mem: &[Mem], extent: u32) -> Vec<u64> {
    let mut mem = mem.iter();

    (f.params.iter())
        .map(|p| match p.kind {
            ParamKind::Ptr { .. } => mem.next().expect("enough buffers").addr,
            ParamKind::Scalar { .. } if p.elem.is_float() => u64::from(0.5f32.to_bits()),
            ParamKind::Scalar { .. } => u64::from(extent) & p.elem.mask(),
        })
        .collect()
}

/// Returns all kernels with their names, grids and extents.
fn all() -> Vec<(&'static str, Func, [u32; 3], u32)> {
    let n = N as u32;
    let mut out = Vec::new();

    for (name, f) in kern::kernels() {
        // The end of the array is within the grid, or before all of it but one group.
        if name == "bounds" {
            out.push(("bounds, half", f.clone(), [n / 128, 1, 1], n / 2));
            out.push(("bounds, few", f.clone(), [n / 128, 1, 1], 100));
        }

        let (grid, extent) = match name {
            "matmul" => ([8, 16, 1], 256),
            "transpose" => ([4, 4, 1], 256),
            "gemm" | "histogram" | "binary" => ([n / 64, 1, 1], 0),
            "bounds" | "prefix" => ([n / 128, 1, 1], n),
            "dot" => ([n / 1024, 1, 1], 1024),
            "nested" => ([1, 1, 1], 127),
            _ => ([n / 256, 1, 1], n),
        };
        out.push((name, f, grid, extent));
    }

    for (name, rows, cols) in [
        ("norm 64x8", 64, 8),
        ("norm 16x32", 16, 32),
        ("norm 1x256", 1, 256),
        ("norm 4x256", 4, 256),
        ("norm 4x1024", 4, 1024),
        ("norm 16x1024", 16, 1024),
    ] {
        out.push((name, kern::norm(rows, cols), [n / (rows * cols), 1, 1], 0));
    }

    let bits = n * 32;
    let reals = Scalar::F32;

    let more = [
        ("points", add_points(), n),
        ("tiles", add(reals, Op::FAdd, 256), n / 256),
        ("sum", sum(4096, false), n / 4096),
        ("sum short", sum(64, false), n / 64),
        ("dot strict", sum(4096, true), n / 4096),
        ("softmax long", softmax(1024), n / 1024),
        ("xor 1", add(Scalar::BOOL, Op::Xor, 8192), bits / 8192),
        ("count 1", count(1, 16384), bits / 16384),
        ("add 4", add(Scalar::int(4), Op::Add, 2048), bits / 8192),
        ("count 4", count(4, 4096), bits / 16384),
        ("count 8", count(8, 4096), bits / 32768),
        ("dot 8", dot8(4096), bits / 32768),
        ("add 8", add(Scalar::I8, Op::Add, 256), bits / 2048),
        ("add f16", add(Scalar::F16, Op::FAdd, 256), n / 128),
        ("matmul 4x16", matmul(4, 16, 256), 16),
        ("matmul 6x16", matmul(6, 16, 256), 16),
        ("matmul 16x32", matmul(16, 32, 256), 8),
        ("rotate", rotate(), n / 256),
        ("gather", pick(false), n / 256),
        ("scatter", pick(true), n / 256),
        ("blend", blend(), bits / 8 / 256),
    ];

    out.extend(more.map(|(name, f, groups)| (name, f, [groups, 1, 1], 0)));

    out
}

/// Two outputs that share their inputs: `(a, b) = (x c - y s, x s + y c)`.
fn rotate() -> Func {
    let mut k = Kernel::new("rotate");
    let [x, y] = ["x", "y"].map(|n| k.ptr(n, Scalar::F32, Access::Read));
    let [a, b] = ["a", "b"].map(|n| k.ptr(n, Scalar::F32, Access::Write));
    let (ty, at) = k.own(&[256]);
    let ty = ty.with(Scalar::F32);

    let [x, y] = [x, y].map(|p| k.b.load(ty, p, at));
    let [c, s] = [0.8, 0.6].map(|v| k.b.real(ty, v));
    let mut op = |op, x, y| k.b.elem(op, &[x, y], Flags::FAST);

    let (xc, ys) = (op(Op::FMul, x, c), op(Op::FMul, y, s));
    let (xs, yc) = (op(Op::FMul, x, s), op(Op::FMul, y, c));
    let u = op(Op::FSub, xc, ys);
    let v = op(Op::FAdd, xs, yc);

    k.b.store(a, at, u);
    k.b.store(b, at, v);

    k.b.finish()
}

/// Reads or writes elements in an order that the bits of their number give.
fn pick(writes: bool) -> Func {
    let mut k = Kernel::new("pick");
    let x = k.ptr("x", Scalar::F32, Access::Read);
    let y = k.ptr("y", Scalar::F32, Access::Write);
    let (index, at) = k.own(&[256]);
    let ty = index.with(Scalar::F32);

    let flip = k.b.int(index, 0x155);
    let far: Val = k.b.binary(Op::Xor, at, flip);
    let (from, to) = if writes { (at, far) } else { (far, at) };
    let v = k.b.load(ty, x, from);
    k.b.store(y, to, v);

    k.b.finish()
}

/// The mean of two images of bytes, weighted by a third: `(x a + y (255 - a) + 128) / 256`.
fn blend() -> Func {
    let mut k = Kernel::new("blend");
    let [x, y, a] = ["x", "y", "a"].map(|n| k.ptr(n, Scalar::I8, Access::Read));
    let z = k.ptr("z", Scalar::I8, Access::Write);
    let (ty, at) = k.own(&[256]);
    let wide = ty.with(Scalar::I32);
    let b = &mut k.b;

    let [x, y, a] = [x, y, a].map(|p| {
        let v = b.load(ty.with(Scalar::I8), p, at);
        b.cast(Op::Zext, v, Scalar::I32)
    });
    let [most, half, eight] = [255, 128, 8].map(|v| b.int(wide, v));

    let rest = b.binary(Op::Sub, most, a);
    let (x, y) = (b.binary(Op::Mul, x, a), b.binary(Op::Mul, y, rest));
    let sum = b.binary(Op::Add, x, y);
    let sum = b.binary(Op::Add, sum, half);
    let out = b.binary(Op::LShr, sum, eight);
    let out = b.cast(Op::Trunc, out, Scalar::I8);
    b.store(z, at, out);

    k.b.finish()
}
