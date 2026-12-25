//! Kernels with and without the optimizer, against plain Rust loops on one thread.
//!
//! Run it with `taskset -c 0` to compare one thread with one thread.

mod kernels;

use kernels::{add, add_points, count, dot8, matmul, median, numbers, softmax, sum};
use yo_cpu::Cpu;
use yo_device::{Device, Mem};
use yo_opt::{Level, optimize};
use yo_yl::{Func, Op, Scalar};

/// The elements of each buffer. All of them fit into the caches.
const N: usize = 1 << 18;

fn main() {
    let cpu = Cpu::with_cache(None, Level::Balanced).unwrap();
    let mem = [0; 3].map(|_| numbers(&cpu, N));
    let [x, y, z] = mem.map(|m| m.addr as *mut f32);
    let many = N as u32;
    println!("                        full         none         rust");

    // SAFETY: the buffers have `N` elements, and nothing else uses them meanwhile.
    let (xs, ys, zs) = unsafe {
        (
            std::slice::from_raw_parts(x, N),
            std::slice::from_raw_parts(y, N),
            std::slice::from_raw_parts_mut(z, N),
        )
    };
    let words = |v: &[f32]| {
        // SAFETY: two numbers have the size of a word, buffers are aligned to 64 bytes, and
        // every bit pattern is an integer.
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u64>(), v.len() / 2) }
    };
    let bytes = |v: &[f32]| {
        // SAFETY: as above, with a smaller alignment.
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
    };

    let both = &mem[..];
    let one = &[mem[0], mem[2]][..];
    // SAFETY: the tests of the features come first, and all indices are within bounds.
    unsafe {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            println!("the loops in Rust need AVX2 and FMA");
            return;
        }

        let rust = || rust::add(xs, ys, zs);
        row(&cpu, "add, points", &add_points(), many, both, rust);
        let rust = || rust::add(xs, ys, zs);
        row(
            &cpu,
            "add, tiles",
            &add(Scalar::F32, Op::FAdd, 256),
            many / 256,
            both,
            rust,
        );
        let rust = || rust::sum(xs, zs, 4096);
        row(&cpu, "sum", &sum(4096, false), many / 4096, both, rust);
        let rust = || rust::dot(xs, ys, zs, 4096);
        row(&cpu, "dot", &sum(4096, true), many / 4096, both, rust);
        let rust = || rust::softmax(xs, zs, 1024);
        row(&cpu, "softmax", &softmax(1024), many / 1024, one, rust);

        let bits = many * 32;
        let rust = || rust::xor(words(xs), words(ys), zs);
        row(
            &cpu,
            "xor of 1 bit",
            &add(Scalar::BOOL, Op::Xor, 8192),
            bits / 8192,
            both,
            rust,
        );
        let rust = || rust::ones(words(xs), zs, 256);
        row(
            &cpu,
            "sum of 1 bit",
            &count(1, 16384),
            bits / 16384,
            one,
            rust,
        );
        let rust = || rust::add4(bytes(xs), bytes(ys), zs);
        row(
            &cpu,
            "add of 4 bits",
            &add(Scalar::int(4), Op::Add, 2048),
            bits / 4 / 2048,
            both,
            rust,
        );
        let rust = || rust::sum4(bytes(xs), zs, 2048);
        row(
            &cpu,
            "sum of 4 bits",
            &count(4, 4096),
            bits / 4 / 4096,
            one,
            rust,
        );

        let points = bits / 8 / 4096;
        let rust = || rust::sum8(bytes(xs), zs, 4096);
        row(&cpu, "sum of 8 bits", &count(8, 4096), points, one, rust);
        let rust = || rust::dot8(bytes(xs), bytes(ys), zs, 4096);
        row(&cpu, "dot of 8 bits", &dot8(4096), points, both, rust);

        // The second one does not fit into registers.
        let rust = || rust::matmul(xs, ys, zs, 256, 256);
        let f = matmul(4, 16, 256);
        row(&cpu, "matmul, 4x16x256", &f, 256, both, rust);
        let rust = || rust::matmul(xs, ys, zs, 256, 256);
        let f = matmul(16, 32, 256);
        row(&cpu, "matmul, 16x32x256", &f, 32, both, rust);
    }
}

fn row(cpu: &Cpu, name: &str, f: &Func, points: u32, mem: &[Mem], rust: impl FnMut()) {
    print!("{name:<18}");
    for level in [Level::Balanced, Level::None] {
        let (g, _) = optimize(f, cpu.caps(), level).unwrap();
        let code = cpu.compile(&g).unwrap();
        let args: Vec<u64> = mem.iter().map(|m| m.addr).collect();
        let time = median(|| cpu.launch(&*code, [points, 1, 1], &args).unwrap());
        print!("{:>10.1} us", time / 1e3);
    }

    println!("{:>10.1} us", median(rust) / 1e3);
}

/// Plain loops, for the same instructions as the kernels.
mod rust {
    #[target_feature(enable = "avx2,fma")]
    pub fn add(x: &[f32], y: &[f32], z: &mut [f32]) {
        for ((z, x), y) in z.iter_mut().zip(x).zip(y) {
            *z = x + y;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn sum(x: &[f32], z: &mut [f32], n: usize) {
        for (z, x) in z.iter_mut().zip(x.chunks_exact(n)) {
            *z = x.iter().sum();
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn dot(x: &[f32], y: &[f32], z: &mut [f32], n: usize) {
        for ((z, x), y) in z.iter_mut().zip(x.chunks_exact(n)).zip(y.chunks_exact(n)) {
            *z = x.iter().zip(y).map(|(x, y)| x * y).sum();
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn softmax(x: &[f32], z: &mut [f32], n: usize) {
        for (z, x) in z.chunks_exact_mut(n).zip(x.chunks_exact(n)) {
            let most = x.iter().copied().fold(f32::MIN, f32::max);
            let mut all = 0.0;
            for (z, x) in z.iter_mut().zip(x) {
                *z = (x - most).exp();
                all += *z;
            }
            z.iter_mut().for_each(|z| *z /= all);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn xor(x: &[u64], y: &[u64], z: &mut [f32]) {
        for ((z, x), y) in z.as_chunks_mut::<2>().0.iter_mut().zip(x).zip(y) {
            let v = x ^ y;
            z[0] = f32::from_bits(v as u32);
            z[1] = f32::from_bits((v >> 32) as u32);
        }
    }

    #[target_feature(enable = "avx2,fma,popcnt")]
    pub fn ones(x: &[u64], z: &mut [f32], n: usize) {
        for (z, x) in z.iter_mut().zip(x.chunks_exact(n)) {
            let count: u32 = x.iter().map(|x| x.count_ones()).sum();
            *z = f32::from_bits(count);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn add4(x: &[u8], y: &[u8], z: &mut [f32]) {
        for ((z, x), y) in (z.iter_mut().zip(x.as_chunks::<4>().0)).zip(y.as_chunks::<4>().0) {
            let mut out = [0; 4];
            for ((o, x), y) in out.iter_mut().zip(x).zip(y) {
                *o = (x & 15).wrapping_add(y & 15) & 15 | (x & 0xF0).wrapping_add(y & 0xF0);
            }
            *z = f32::from_ne_bytes(out);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn sum4(x: &[u8], z: &mut [f32], n: usize) {
        for (z, x) in z.iter_mut().zip(x.chunks_exact(n)) {
            let sum: u32 = x
                .iter()
                .map(|x| u32::from(x & 15) + u32::from(x >> 4))
                .sum();
            *z = f32::from_bits(sum);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn sum8(x: &[u8], z: &mut [f32], n: usize) {
        for (z, x) in z.iter_mut().zip(x.chunks_exact(n)) {
            let sum: u32 = x.iter().map(|&x| u32::from(x)).sum();
            *z = f32::from_bits(sum);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn dot8(x: &[u8], y: &[u8], z: &mut [f32], n: usize) {
        for ((z, x), y) in z.iter_mut().zip(x.chunks_exact(n)).zip(y.chunks_exact(n)) {
            let sum: i32 = (x.iter().zip(y))
                .map(|(&x, &y)| i32::from(x as i8) * i32::from(y as i8))
                .sum();
            *z = f32::from_bits(sum as u32);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn matmul(x: &[f32], y: &[f32], z: &mut [f32], n: usize, blocks: usize) {
        for z in z.as_chunks_mut::<64>().0.iter_mut().take(blocks) {
            let mut out = [[0f32; 16]; 4];
            for (x, y) in x
                .as_chunks::<4>()
                .0
                .iter()
                .zip(y.as_chunks::<16>().0)
                .take(n)
            {
                for (out, x) in out.iter_mut().zip(x) {
                    for (o, y) in out.iter_mut().zip(y) {
                        *o = x.mul_add(*y, *o);
                    }
                }
            }
            z.copy_from_slice(out.as_flattened());
        }
    }
}
