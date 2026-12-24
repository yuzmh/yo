//! What it costs to compile and launch kernels, and to copy memory.

use std::time::{Duration, Instant};

use yo_device::{Code, Device, Mem};
use yo_opt::{Level, optimize};
use yo_vulkan::Vulkan;
use yo_yl::{Access, Builder, Flags, Func, Op, Param, Scalar, Ty};

/// Returns the median time of `f` over a number of runs.
fn median(runs: usize, mut f: impl FnMut()) -> Duration {
    let mut times: Vec<Duration> = (0..runs)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed()
        })
        .collect();
    times.sort_unstable();

    times[runs / 2]
}

/// Adds one to each element.
fn step() -> Func {
    let mut b = Builder::new("step");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I32, Access::Write));
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let one = b.int(Ty::I32, 1);
    let v = b.binary(Op::Add, v, one);
    b.store(y, i, v);

    b.finish()
}

/// The softmax of a row, with a constant that makes each kernel new to all caches.
fn softmax(salt: f64) -> Func {
    let mut b = Builder::new("softmax");
    let x = b.param(Param::ptr("x", Scalar::F32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::F32, Access::Write));
    let t = b.tile(Scalar::I32, &[512]);
    let i = b.group_id(0);
    let size = b.int(Ty::I32, 512);
    let base = b.elem(Op::Mul, &[i, size], Flags::NSW | Flags::NUW);
    let base = b.splat(base, t);
    let lane = b.iota(t);
    let at = b.elem(Op::Add, &[base, lane], Flags::NSW | Flags::NUW);

    let v = b.load(t.with(Scalar::F32), x, at);
    let most = b.reduce(Op::FMax, v, 1);
    let most = b.splat(most, t);
    let v = b.binary(Op::FSub, v, most);
    let v = b.unary(Op::Exp, v);
    let sum = b.reduce(Op::FAdd, v, 1);
    let sum = b.splat(sum, t);
    let v = b.binary(Op::FDiv, v, sum);
    let salt = b.real(t.with(Scalar::F32), salt);
    let v = b.binary(Op::FMul, v, salt);
    b.store(y, at, v);

    b.finish()
}

fn launches(device: &Vulkan, code: &dyn Code, [x, y, z]: [Mem; 3]) {
    let grid = [64, 1, 1];
    let once = |k: usize, chained: bool| {
        let args = match (chained, k % 2) {
            (true, 1) => [y.addr, x.addr],
            _ => [x.addr, y.addr],
        };

        device.launch(code, grid, &args).unwrap();
    };

    let time = median(2001, || {
        once(0, false);
        device.sync().unwrap();
    });
    println!("launch and wait           {time:>10.2?}");

    let mut word = [0; 4];
    let time = median(2001, || {
        device.write(x, 0, &[1; 4]).unwrap();
        once(0, false);
        device.read(y, 0, &mut word).unwrap();
    });
    println!("write, launch and read    {time:>10.2?}");

    for (name, chained) in [("dependent", true), ("overwriting", false)] {
        let n = 10_000;
        let mut recorded = Duration::ZERO;
        let time = median(9, || {
            let start = Instant::now();
            (0..n).for_each(|k| once(k, chained));
            recorded = start.elapsed();
            device.sync().unwrap();
        });
        println!(
            "{name:<12} launches     {:>10.2?} each, {:.2?} until the call returns",
            time / n as u32,
            recorded / n as u32
        );
    }

    // Reads the same and writes different buffers, so that nothing waits.
    let n = 10_000;
    let time = median(9, || {
        for k in 0..n {
            let to = if k % 2 == 0 { y } else { z };
            device.launch(code, grid, &[x.addr, to.addr]).unwrap();
        }

        device.sync().unwrap();
    });
    println!("two outputs  launches     {:>10.2?} each", time / n);
}

fn copies(device: &Vulkan) {
    for shift in [12, 20, 27] {
        let bytes = 1usize << shift;
        let mem = device.alloc(bytes).unwrap();
        let mut data = vec![3u8; bytes];
        let runs = if shift > 20 { 9 } else { 201 };

        let up = median(runs, || {
            device.write(mem, 0, &data).unwrap();
            device.sync().unwrap();
        });
        let down = median(runs, || device.read(mem, 0, &mut data).unwrap());
        let speed = |t: Duration| bytes as f64 / t.as_secs_f64() / 1e9;
        println!(
            "copy {:>6} KiB   write {up:>9.2?} {:>6.2} GB/s   read {down:>9.2?} {:>6.2} GB/s",
            bytes >> 10,
            speed(up),
            speed(down)
        );
        device.free(mem);
    }
}

fn stages(device: &Vulkan) {
    for level in [Level::None, Level::Balanced] {
        // Neighbors of 1 in single precision, others in each run.
        let mut salt = std::process::id().wrapping_mul(1 << 8) % (1 << 23);
        let mut fresh = || {
            salt += 1;
            softmax(f64::from(f32::from_bits(1f32.to_bits() + salt)))
        };

        let f = fresh();
        let opt = median(51, || drop(optimize(&f, device.caps(), level).unwrap()));
        let (first, _) = optimize(&f, device.caps(), level).unwrap();
        let code = device.compile(&first).unwrap();
        let again = median(51, || drop(device.compile(&first).unwrap()));

        let kernels: Vec<Func> = (0..21)
            .map(|_| optimize(&fresh(), device.caps(), level).unwrap().0)
            .collect();
        let mut next = kernels.iter();
        let new = median(21, || drop(device.compile(next.next().unwrap()).unwrap()));

        println!(
            "softmax {level:?}: optimize {opt:.2?}, compile {new:.2?}, again {again:.2?} \
             ({} bytes of SPIR-V)",
            code.bytes()
        );
    }
}

fn main() {
    let device = match Vulkan::open(0) {
        Ok(device) => device,
        Err(e) => return println!("skipped, as there is no device: {e}"),
    };

    let start = Instant::now();
    Vulkan::open(0).unwrap();
    println!("{}: opens in {:.2?}", device.caps().name, start.elapsed());

    let code = device.compile(&step()).unwrap();
    let mem = [(); 3].map(|()| device.alloc(256).unwrap());
    launches(&device, &*code, mem);
    copies(&device);
    stages(&device);
}
