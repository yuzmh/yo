//! Kernels of Yo beside shaders that were written and tuned by hand.
//!
//! Both do the same work on the same buffers, by turns, and the clock of the device
//! measures them. Each line has the best time of the shader, then those of Yo at both
//! levels, and what part of the speed of the shader Yo reaches.

use yo_device::{Code, Device, Lang, Mem, Source};
use yo_opt::{Level, optimize};
use yo_vulkan::Vulkan;
use yo_yl::{Access, Func, Param, Scalar};

use crate::kern::{F32, matmul};

mod kern;

/// Bytes of each buffer.
const BYTES: usize = 64 << 20;

/// How often each kernel gets its turn.
const ROUNDS: u32 = 12;

/// The seconds that each turn takes about, which are few enough for the desktop.
const TURN: f64 = 0.006;

/// A shader and a kernel that do the same.
struct Pair {
    name: &'static str,

    /// The shader, its grid, and the numbers that it gets after the buffers.
    code: &'static str,
    grid: [u32; 3],
    numbers: &'static [u64],
    subgroup: u32,

    /// The kernel of Yo.
    func: Func,
    points: [u32; 3],

    /// What one launch does.
    size: f64,
    unit: &'static str,
}

struct Bench {
    device: Vulkan,
    mem: [Mem; 3],
    filter: String,
}

impl Bench {
    fn run(&self, pair: &Pair) {
        if !pair.name.contains(&self.filter) {
            return;
        }

        let text = match std::env::var("GPU_HLSL") {
            Ok(path) => std::fs::read_to_string(path).unwrap(),
            Err(_) => pair.code.into(),
        };
        let buffers = pair.func.params.len();
        let mut params: Vec<Param> = (pair.func.params.iter()).cloned().collect();
        params.extend(pair.numbers.iter().map(|_| Param::scalar("n", Scalar::I32)));

        let hand = self.device.load(&Source {
            name: pair.name,
            lang: Lang::Hlsl,
            code: text.as_bytes(),
            params: &params,
            subgroup: pair.subgroup,
        });
        let hand = hand.unwrap_or_else(|e| panic!("{e}"));

        let first = self.mem.len() - buffers;
        let args: Vec<u64> = self.mem[first..].iter().map(|m| m.addr).collect();
        let more: Vec<u64> = args.iter().chain(pair.numbers).copied().collect();

        let mut all: Vec<(Box<dyn Code>, [u32; 3], &[u64])> = vec![(hand, pair.grid, &more)];
        for level in [Level::None, Level::Full] {
            let (g, _) = optimize(&pair.func, self.device.caps(), level).unwrap();
            all.push((self.device.compile(&g).unwrap(), pair.points, &args));
        }

        let time = |k: usize, runs: u32| {
            let (code, grid, args) = &all[k];
            self.device.time(&**code, *grid, args, runs).unwrap()
        };

        let mut best = [f64::INFINITY; 3];
        for round in 0..=ROUNDS {
            for (k, best) in best.iter_mut().enumerate() {
                let runs = if round == 0 {
                    1
                } else {
                    (TURN / *best).clamp(1.0, 200.0) as u32
                };

                *best = best.min(time(k, runs));
            }
        }

        let [hand, none, full] = best.map(|t| pair.size / t * 1e-9);
        println!(
            "{:<18} {hand:>8.0} {none:>8.0} {full:>8.0} G{:<6} {:>4.0} %",
            pair.name,
            pair.unit,
            full / hand * 100.0
        );
    }
}

fn main() {
    let device = match Vulkan::open(0) {
        Ok(device) => device,
        Err(e) => return println!("skipped, as there is no device: {e}"),
    };

    let data: Vec<u8> = (0..BYTES / 4)
        .flat_map(|k| ((k % 1000) as f32 * 1e-3).to_le_bytes())
        .collect();
    let mem = [(); 3].map(|()| {
        let mem = device.alloc(BYTES).unwrap();
        device.write(mem, 0, &data).unwrap();
        mem
    });
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-'));
    let bench = Bench {
        device,
        mem,
        filter: filter.unwrap_or_default(),
    };

    println!("{:<18} {:>8} {:>8} {:>8}", "", "hand", "none", "full");

    bench.run(&Pair {
        name: "matmul",
        code: include_str!("../hlsl/matmul.hlsl"),
        grid: [16, 16, 1],
        numbers: &[1024],
        subgroup: 32,
        func: matmul(1024, std::env::var("T").map_or(16, |t| t.parse().unwrap())),
        points: [1024 / std::env::var("T").map_or(16, |t| t.parse::<u32>().unwrap()); 2]
            .map(|x| x)
            .into_iter()
            .chain([1])
            .collect::<Vec<_>>()
            .try_into()
            .unwrap(),
        size: 2.0 * 1024_f64.powi(3),
        unit: "FLOP/s",
    });
}
