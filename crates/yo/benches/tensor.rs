//! Expressions of tensors, on the device whose name `YO_DEVICE` has, or else on the CPU.
//!
//! The sizes of tiles and the number of groups in `plan.rs` and `dot.rs` come from these
//! times. Words on the command line choose the lines whose names contain one of them.

use std::{
    env,
    hint::black_box,
    time::{Duration, Instant},
};

use yo::{DType, Device, Level, Result, Tensor, open};

/// The time that one measurement takes at least.
const LEAST: Duration = Duration::from_millis(5);

/// How often each expression is measured. The least time counts.
const ROUNDS: usize = 12;

/// What one round computes.
type Work<'a> = &'a dyn Fn() -> Result<Tensor>;

struct Bench {
    device: Device,
    words: Vec<String>,
}

fn main() -> Result<()> {
    let name = env::var("YO_DEVICE").unwrap_or_else(|_| "cpu".into());
    let device = open(&name, Level::Balanced)?;
    println!("{}: {}", name, device.caps().name);

    // Cargo adds an option.
    let words = env::args().skip(1).filter(|w| !w.starts_with('-'));
    let bench = Bench {
        device,
        words: words.collect(),
    };

    bench.elements()?;
    bench.sums()?;

    bench.products()
}

impl Bench {
    fn random(&self, shape: &[usize]) -> Result<Tensor> {
        let out = Tensor::uniform(&self.device, shape, [0.0, 1.0], 1, DType::F32)?;
        out.eval()?;

        Ok(out)
    }

    /// Prints the least time of an expression in microseconds.
    fn row(&self, name: &str, work: Work) -> Result<()> {
        if !self.words.is_empty() && !self.words.iter().any(|w| name.contains(w.as_str())) {
            return Ok(());
        }

        let time = |count: u32| -> Result<Duration> {
            let start = Instant::now();
            for _ in 0..count {
                black_box(work()?).eval()?;
            }
            self.device.sync()?;

            Ok(start.elapsed())
        };

        // The first round compiles.
        time(1)?;
        let mut count = 1;
        while time(count)? < LEAST {
            count *= 2;
        }

        let mut best = Duration::MAX;
        for _ in 0..ROUNDS {
            best = best.min(time(count)?);
        }
        println!(
            "{name:<32}{:>12.2}",
            best.as_secs_f64() * 1e6 / f64::from(count)
        );

        Ok(())
    }

    /// Each element of the result follows from one of each operand.
    fn elements(&self) -> Result<()> {
        let [x, y] = [self.random(&[1 << 22])?, self.random(&[1 << 22])?];
        let [small, few] = [self.random(&[64])?, self.random(&[1 << 20, 3])?];
        let square = self.random(&[2048, 2048])?;
        let (column, triple) = (self.random(&[2048, 1])?, self.random(&[3])?);

        self.row("map, 64", &|| Ok(&small * 2.0 + 1.0))?;
        self.row("map", &|| Ok((&x * &y + 1.0) * &x))?;
        self.row("map, exp", &|| x.exp())?;
        self.row("map, transposed", &|| square.transpose()?.renew())?;
        self.row("map, times a column", &|| square.mul(&column))?;
        self.row("map, rows of 3", &|| few.mul(&triple))?;
        self.row("map, to u8", &|| (&x * 255.0).cast(DType::U8))?;
        self.row("map, to bits", &|| x.lt(&y))?;

        for bits in [10, 16, 18, 20, 22, 24] {
            let len = 1 << bits;
            let full = || Tensor::full(&self.device, &[len], 3, DType::F32);
            self.row(&format!("filled, {len}"), &full)?;

            let part = self.random(&[len])?;
            let again = || part.fill(3).map(|()| part.clone());
            self.row(&format!("filled again, {len}"), &again)?;
        }

        Ok(())
    }

    /// Combinations, whose steps groups share.
    fn sums(&self) -> Result<()> {
        let x = self.random(&[1 << 22])?;
        let shapes = [[2048, 2048], [1 << 15, 128], [1 << 14, 200], [1 << 20, 3]];

        self.row("sum", &|| x.sum(..))?;
        self.row("running sum", &|| x.cumsum(0))?;

        for shape in shapes {
            let x = self.random(&shape)?;
            let name = |what: &str| format!("{what}, {} x {}", shape[0], shape[1]);

            self.row(&name("rows"), &|| x.sum(1))?;
            self.row(&name("columns"), &|| x.sum(0))?;
            self.row(&name("running rows"), &|| x.cumsum(1))?;
            self.row(&name("running columns"), &|| x.cumsum(0))?;
        }

        Ok(())
    }

    fn products(&self) -> Result<()> {
        for n in [8, 64, 512, 1024] {
            let [a, b] = [self.random(&[n, n])?, self.random(&[n, n])?];
            self.row(&format!("matmul, {n}"), &|| a.matmul(&b))?;
        }

        let a = self.random(&[1024, 1024])?;
        let batch = self.random(&[1 << 12, 4, 4])?;
        let some = self.random(&[128, 128, 128])?;
        let row = self.random(&[1024])?;

        self.row("matmul, turned", &|| a.matmul(&a.transpose()?))?;
        self.row("matmul, 4096 x 4", &|| batch.matmul(&batch))?;
        self.row("matmul, 128 x 128", &|| some.matmul(&some))?;

        self.row("matmul, vector", &|| a.matmul(&row))
    }
}
