//! Finds the best size of tiles for `y = a * x + y`, and compares it with tensors:
//! `cargo run --release -p yo --example tune [device]`.

use std::{env, time::Instant};

use yo::{Arg, DType, Fun, Level, Result, Tensor, Tuner, open};
use yo_yl::{Access, Builder, Func, Op, Param, Scalar, Ty};

const N: i64 = 1 << 22;

/// Builds the kernel for tiles of `size` elements.
fn kernel(size: i64) -> Func {
    let mut b = Builder::new("axpy");
    let x = b.param(Param::ptr("x", Scalar::F32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::F32, Access::ReadWrite));

    let group = b.group_id(0);
    let len = b.int(Ty::I32, size);
    let first = b.binary(Op::Mul, group, len);

    let index = b.tile(Scalar::I32, &[size as u32]);
    let first = b.splat(first, index);
    let lanes = b.iota(index);
    let at = b.binary(Op::Add, first, lanes);

    let tile = b.tile(Scalar::F32, &[size as u32]);
    let a = b.real(tile, 0.5);
    let (u, v) = (b.load(tile, x, at), b.load(tile, y, at));
    let product = b.binary(Op::FMul, a, u);
    let sum = b.binary(Op::FAdd, product, v);
    b.store(y, at, sum);

    b.finish()
}

fn main() -> Result<()> {
    let name = env::args().nth(1).unwrap_or("cpu".into());
    let device = open(&name, Level::Balanced)?;

    let x = Tensor::range(&device, 0, 1, N as usize)?.cast(DType::F32)?;
    let y = Tensor::full(&device, &[N as usize], 1.0, DType::F32)?;
    x.eval()?;
    let (from, to) = (x.array()?, y.array()?);

    let found = Tuner::new("axpy")
        .axis("B", (4..=12).map(|k| 1 << k))
        .only(|pick| N / pick["B"] < 1 << 16)
        .run(&device, &[N as usize], |pick| {
            let kernel = device.compile(&kernel(pick["B"]))?;
            let grid = [(N / pick["B"]) as u32, 1, 1];
            let args = [&from, &to];

            Ok((kernel.clone(), move || {
                kernel.launch(grid, &args.map(Arg::Array))
            }))
        })?;

    for trial in &found.trials {
        println!(
            "{:8} {:8.1} us",
            trial.pick.to_string(),
            trial.seconds * 1e6
        );
    }
    if found.is_old {
        println!("remembered from an earlier run");
    }

    // The same with tensors, which becomes one kernel too.
    let mut best = f64::INFINITY;
    for _ in 0..50 {
        let start = Instant::now();
        y.apply(Fun::Add, &x * 0.5)?;
        device.sync()?;
        best = best.min(start.elapsed().as_secs_f64());
    }
    println!("{:8} {:8.1} us", "tensor", best * 1e6);

    Ok(())
}
