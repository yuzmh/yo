//! What kernels gain if the grid and the lengths of arrays are constants.
//!
//! The first column has the time of a launch for any sizes. The others tell how many times as
//! fast it is if all sizes are constants, and if those are that `size.rs` chooses. Words on the
//! command line choose the kernels whose names contain one of them.
//!
//! Run it with `taskset -c 0`, as threads add noise.

use std::{
    env,
    sync::Arc,
    time::{Duration, Instant},
};

use yo::{Arg, Args, Array, DType, Device, Given, Kernel, Level, Program, Result, Tensor, open};
use yo_lang::{Arith, Guard, Loop, Param, Res, Trace};
use yo_yl::{Blk, Func, Inst, Op, Ty, Val};

/// How often each kernel is measured. The least time counts.
const ROUNDS: usize = 40;

/// Returns the grid and the lengths of the arrays for about so many elements.
type Plan = fn(usize) -> ([u32; 3], Vec<usize>);

const F: DType = DType::F32;

fn main() -> Result<()> {
    let device = open("cpu", Level::Balanced)?;
    let words: Vec<String> = env::args()
        .skip(1)
        .filter(|w| !w.starts_with('-'))
        .collect();
    println!("{:40} {:>10} {:>7} {:>7}", "", "ns", "all", "own");

    for (name, program, plan) in all()? {
        if !words.is_empty() && !words.iter().any(|w| name.contains(w.as_str())) {
            continue;
        }

        for n in [64, 1000, 1024, 16_000, 1 << 14, 1_000_000] {
            let (grid, lens) = plan(n);
            let [general, all, own] = times(&device, &program, grid, &lens)?;

            println!(
                "{:40} {general:>10.0} {:>7.2} {:>7.2}",
                format!("{name}, {n}"),
                general / all,
                general / own
            );
        }
    }

    Ok(())
}

fn program(
    name: &str,
    params: Vec<Param>,
    body: impl Fn(&Trace, &Args<'_>) -> Res<()> + Send + Sync + 'static,
) -> Result<Program> {
    Program::new(name, vec![], params, body)
}

fn all() -> Result<Vec<(&'static str, Program, Plan)>> {
    let xy = || vec![Param::ptr("x", F), Param::ptr("y", F)];
    let one = |n: usize| ([n.div_ceil(64) as u32, 1, 1], vec![n, n]);

    Ok(vec![
        (
            "add, checked",
            program("add", xy(), |t, a| {
                let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                let i = t.range(64, 0)?;
                let v = t.load_with(x, i, None, Guard::INSIDE, None)?;
                t.store_with(y, i, t.add(v, 1.5)?, Guard::INSIDE)
            })?,
            one,
        ),
        (
            "blur, checked",
            program("blur", xy(), |t, a| {
                let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                let i = t.range(64, 0)?;
                let mut sum = t.cast(0, F)?;
                for d in -2..=2 {
                    let v = t.load_with(x, t.add(i, d)?, None, Guard::INSIDE, None)?;
                    sum = t.add(sum, v)?;
                }
                t.store_with(y, i, t.div(sum, 5.0)?, Guard::INSIDE)
            })?,
            one,
        ),
        (
            "add, points",
            program("points", xy(), |t, a| {
                let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                let i = t.group_id(0)?;
                t.store(y, i, t.add(t.load(x, i)?, 1.5)?)
            })?,
            |n| ([n as u32, 1, 1], vec![n, n]),
        ),
        (
            "ring, i % size",
            program("ring", xy(), |t, a| {
                let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                let i = t.range(64, 0)?;
                let j = t.rem(t.add(i, 1)?, t.size(x)?)?;
                t.store(y, i, t.add(t.load(x, j)?, 1.5)?)
            })?,
            |n| {
                (
                    [n.div_ceil(64) as u32, 1, 1],
                    vec![n, n.next_multiple_of(64)],
                )
            },
        ),
        (
            "blur of columns, by grid",
            program("columns", xy(), |t, a| {
                let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                let (i, j, w) = (t.group_id(0)?, t.group_id(1)?, t.grid(0)?);
                let at = t.add(t.mul(j, w)?, i)?;
                let v = t.add(t.load(x, at)?, t.load(x, t.add(at, w)?)?)?;
                let v = t.add(v, t.load(x, t.add(t.add(at, w)?, w)?)?)?;
                t.store(y, at, v)
            })?,
            |n| {
                let w = n.isqrt();
                ([w as u32, w as u32, 1], vec![w * w + 2 * w, w * w])
            },
        ),
        (
            "tiles of rows, by grid",
            program("tiles", xy(), |t, a| {
                let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                let row = t.mul(t.mul(t.group_id(1)?, t.grid(0)?)?, 64)?;
                let at = t.add(row, t.range(64, 0)?)?;
                t.store(y, at, t.add(t.load(x, at)?, 1.5)?)
            })?,
            |n| {
                let w = (n.isqrt() / 64).max(1);
                let h = n / w / 64;
                ([w as u32, h as u32, 1], vec![w * h * 64, w * h * 64])
            },
        ),
        (
            "place, i / size and i % size",
            program(
                "place",
                vec![Param::ptr("x", F), Param::ptr("y", F), Param::ptr("w", F)],
                |t, a| {
                    let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                    let (i, w) = (t.group_id(0)?, t.size(a.ptr("w")?)?);
                    let at = t.add(t.mul(t.modulo(i, w)?, w)?, t.floor_div(i, w)?)?;
                    t.store(y, i, t.load(x, at)?)
                },
            )?,
            |n| {
                let w = n.isqrt();
                ([(w * w) as u32, 1, 1], vec![w * w, w * w, w])
            },
        ),
        (
            "transpose by grid",
            program("transpose", xy(), |t, a| {
                let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                let (i, j) = (t.group_id(0)?, t.group_id(1)?);
                let from = t.add(t.mul(j, t.grid(0)?)?, i)?;
                let to = t.add(t.mul(i, t.grid(1)?)?, j)?;
                t.store(y, to, t.load(x, from)?)
            })?,
            |n| {
                let w = n.isqrt();
                ([w as u32, w as u32, 1], vec![w * w, w * w])
            },
        ),
        (
            "filter of 3",
            program(
                "filter",
                vec![Param::ptr("x", F), Param::ptr("y", F), Param::ptr("w", F)],
                |t, a| {
                    let (x, y, w) = (a.ptr("x")?, a.ptr("y")?, a.ptr("w")?);
                    let i = t.range(64, 0)?;
                    let zero = t.broadcast_to(t.cast(0, F)?, &[64])?;
                    let [sum] = t.for_loop(
                        Loop::new(0, t.cast(t.size(w)?, DType::I32)?),
                        [zero.into()],
                        |k, [sum]| {
                            let v = t.load(x, t.add(i, k)?)?;
                            Ok([t.add(sum, t.mul(v, t.load(w, k)?)?)?.into()])
                        },
                    )?;
                    t.store(y, i, sum)
                },
            )?,
            |n| ([n.div_ceil(64) as u32, 1, 1], vec![n + 64 + 3, n + 64, 3]),
        ),
        (
            "filter of 8",
            program(
                "filter",
                vec![Param::ptr("x", F), Param::ptr("y", F), Param::ptr("w", F)],
                |t, a| {
                    let (x, y, w) = (a.ptr("x")?, a.ptr("y")?, a.ptr("w")?);
                    let i = t.range(64, 0)?;
                    let zero = t.broadcast_to(t.cast(0, F)?, &[64])?;
                    let [sum] = t.for_loop(
                        Loop::new(0, t.cast(t.size(w)?, DType::I32)?),
                        [zero.into()],
                        |k, [sum]| {
                            let v = t.load(x, t.add(i, k)?)?;
                            Ok([t.add(sum, t.mul(v, t.load(w, k)?)?)?.into()])
                        },
                    )?;
                    t.store(y, i, sum)
                },
            )?,
            |n| ([n.div_ceil(64) as u32, 1, 1], vec![n + 64 + 8, n + 64, 8]),
        ),
        (
            "filter of 16",
            program(
                "filter",
                vec![Param::ptr("x", F), Param::ptr("y", F), Param::ptr("w", F)],
                |t, a| {
                    let (x, y, w) = (a.ptr("x")?, a.ptr("y")?, a.ptr("w")?);
                    let i = t.range(64, 0)?;
                    let zero = t.broadcast_to(t.cast(0, F)?, &[64])?;
                    let [sum] = t.for_loop(
                        Loop::new(0, t.cast(t.size(w)?, DType::I32)?),
                        [zero.into()],
                        |k, [sum]| {
                            let v = t.load(x, t.add(i, k)?)?;
                            Ok([t.add(sum, t.mul(v, t.load(w, k)?)?)?.into()])
                        },
                    )?;
                    t.store(y, i, sum)
                },
            )?,
            |n| ([n.div_ceil(64) as u32, 1, 1], vec![n + 64 + 16, n + 64, 16]),
        ),
        (
            "filter of 32",
            program(
                "filter",
                vec![Param::ptr("x", F), Param::ptr("y", F), Param::ptr("w", F)],
                |t, a| {
                    let (x, y, w) = (a.ptr("x")?, a.ptr("y")?, a.ptr("w")?);
                    let i = t.range(64, 0)?;
                    let zero = t.broadcast_to(t.cast(0, F)?, &[64])?;
                    let [sum] = t.for_loop(
                        Loop::new(0, t.cast(t.size(w)?, DType::I32)?),
                        [zero.into()],
                        |k, [sum]| {
                            let v = t.load(x, t.add(i, k)?)?;
                            Ok([t.add(sum, t.mul(v, t.load(w, k)?)?)?.into()])
                        },
                    )?;
                    t.store(y, i, sum)
                },
            )?,
            |n| ([n.div_ceil(64) as u32, 1, 1], vec![n + 64 + 32, n + 64, 32]),
        ),
        (
            "nbody, loop over size",
            program("nbody", xy(), |t, a| {
                let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                let i = t.group_id(0)?;
                let me = t.load(x, i)?;
                let zero = t.cast(0, F)?;
                let [sum] = t.for_loop(
                    Loop::new(0, t.cast(t.size(x)?, DType::I32)?),
                    [zero.into()],
                    |k, [sum]| {
                        let d = t.sub(t.load(x, k)?, me)?;
                        Ok([t.add(sum, t.mul(d, d)?)?.into()])
                    },
                )?;
                t.store(y, i, sum)
            })?,
            |n| {
                let n = n.isqrt();
                ([n as u32, 1, 1], vec![n, n])
            },
        ),
        (
            "rows, tiles summed",
            program("rows", xy(), |t, a| {
                let (x, y) = (a.ptr("x")?, a.ptr("y")?);
                let g = t.group_id(0)?;
                let i = t.range(64, 0)?;
                let v = t.load_with(x, i, None, Guard::INSIDE, None)?;
                t.store(y, g, t.reduce(v, Arith::Add, None, false)?)
            })?,
            |n| ([n.div_ceil(64) as u32, 1, 1], vec![n, n.div_ceil(64)]),
        ),
    ])
}

/// Returns the nanoseconds of a launch with the general kernel, with one that knows all sizes,
/// and with the one that `Launch::compile` gives.
fn times(device: &Device, program: &Program, grid: [u32; 3], lens: &[usize]) -> Result<[f64; 3]> {
    let tensors: Result<Vec<Tensor>> = (lens.iter())
        .map(|&len| {
            let all: Vec<f32> = (0..len).map(|k| (k % 7) as f32).collect();

            Tensor::new(device, &all, &[len])
        })
        .collect();
    let tensors = tensors?;

    let given: Vec<Given> = tensors.iter().map(Given::from).collect();
    let launch = program.prepare(grid, &given, &[])?;
    let general = launch.variant().kernel.clone();
    let source = general.source();

    let arrays: Result<Vec<Array>> = tensors.iter().map(Tensor::array).collect();
    let arrays = arrays?;
    let mut args: Vec<Arg> = arrays.iter().map(Arg::Array).collect();
    let mut words = vec![0; lens.len()];

    for p in &source.params[lens.len()..] {
        let of = p.name.trim_end_matches(".size");
        let k = source.params.iter().position(|p| p.name == of);
        let len = lens[k.expect("the array exists")] as u64;

        words.push(len);
        args.push(Arg::Bits(len));
    }

    let all = device.compile(&fixed(source, grid, &words))?;

    measure(&[general, all, launch.compile()?], grid, &args)
}

/// Returns a kernel with constants for all sizes.
fn fixed(f: &Func, grid: [u32; 3], words: &[u64]) -> Func {
    let mut f = f.clone();
    let mut to: Vec<Val> = (0..f.len() as u32).map(Val).collect();
    let mut bounds = Vec::new();

    for v in to.clone() {
        let inst = *f.inst(v);

        match inst.op {
            Op::Param if words[v.idx()] != 0 => {
                to[v.idx()] = f.constant(inst.ty, words[v.idx()]);
            }

            Op::Grid => to[v.idx()] = f.constant(Ty::I32, grid[usize::from(inst.sub)].into()),

            Op::GroupId => {
                let id = f.draft(inst);
                let n = f.constant(Ty::I32, grid[usize::from(inst.sub)].into());
                let less = f.draft(Inst::new(Op::Slt, Ty::BOOL, &[id, n]));
                let assume = f.draft(Inst::new(Op::Assume, Ty::VOID, &[less]));

                bounds.extend([id, less, assume]);
            }

            _ => {}
        }
    }

    f.rename(|v| to.get(v.idx()).copied().unwrap_or(v));
    f.block_mut(Blk::ENTRY).splice(0..0, bounds);

    f
}

/// Returns the least nanoseconds of a launch of each kernel. They take turns.
fn measure<const N: usize>(
    kernels: &[Arc<Kernel>; N],
    grid: [u32; 3],
    args: &[Arg],
) -> Result<[f64; N]> {
    let time = |kernel: &Kernel, count: u32| -> Result<Duration> {
        let start = Instant::now();
        for _ in 0..count {
            kernel.launch(grid, args)?;
        }

        Ok(start.elapsed())
    };

    let mut count = 1;
    while time(&kernels[0], count)? < Duration::from_micros(500) {
        count *= 2;
    }

    let mut best = [f64::MAX; N];

    for _ in 0..ROUNDS {
        for (kernel, best) in kernels.iter().zip(&mut best) {
            *best = best.min(time(kernel, count)?.as_nanos() as f64 / f64::from(count));
        }
    }

    Ok(best)
}
