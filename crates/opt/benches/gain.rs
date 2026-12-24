//! What the passes make of typical kernels.
//!
//! `cargo bench -p yo-opt --bench gain` prints one line for each kernel and device:
//!
//! - `us`: the time to optimize, in microseconds,
//! - `threads`: the threads of a group,
//! - `cost`: what all of them compute and wait, weighted by how often it runs,
//! - `loads`, `stores`: how many accesses to memory of any kind they make,
//! - `bars`: how often they wait for each other,
//! - `priv`, `shared`: bytes of memory of the thread and the group,
//! - `insts`: the size of the kernel.
//!
//! These numbers are estimates: a loop with an unknown end runs 16 times, and the
//! first arm of a condition is the likely one. A pass is worth its time if it lowers
//! them clearly. With names of kernels as arguments it also prints their code.

mod kern;

use std::time::Instant;

use kern::{Sum, cpu, gpu, kernels};
use yo_device::Caps;
use yo_opt::{Level, optimize};
use yo_yl::{Func, verify};

fn main() {
    let names: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();

    println!(
        "{:10} {:4} {:>7} {:>7} {:>8} {:>7} {:>7} {:>5} {:>6} {:>6} {:>6}",
        "kernel",
        "for",
        "us",
        "threads",
        "cost",
        "loads",
        "stores",
        "bars",
        "priv",
        "shared",
        "insts"
    );

    let mut total = [0.0; 3];

    for (name, f) in kernels() {
        if !names.is_empty() && !names.iter().any(|n| n == name) {
            continue;
        }

        verify(&f).unwrap_or_else(|e| panic!("{name}: {e}\n{f}"));

        for (target, caps) in [("cpu", cpu()), ("gpu", gpu())] {
            let (g, time) = timed(&f, &caps);
            verify(&g).unwrap_or_else(|e| panic!("{name}: {e}\n{g}"));

            let sum = Sum::new(&g);
            let n = g.threads;
            let [cost, loads, stores] = [sum.cost, sum.loads, sum.stores].map(|v| v * f64::from(n));

            println!(
                "{name:10} {target:4} {time:7.0} {n:7} {cost:8.0} {loads:7.0} {stores:7.0} {:5.0} {:6} {:6} {:6}",
                sum.barriers, sum.private, sum.shared, sum.insts
            );

            total[0] += time;
            total[1] += cost.ln();
            total[2] += 1.0;

            if !names.is_empty() {
                println!("{g}\n");
            }
        }
    }

    println!(
        "{:15} {:7.0} {:16.0}  (sum of the times, geometric mean of the costs)",
        "all",
        total[0],
        (total[1] / total[2]).exp()
    );
}

/// Returns the optimized kernel and the least time that this takes in microseconds, as
/// others may use the machine.
fn timed(f: &Func, caps: &Caps) -> (Func, f64) {
    let mut least = f64::MAX;
    let mut out = None;

    for _ in 0..30 {
        let start = Instant::now();
        let (g, _) = optimize(f, caps, Level::Balanced).unwrap_or_else(|e| panic!("{e}\n{f}"));

        least = least.min(start.elapsed().as_secs_f64() * 1e6);
        out = Some(g);
    }

    (out.expect("it ran"), least)
}
