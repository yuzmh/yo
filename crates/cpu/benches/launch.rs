//! What a launch costs besides the kernel.
//!
//! Run it with `taskset -c 0` to see launches without threads.

mod kernels;

use std::{thread, time::Duration};

use kernels::{add_points, median, numbers};
use yo_cpu::Cpu;
use yo_device::Device;
use yo_opt::{Level, optimize};
use yo_yl::Builder;

fn main() {
    let cpu = Cpu::with_cache(None, Level::Balanced).unwrap();

    let empty = cpu.compile(&Builder::new("empty").finish()).unwrap();
    for n in [1, 1000] {
        let time = median(|| cpu.launch(&*empty, [n, 1, 1], &[]).unwrap());
        println!("empty kernel, {n:>5} points {time:>10.0} ns");
    }

    let (f, _) = optimize(&add_points(), cpu.caps(), Level::Balanced).unwrap();
    let code = cpu.compile(&f).unwrap();
    let mem = [0; 3].map(|_| numbers(&cpu, 1 << 22));
    let args = mem.map(|m| m.addr);

    println!("\nz = x + y        in a row     after 1 ms of rest");
    for log in (8..=22).step_by(2) {
        let n = 1 << log;
        let run = || cpu.launch(&*code, [n, 1, 1], &args).unwrap();
        let hot = median(run);
        // Workers sleep in between, and have to be woken.
        let cold = {
            let mut times: Vec<f64> = (0..101)
                .map(|_| {
                    thread::sleep(Duration::from_millis(1));
                    let start = std::time::Instant::now();
                    run();
                    start.elapsed().as_nanos() as f64
                })
                .collect();
            times.sort_by(f64::total_cmp);
            times[50]
        };
        println!("{n:>9} {hot:>12.0} ns {cold:>14.0} ns");
    }
}
