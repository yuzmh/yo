//! What launches and copies cost besides the kernel.
//!
//! This runs on a card, so it only does something if `YO_ROCM=1` is set.

use std::{env, time::Instant};

use yo_device::{Device, Level, Mem};
use yo_rocm::Rocm;
use yo_yl::Builder;

/// Returns the median of the seconds that a function takes.
fn median(mut f: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..101)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);

    times[50]
}

fn launches(rocm: &Rocm) {
    let empty = rocm.compile(&Builder::new("empty").finish()).unwrap();
    let launch = || rocm.launch(&*empty, [1, 1, 1], &[]).unwrap();

    launch();
    rocm.sync().unwrap();

    // Few enough that the queue of the card does not fill up.
    let count = 200;
    let time = median(|| {
        for _ in 0..count {
            launch();
        }
    });
    println!("launch           {:>9.2} us", time * 1e6 / f64::from(count));

    let time = median(|| {
        launch();
        rocm.sync().unwrap();
    });
    println!("launch and sync  {:>9.2} us", time * 1e6);
}

fn copies(rocm: &Rocm, mem: Mem) {
    println!("\n    bytes        write   write and sync         read");

    for log in (2..=26).step_by(4) {
        let mut data = vec![1; 1 << log];

        let write = median(|| rocm.write(mem, 0, &data).unwrap());
        rocm.sync().unwrap();
        let whole = median(|| {
            rocm.write(mem, 0, &data).unwrap();
            rocm.sync().unwrap();
        });
        let read = median(|| rocm.read(mem, 0, &mut data).unwrap());

        let [write, whole, read] = [write, whole, read].map(|t| t * 1e6);
        println!(
            "{:>9} {write:>9.1} us {whole:>13.1} us {read:>9.1} us",
            1 << log
        );
    }
}

fn bandwidth(rocm: &Rocm, mem: Mem) {
    let mut data = vec![1; mem.bytes];
    let rate = |time: f64| mem.bytes as f64 / time / 1e9;

    let write = median(|| {
        rocm.write(mem, 0, &data).unwrap();
        rocm.sync().unwrap();
    });
    let read = median(|| rocm.read(mem, 0, &mut data).unwrap());

    println!("\nto the card      {:>9.2} GB/s", rate(write));
    println!("from the card    {:>9.2} GB/s", rate(read));
}

fn main() {
    if env::var("YO_ROCM").is_err() {
        println!("skipped: YO_ROCM=1 is not set");
        return;
    }

    let rocm = Rocm::with_cache(0, None, Level::Balanced).unwrap();
    println!("{}\n", rocm.caps().name);

    let mem = rocm.alloc(256 << 20).unwrap();
    launches(&rocm);
    copies(&rocm, mem);
    bandwidth(&rocm, mem);

    let time = median(|| rocm.free(rocm.alloc(1 << 20).unwrap()));
    println!("alloc and free   {:>9.3} us", time * 1e6);
}
