//! The search for constants.

use std::{cell::Cell, env, fs, process, sync::Arc, thread::sleep, time::Duration};

use yo::{Arg, Array, Device, Error, Kernel, Level, Pick, Result, Tuner, open};
use yo_yl::{Access, Builder, Param, Scalar, Ty};

/// Builds a kernel that writes a constant.
fn put(device: &Device, value: i64) -> Result<Arc<Kernel>> {
    let mut b = Builder::new("put");
    let y = b.param(Param::ptr("y", Scalar::I32, Access::Write));
    let i = b.group_id(0);
    let v = b.int(Ty::I32, value);
    b.store(y, i, v);

    device.compile(&b.finish())
}

/// A launch that is never reached.
type Launch = fn() -> Result<()>;

fn data(device: &Device) -> Array {
    device.array(Scalar::I32, 1).unwrap()
}

#[test]
fn a_small_space_is_tried_as_a_whole() {
    let device = open("ref", Level::Balanced).unwrap();
    let data = data(&device);

    let found = Tuner::new("small")
        .axis("A", [30, 10, 20])
        .axis("B", [1, 2])
        .only(|pick| pick["A"] != 20 || pick["B"] == 1)
        .remember(false)
        .rounds(2)
        .run(&device, &[], |pick| {
            let (kernel, time) = (put(&device, pick["A"])?, pick["A"] * pick["B"]);
            if time == 60 {
                return Err(Error::new("too large"));
            }

            let data = &data;
            Ok((kernel.clone(), move || {
                sleep(Duration::from_micros(100 * time as u64));
                kernel.launch([1; 3], &[Arg::Array(data)])
            }))
        })
        .unwrap();

    assert_eq!(found.best().to_string(), "A=10, B=1");
    assert_eq!((found.trials.len(), found.failed.len()), (4, 1));
    assert!(found.trials.is_sorted_by(|a, b| a.seconds <= b.seconds));
}

#[test]
fn a_large_space_is_searched() {
    let device = open("ref", Level::Balanced).unwrap();
    let data = data(&device);

    // The time grows with the distance from A=5, B=3 and C=7.
    let cost =
        |pick: &Pick<i64>| (pick["A"] - 5).abs() + (pick["B"] - 3).abs() + (pick["C"] - 7).abs();
    let found = Tuner::new("large")
        .axis("A", 0..12)
        .axis("B", 0..12)
        .axis("C", 0..12)
        .remember(false)
        .seconds(2.0)
        .run(&device, &[], |pick| {
            let kernel = put(&device, 1)?;
            let time = Duration::from_micros(200 + 300 * cost(pick) as u64);

            let data = &data;
            Ok((kernel.clone(), move || {
                sleep(time);
                kernel.launch([1; 3], &[Arg::Array(data)])
            }))
        })
        .unwrap();

    assert_eq!(found.best().to_string(), "A=5, B=3, C=7");
    assert!(found.trials.len() < 12 * 12 * 12);
}

#[test]
fn impossible_spaces_are_errors() {
    let device = open("ref", Level::Balanced).unwrap();
    let tuner = Tuner::new("none").axis("A", 0..1000).only(|_| false);
    let found = tuner
        .remember(false)
        .run(&device, &[], |_| Ok((put(&device, 1)?, || Ok(()))));
    assert!(found.is_err());

    fn failed() -> Result<(Arc<Kernel>, Launch)> {
        Err(Error::new("this one"))
    }

    let tuner = Tuner::new("broken").axis("A", [1]).remember(false);
    let found = tuner.run(&device, &[], |_| failed());
    assert_eq!(found.unwrap_err().0, "this one");
}

#[test]
fn results_are_remembered() {
    let device = open("ref", Level::Balanced).unwrap();
    let data = data(&device);

    let folder = env::temp_dir().join(format!("yo-tune-{}", process::id()));
    // SAFETY: only Rust code of this process reads the environment, and it has a lock.
    unsafe { env::set_var("XDG_CACHE_HOME", &folder) };
    let builds = Cell::new(0);
    let run = |size: usize, code: i64| {
        let tuner = Tuner::new("kept").axis("A", [1, 2]).rounds(1);

        tuner.run(&device, &[size], |_| {
            builds.set(builds.get() + 1);
            let kernel = put(&device, code)?;
            let data = &data;

            Ok((kernel.clone(), move || {
                kernel.launch([1; 3], &[Arg::Array(data)])
            }))
        })
    };

    let first = run(1000, 1).unwrap();
    assert!(!first.is_old);

    let again = run(900, 1).unwrap();
    assert!(again.is_old && again.best() == first.best());
    assert_eq!(again.trials.len(), 2);

    // Another size or another kernel needs a new search.
    assert!(!run(5000, 1).unwrap().is_old);
    assert!(!run(1000, 2).unwrap().is_old);

    // A broken file is no result.
    for file in fs::read_dir(folder.join("yo").join("tune")).unwrap() {
        fs::write(file.unwrap().path(), "yo tune 1\n12\nx 0\n").unwrap();
    }
    assert!(!run(1000, 2).unwrap().is_old);

    fs::remove_dir_all(&folder).unwrap();
}
