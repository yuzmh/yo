//! The contract of a device: memory, order, launches and errors.
//!
//! These tests run on a card, so they only do something if `YO_ROCM=1` is set.

use std::{env, fs, process, sync::OnceLock, thread};

use yo_device::{Code, Device, Kind, Level, Mem};
use yo_rocm::Rocm;
use yo_yl::{Access, Builder, Func, Op, Param, Scalar, Ty};

/// The bytes that the device copies at once.
const PIECE: usize = 2 << 20;

fn allowed() -> bool {
    let allowed = env::var("YO_ROCM").is_ok_and(|v| v == "1");
    if !allowed {
        println!("skipped: YO_ROCM=1 is not set");
    }

    allowed
}

/// Returns the first card, which all tests share, or `None` if they may not use it.
fn rocm() -> Option<&'static Rocm> {
    static ROCM: OnceLock<Rocm> = OnceLock::new();

    allowed().then(|| ROCM.get_or_init(|| Rocm::with_cache(0, None, Level::Balanced).unwrap()))
}

/// Adds a number to each element.
fn add() -> Func {
    let mut b = Builder::new("add");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
    let c = b.param(Param::ranged("c", Scalar::I32, -5, 5));
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let v = b.binary(Op::Add, v, c);
    b.store(x, i, v);

    b.finish()
}

/// Returns an array of zeros.
fn zeros(rocm: &Rocm, count: usize) -> Mem {
    let mem = rocm.alloc(count * 4).unwrap();
    rocm.write(mem, 0, &vec![0; count * 4]).unwrap();

    mem
}

fn words(rocm: &Rocm, mem: Mem) -> Vec<i32> {
    let mut out = vec![0; mem.bytes];
    rocm.read(mem, 0, &mut out).unwrap();

    out.chunks(4)
        .map(|w| i32::from_ne_bytes(w.try_into().unwrap()))
        .collect()
}

/// Launches a kernel of [`add`] on all elements.
fn run(rocm: &Rocm, code: &dyn Code, mem: Mem, c: i32) {
    let grid = [(mem.bytes / 4) as u32, 1, 1];

    rocm.launch(code, grid, &[mem.addr, u64::from(c as u32)])
        .unwrap();
}

/// Returns bytes that differ from their neighbors and from those a piece away.
fn bytes(count: usize, seed: usize) -> Vec<u8> {
    (0..count)
        .map(|k| ((k + seed).wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect()
}

#[test]
fn the_card_is_described() {
    let Some(rocm) = rocm() else { return };
    let caps = rocm.caps();
    println!("{caps:?}");

    assert_eq!(caps.kind, Kind::Gpu);
    assert!(!caps.name.is_empty() && caps.tag.starts_with("gfx"));
    assert!((64..=1024).contains(&caps.max_threads));
    assert!(caps.shared_bytes >= 32 << 10);
}

#[test]
fn cards_that_do_not_exist_are_errors() {
    if !allowed() {
        return;
    }

    for index in [99, u32::MAX] {
        assert!(Rocm::with_cache(index, None, Level::Balanced).is_err());
    }
}

#[test]
fn arrays_are_aligned_and_checked() {
    let Some(rocm) = rocm() else { return };

    for bytes in [0, 1, 63, 4096, 1 << 20, 20 << 20] {
        let mem = rocm.alloc(bytes).unwrap();
        assert!(mem.addr != 0 && mem.addr.is_multiple_of(256));

        assert!(rocm.write(mem, 0, &vec![7; bytes]).is_ok());
        assert!(rocm.write(mem, bytes, &[1]).is_err());
        assert!(rocm.read(mem, usize::MAX, &mut [0; 2]).is_err());

        rocm.free(mem);
        assert!(rocm.read(mem, 0, &mut []).is_err());
        assert!(rocm.write(mem, 0, &[]).is_err());
        rocm.free(mem);
    }

    // More than any card has. Filling this one would stop the desktop.
    assert!(rocm.alloc(usize::MAX).is_err());
    assert!(rocm.alloc(1 << 50).is_err());
}

#[test]
fn copies_have_any_size_and_place() {
    let Some(rocm) = rocm() else { return };
    let total = 5 * PIECE + 77;
    let mem = rocm.alloc(total).unwrap();
    let mut want = bytes(total, 0);
    rocm.write(mem, 0, &want).unwrap();

    let sizes = [1, 3, 64, 4097, PIECE - 1, PIECE, PIECE + 1, 4 * PIECE + 5];

    for (seed, len) in sizes.into_iter().enumerate() {
        for offset in [0, 1, 7, 4096, total - len] {
            let new = bytes(len, seed + offset);
            rocm.write(mem, offset, &new).unwrap();
            want[offset..offset + len].copy_from_slice(&new);

            let mut out = vec![0; len];
            rocm.read(mem, offset, &mut out).unwrap();
            assert!(out == new, "{len} bytes at {offset}");
        }
    }

    let mut out = vec![0; total];
    rocm.read(mem, 0, &mut out).unwrap();
    assert!(out == want, "a copy changed its neighbors");
    rocm.free(mem);
}

/// More small copies than fit the memory that they go through.
#[test]
fn many_small_copies() {
    let Some(rocm) = rocm() else { return };
    let count = 50_000;
    let mem = rocm.alloc(count * 4).unwrap();

    for round in 0..4 {
        for k in 0..count {
            let v = (k * 3 + round) as i32;
            rocm.write(mem, k * 4, &v.to_ne_bytes()).unwrap();
        }
    }

    let out = words(rocm, mem);
    assert!(
        out.iter()
            .enumerate()
            .all(|(k, &v)| v == (k * 3 + 3) as i32)
    );
    rocm.free(mem);
}

#[test]
fn copies_and_launches_keep_their_order() {
    let Some(rocm) = rocm() else { return };
    let code = rocm.compile(&add()).unwrap();
    let mem = zeros(rocm, 1 << 20);

    for k in 0..50i32 {
        run(rocm, &*code, mem, 1);
        // Overwrites what the launch before did, and the one after adds to it.
        rocm.write(mem, 400, &(10 * k).to_ne_bytes()).unwrap();
        run(rocm, &*code, mem, 2);

        let mut out = [0; 4];
        rocm.read(mem, 400, &mut out).unwrap();
        assert_eq!(i32::from_ne_bytes(out), 10 * k + 2);
    }

    let out = words(rocm, mem);
    assert_eq!((out[0], out[(1 << 20) - 1]), (150, 150));
    rocm.free(mem);
}

/// The new array gets the memory of the old one, which the card may still use.
#[test]
fn freed_memory_is_used_again() {
    let Some(rocm) = rocm() else { return };
    let code = rocm.compile(&add()).unwrap();
    let count = 6 << 20;

    for _ in 0..20 {
        let old = zeros(rocm, count);
        for _ in 0..5 {
            run(rocm, &*code, old, 5);
        }
        rocm.free(old);

        let new = zeros(rocm, count);
        run(rocm, &*code, new, 1);
        assert!(words(rocm, new).iter().all(|&v| v == 1));
        rocm.free(new);
    }
}

#[test]
fn every_point_runs_once() {
    let Some(rocm) = rocm() else { return };
    let code = rocm.compile(&add()).unwrap();

    for n in [1, 31, 32, 33, 255, 256, 257, 1000, 1023, 100_003] {
        // The end shows whether threads past the grid write.
        let mem = zeros(rocm, n + 1024);
        rocm.launch(&*code, [n as u32, 1, 1], &[mem.addr, 3])
            .unwrap();

        let out = words(rocm, mem);
        assert!(out[..n].iter().all(|&v| v == 3), "{n}");
        assert!(out[n..].iter().all(|&v| v == 0), "{n}");
        rocm.free(mem);
    }
}

#[test]
fn many_launches() {
    let Some(rocm) = rocm() else { return };
    let code = rocm.compile(&add()).unwrap();
    let mem = zeros(rocm, 1000);

    for _ in 0..20_000 {
        run(rocm, &*code, mem, 1);
    }
    rocm.sync().unwrap();

    assert!(words(rocm, mem).iter().all(|&v| v == 20_000));
    rocm.free(mem);
}

#[test]
fn wrong_launches_are_errors() {
    let Some(rocm) = rocm() else { return };
    let code = rocm.compile(&add()).unwrap();
    let mem = zeros(rocm, 16);
    let grid = [16, 1, 1];
    let bad = |grid, args: &[u64]| assert!(rocm.launch(&*code, grid, args).is_err(), "{args:?}");

    bad(grid, &[mem.addr]);
    bad(grid, &[mem.addr, 1, 2]);
    bad(grid, &[mem.addr, 6]);
    bad(grid, &[mem.addr + 1, 1]);
    // These lead into no array.
    bad(grid, &[0, 1]);
    bad(grid, &[mem.addr + 1024, 1]);
    bad(grid, &[1 << 60, 1]);
    bad([u32::MAX, 1, 1], &[mem.addr, 1]);

    rocm.launch(&*code, [0, 1, 1], &[mem.addr, 1]).unwrap();
    rocm.launch(&*code, [16, 1, 0], &[mem.addr, 1]).unwrap();
    assert_eq!(words(rocm, mem), [0; 16]);

    run(rocm, &*code, mem, -5);
    assert_eq!(words(rocm, mem), [-5; 16]);

    rocm.free(mem);
    bad(grid, &[mem.addr, 1]);
}

/// Code goes away while the card may still run it.
#[test]
fn kernels_come_and_go() {
    let Some(rocm) = rocm() else { return };
    let mem = zeros(rocm, 1 << 20);

    for _ in 0..50 {
        let codes = [0, 1].map(|_| rocm.compile(&add()).unwrap());
        for code in &codes {
            run(rocm, &**code, mem, 1);
        }
    }

    assert!(words(rocm, mem).iter().all(|&v| v == 100));
    rocm.free(mem);
}

#[test]
fn threads_share_the_card() {
    let Some(rocm) = rocm() else { return };
    let code = rocm.compile(&add()).unwrap();

    thread::scope(|s| {
        for part in 0..2 {
            let code = &code;
            s.spawn(move || {
                for round in 0..50 {
                    let n = [1000, PIECE][part];
                    let mem = zeros(rocm, n);
                    for _ in 0..20 {
                        run(rocm, &**code, mem, 1 + part as i32);
                    }

                    let want = 20 * (1 + part as i32);
                    let out = words(rocm, mem);
                    assert!(out.iter().all(|&v| v == want), "part {part}, round {round}");
                    rocm.free(mem);
                }
            });
        }
    });
}

#[test]
fn a_device_can_be_opened_twice() {
    let Some(first) = rocm() else { return };
    let second = Rocm::with_cache(0, None, Level::Max).unwrap();
    let code = second.compile(&add()).unwrap();
    let mem = zeros(&second, 100);

    // The arrays and the code of one do not belong to the other.
    let args = [mem.addr, 1];
    assert!(first.launch(&*code, [100, 1, 1], &args).is_err());
    assert!(first.read(mem, 0, &mut [0; 4]).is_err());

    run(&second, &*code, mem, 1);
    // The device waits for the launch, and the code for the device.
    drop(second);
    drop(code);
}

#[test]
fn code_is_text_bytes_and_a_file() {
    if !allowed() {
        return;
    }

    let dir = env::temp_dir().join(format!("yo-rocm-{}", process::id()));
    let open = || Rocm::with_cache(0, Some(dir.clone()), Level::Balanced).unwrap();
    let time = || {
        let files: Vec<_> = fs::read_dir(&dir).unwrap().flatten().collect();
        assert_eq!(files.len(), 1);
        files[0].metadata().unwrap().modified().unwrap()
    };

    let code = open().compile(&add()).unwrap();
    assert!(code.text().contains("yo_entry") && code.text().contains("s_endpgm"));
    assert!(code.bytes() > 100);

    let before = time();
    let rocm = open();
    let code = rocm.compile(&add()).unwrap();
    assert_eq!(time(), before, "the file was not used");

    let mem = zeros(&rocm, 8);
    run(&rocm, &*code, mem, 2);
    assert_eq!(words(&rocm, mem), [2; 8]);

    fs::remove_dir_all(&dir).unwrap();
}
