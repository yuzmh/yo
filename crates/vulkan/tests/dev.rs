//! The device: order of launches, memory, errors and the cache on disk.

mod run;

use std::{env, fs, thread};

use run::{Rng, compile, device, place};
use yo_device::{Code, Device};
use yo_vulkan::{Vulkan, devices};
use yo_yl::{Access, Builder, Func, Inst, Op, Param, Scalar, Space, Ty};

/// A kernel that stores `x[i] * factor + i` in `y`.
fn step(factor: i64) -> Func {
    let mut b = Builder::new("step");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::I32, Access::Write));
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let k = b.int(Ty::I32, factor);
    let v = b.binary(Op::Mul, v, k);
    let v = b.binary(Op::Add, v, i);
    b.store(y, i, v);

    b.finish()
}

fn words(bytes: &[u8]) -> Vec<i32> {
    let (words, _) = bytes.as_chunks();

    words.iter().map(|&w| i32::from_le_bytes(w)).collect()
}

#[test]
fn launches_in_a_chain_see_each_other() {
    let Some(device) = device() else { return };
    let n = 5000;
    let codes = [3, 5, -7].map(|k| compile(device, &step(k)));
    let bufs = [(); 3].map(|()| device.alloc(n * 4).unwrap());
    let mut want = vec![1i32; n];
    let bytes: Vec<u8> = want.iter().flat_map(|v| v.to_le_bytes()).collect();
    device.write(bufs[0], 0, &bytes).unwrap();

    for k in 0..3000 {
        let args = [bufs[k % 3].addr, bufs[(k + 1) % 3].addr];
        device
            .launch(&*codes[k % 3], [n as u32, 1, 1], &args)
            .unwrap();

        for (i, v) in want.iter_mut().enumerate() {
            *v = v.wrapping_mul([3, 5, -7][k % 3]).wrapping_add(i as i32);
        }
    }

    let mut out = vec![0; n * 4];
    device.read(bufs[0], 0, &mut out).unwrap();
    assert!(words(&out) == want);
    bufs.into_iter().for_each(|b| device.free(b));
}

#[test]
fn copies_keep_their_place_between_launches() {
    let Some(device) = device() else { return };
    let code = compile(device, &step(1));
    let (x, y) = (device.alloc(4).unwrap(), device.alloc(4).unwrap());
    let mut reads = Vec::new();

    for k in 0..200i32 {
        device.write(x, 0, &k.to_le_bytes()).unwrap();
        device.launch(&*code, [1, 1, 1], &[x.addr, y.addr]).unwrap();
        // Overwrites the input while the launch may still wait.
        device.write(x, 0, &(-1i32).to_le_bytes()).unwrap();

        if k % 3 == 0 {
            let mut out = [0; 4];
            device.read(y, 0, &mut out).unwrap();
            reads.push((k, i32::from_le_bytes(out)));
        }
    }

    assert!(reads.iter().all(|(k, v)| k == v), "{reads:?}");
    device.free(x);
    device.free(y);
}

/// Larger than everything that copies pass through at once.
#[test]
fn large_buffers_survive_a_round_trip() {
    let Some(device) = device() else { return };
    let n = (50 << 20) + 13;
    let mut rng = Rng(1);
    let mut bytes = vec![0; n];

    for part in bytes.chunks_mut(8) {
        part.copy_from_slice(&rng.next().to_le_bytes()[..part.len()]);
    }

    let mem = device.alloc(n + 5).unwrap();
    device.write(mem, 5, &bytes).unwrap();
    let mut out = vec![0; n];
    device.read(mem, 5, &mut out).unwrap();
    assert!(out == bytes);

    let mut some = [0; 10];
    device.read(mem, 1005, &mut some).unwrap();
    assert_eq!(some, bytes[1000..1010]);
    device.free(mem);
}

#[test]
fn freed_memory_waits_for_its_launches() {
    let Some(device) = device() else { return };
    let code = compile(device, &step(1));
    let n = 1 << 16;
    let one: Vec<u8> = [1i32; 1 << 16]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let y = device.alloc(n * 4).unwrap();

    for _ in 0..200 {
        let x = device.alloc(n * 4).unwrap();
        assert!(x.addr.is_multiple_of(64));
        device.write(x, 0, &one).unwrap();
        device
            .launch(&*code, [n as u32, 1, 1], &[x.addr, y.addr])
            .unwrap();
        device.free(x);

        // The next buffer must not take the place of `x` too early.
        let z = device.alloc(n * 4).unwrap();
        device.write(z, 0, &vec![9; n * 4]).unwrap();
        device.free(z);
    }

    let mut out = vec![0; n * 4];
    device.read(y, 0, &mut out).unwrap();
    assert!(
        words(&out)
            .iter()
            .enumerate()
            .all(|(i, &v)| v == 1 + i as i32)
    );
    device.free(y);
}

/// Buffers of many sizes come and go, and never overlap.
#[test]
fn buffers_do_not_overlap() {
    let Some(device) = device() else { return };
    let mut rng = Rng(8);
    let mut live = Vec::new();

    for k in 0..600u32 {
        if live.len() > 40 || rng.below(3) == 0 && !live.is_empty() {
            let (mem, tag): (yo_device::Mem, u32) = live.swap_remove(rng.below(live.len()));
            let mut out = vec![0; mem.bytes];
            device.read(mem, 0, &mut out).unwrap();
            assert!(out.iter().all(|&b| b == tag as u8), "buffer {tag}");
            device.free(mem);
        } else {
            let most = 1 << (1 + rng.below(20));
            let mem = device.alloc(rng.below(most)).unwrap();
            device.write(mem, 0, &vec![k as u8; mem.bytes]).unwrap();
            live.push((mem, k));
        }
    }

    live.into_iter().for_each(|(mem, _)| device.free(mem));
}

#[test]
fn threads_share_a_device() {
    let Some(device) = device() else { return };
    thread::scope(|s| {
        for t in 1..5 {
            s.spawn(move || {
                let code = compile(device, &step(t));
                let (x, y) = (device.alloc(400).unwrap(), device.alloc(400).unwrap());
                let input: Vec<u8> = (0..100).flat_map(|v: i32| v.to_le_bytes()).collect();
                device.write(x, 0, &input).unwrap();

                for _ in 0..100 {
                    device
                        .launch(&*code, [100, 1, 1], &[x.addr, y.addr])
                        .unwrap();
                    let mut out = vec![0; 400];
                    device.read(y, 0, &mut out).unwrap();
                    let want: Vec<i32> = (0..100).map(|i| i * t as i32 + i).collect();
                    assert_eq!(words(&out), want);
                }

                device.free(x);
                device.free(y);
            });
        }
    });
}

#[test]
fn mistakes_are_errors() {
    let Some(device) = device() else { return };
    let code = compile(device, &step(1));
    let (x, y) = (device.alloc(64).unwrap(), device.alloc(64).unwrap());
    let grid = [4, 1, 1];
    let error = |args: &[u64]| device.launch(&*code, grid, args).unwrap_err().0;

    assert!(error(&[x.addr]).contains("takes 2 arguments, not 1"));
    assert!(error(&[x.addr, 0]).contains("y leads to no buffer"));
    assert!(error(&[x.addr + 2, y.addr]).contains("x is not aligned"));
    device.launch(&*code, [0, 1, 1], &[x.addr, y.addr]).unwrap();

    device.read(x, 60, &mut [0; 5]).unwrap_err();
    device.write(x, usize::MAX, &[0; 5]).unwrap_err();
    device.free(x);
    device.free(x);
    device.read(x, 0, &mut [0; 5]).unwrap_err();
    device.free(y);
    device.alloc(1 << 50).unwrap_err();
    device.alloc(usize::MAX).unwrap_err();
    assert!(Vulkan::open(1000).is_err());
}

#[test]
fn numbers_out_of_their_range_are_errors() {
    let Some(device) = device() else { return };
    let mut b = Builder::new("ranged");
    b.param(Param::ranged("n", Scalar::I32, -2, 5));
    let code = compile(device, &b.finish());
    let launch = |n: i32| device.launch(&*code, [1, 1, 1], &[u64::from(n as u32)]);

    launch(-2).unwrap();
    launch(5).unwrap();
    assert!(launch(6).unwrap_err().0.contains("from -2 to 5"));
    launch(-3).unwrap_err();
}

#[test]
fn kernels_beyond_the_limits_are_errors() {
    let Some(device) = device() else { return };
    let fails = |f: &Func| {
        let Err(e) = device.compile(f) else {
            panic!("compiled\n{f}");
        };

        assert!(e.0.contains("unsupported"), "{e}");
    };

    let mut b = Builder::new("shared");
    b.func_mut().threads = 64;
    let count = device.caps().shared_bytes / 4 + 1;
    b.alloc(Space::Shared, Scalar::I32, count);
    fails(&b.finish());

    let mut b = Builder::new("threads");
    b.func_mut().threads = device.caps().max_threads + 1;
    fails(&b.finish());

    let mut b = Builder::new("tile");
    let t = b.tile(Scalar::I32, &[4]);
    b.iota(t);
    fails(&b.finish());

    let mut b = Builder::new("double");
    let x = b.param(Param::scalar("x", Scalar::F64));
    b.unary(Op::Exp, x);
    fails(&b.finish());

    let mut b = Builder::new("sizes");
    let most = device.caps().subgroups.1;
    (b.func_mut().threads, b.func_mut().subgroup) = (most * 2, most * 2);
    fails(&b.finish());

    // A sum over a subgroup of an unknown size.
    let mut b = Builder::new("subgroup");
    let x = b.group_id(0);
    b.push(Inst::new(Op::SubReduce, Ty::I32, &[x]).with_sub(Op::Add as u8));
    fails(&b.finish());

    // Elements that cross the bounds of words.
    let mut b = Builder::new("atomic");
    let elem = Scalar::int(24);
    let x = b.param(Param::ptr("x", elem, Access::ReadWrite));
    let at = b.group_id(0);
    let ty = Ty::scalar(elem);
    let one = b.int(ty, 1);
    b.push(Inst::new(Op::Atomic, ty, &[x, at, one]).with_sub(Op::Add as u8));
    fails(&b.finish());
}

struct Other;

impl Code for Other {
    fn text(&self) -> String {
        String::new()
    }

    fn bytes(&self) -> usize {
        0
    }
}

/// Opens devices of its own, whose cache is damaged in all kinds of ways.
#[test]
fn a_damaged_cache_is_ignored() {
    let Some(place) = place() else { return };
    // The shared device has read the variable once it is open.
    device();

    let dir = env::temp_dir().join(format!("yo-cache-{}", std::process::id()));
    // SAFETY: No other test of this file reads the variable, as they share one device,
    // which is open by now.
    unsafe { env::set_var("XDG_CACHE_HOME", &dir) };

    let run = || {
        let device = Vulkan::open(place).unwrap();
        let code = device.compile(&step(17)).unwrap();
        let (x, y) = (device.alloc(4).unwrap(), device.alloc(4).unwrap());
        device.write(x, 0, &[2, 0, 0, 0]).unwrap();
        device.launch(&*code, [1, 1, 1], &[x.addr, y.addr]).unwrap();
        device.free(x);
        let mut out = [0; 4];
        device.read(y, 0, &mut out).unwrap();
        assert_eq!(out[0], 34);
        // Nobody else can have taken the place of the freed buffer.
        assert!(device.launch(&*code, [1, 1, 1], &[x.addr, y.addr]).is_err());

        assert!(device.launch(&Other, [1, 1, 1], &[]).is_err());
        let foreign = compile(self::device().unwrap(), &step(1));
        let args = [y.addr, y.addr];
        assert!(device.launch(&*foreign, [1, 1, 1], &args).is_err());

        // The kernel goes while its launch may still run, and then the device.
        device.launch(&*code, [1, 1, 1], &args).unwrap();
        drop(code);
    };

    run();
    let files: Vec<_> = fs::read_dir(dir.join("yo")).unwrap().collect();
    assert_eq!(files.len(), 1, "one file, and nothing temporary");
    let path = files[0].as_ref().unwrap().path();
    let good = fs::read(&path).unwrap();
    assert!(good.len() > 16);

    let mut flipped = good.clone();
    flipped[good.len() / 2] ^= 1;

    for bad in [&[][..], &good[..7], &good[..40], &flipped, &[0xFF; 100]] {
        fs::write(&path, bad).unwrap();
        run();
    }

    fs::write(&path, &good).unwrap();
    run();

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn devices_are_listed() {
    let names = devices().unwrap_or_default();
    println!("{names:?}");
    assert!(place().is_none_or(|k| k < names.len()));
}
