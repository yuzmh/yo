//! What the device does with HIP, on cards that `fake/hip.rs` makes up.
//!
//! No card is used. Launches write their blocks and arguments to the first array, instead of
//! what the kernel says. Tests with kernels need the linker of ROCm, and pass without it.
//!
//! `cargo test -p yo-rocm` builds that library, but `--test fake` alone takes an old one.

#![cfg(target_os = "linux")]

use std::{env, fs, os::unix::fs::symlink, process, sync::OnceLock, thread};

use yo_device::{Code, Device, Level, Mem, Result};
use yo_rocm::Rocm;
use yo_yl::{Access, Builder, Func, Op, Param, Scalar, Ty, Val};

/// The numbers of the cards that `hip.rs` has.
const GFX1032: u32 = 0;
const GFX900: u32 = 2;
const CHIPS: [u32; 4] = [GFX1032, 1, GFX900, 3];
const SMALL: u32 = 4;
const BROKEN: [u32; 2] = [5, 6];
const UNKNOWN: [u32; 2] = [7, 8];

/// Opens a card of the library of this test, and never a real one.
fn open(card: u32) -> Result<Rocm> {
    static FAKE: OnceLock<()> = OnceLock::new();

    FAKE.get_or_init(|| {
        // Cargo puts examples into a folder above this test.
        let own = env::current_exe().unwrap();
        let built = (own
            .ancestors()
            .map(|dir| dir.join("examples/libamdhip64.so")))
        .find(|path| path.exists())
        .expect("the examples of this crate have to be built first");

        let root = env::temp_dir().join(format!("yo-hip-{}", process::id()));
        fs::create_dir_all(root.join("lib")).unwrap();
        let lib = root.join("lib/libamdhip64.so.7");
        symlink(built, &lib).unwrap();
        assert!(lib.exists());

        // SAFETY: every test starts here, and no other thread reads variables before.
        unsafe { env::set_var("ROCM_PATH", &root) };

        // HIP is opened once, and the file is not needed after that.
        let first = Rocm::with_cache(GFX1032, None, Level::Balanced);
        fs::remove_dir_all(root).unwrap();
        assert_eq!(first.unwrap().caps().name, "no card");
    });

    Rocm::with_cache(card, None, Level::Balanced)
}

/// Compiles a kernel, or returns `None` if there is no linker.
fn compile(rocm: &Rocm, f: &Func) -> Option<Box<dyn Code>> {
    match rocm.compile(f) {
        Err(e) if e.0.contains("cannot open the library amd_comgr") => {
            println!("skipped: {e}");
            None
        }

        code => Some(code.unwrap()),
    }
}

/// A kernel that adds a number to each element, with groups of some threads.
fn add(threads: u32, subgroup: u32) -> Func {
    let mut b = Builder::new("add");
    b.func_mut().threads = threads;
    b.func_mut().subgroup = subgroup;
    let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
    let c = b.param(Param::scalar("c", Scalar::I32));
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let v = b.binary(Op::Add, v, c);
    b.store(x, i, v);

    b.finish()
}

fn read(rocm: &Rocm, mem: Mem, count: usize) -> Vec<u32> {
    let mut out = vec![0; count * 4];
    rocm.read(mem, 0, &mut out).unwrap();

    out.chunks(4)
        .map(|w| u32::from_ne_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn cards_are_what_hip_tells() {
    let want = [32, 64, 64, 32];

    for (card, subgroup) in CHIPS.into_iter().zip(want) {
        let rocm = open(card).unwrap();
        let feature = format!("+wavefrontsize{subgroup}");

        assert_eq!(rocm.caps().subgroups, (subgroup, subgroup));
        assert!(rocm.caps().tag.contains(&feature));
    }

    assert!(open(1).unwrap().caps().tag.contains(",+sramecc,-xnack"));

    for card in UNKNOWN.into_iter().chain([99, u32::MAX]) {
        assert!(open(card).is_err());
    }
}

/// Blocks and arguments come to the card as kernels read them.
#[test]
fn launches_have_blocks_and_arguments() {
    let rocm = open(GFX1032).unwrap();
    let mem = rocm.alloc(256).unwrap();
    let (low, high) = (mem.addr as u32, (mem.addr >> 32) as u32);

    for (threads, grid, blocks) in [
        (1, [300, 1, 1], [5, 1, 1, 64, 1, 1]),
        (1, [16, 64, 2], [1, 16, 2, 16, 4, 1]),
        (64, [10, 20, 30], [10, 20, 30, 64, 1, 1]),
    ] {
        let subgroup = if threads > 1 { 32 } else { 1 };
        let Some(code) = compile(&rocm, &add(threads, subgroup)) else {
            return;
        };
        rocm.launch(&*code, grid, &[mem.addr, 7]).unwrap();

        let want = [&blocks[..], &[low, high, 7, 0], &grid, &blocks[3..]].concat();
        assert_eq!(read(&rocm, mem, want.len()), want);
    }

    let code = compile(&rocm, &add(1, 1)).unwrap();
    assert!(
        rocm.launch(&*code, [1 << 31, 1, 1], &[mem.addr, 7])
            .is_err()
    );
    assert!(rocm.launch(&*code, [1, 1, 1], &[1 << 60, 7]).is_err());
    assert!(
        open(GFX1032)
            .unwrap()
            .launch(&*code, [1, 1, 1], &[mem.addr, 7])
            .is_err()
    );
}

/// Code goes away while the card may still run it, and memory while copies are under way.
#[test]
fn nothing_goes_away_too_early() {
    for card in CHIPS {
        let rocm = open(card).unwrap();

        for round in 0..20u32 {
            let mem = rocm.alloc(5 << 20).unwrap();
            let Some(code) = compile(&rocm, &add(1, 1)) else {
                return;
            };
            rocm.launch(&*code, [8, 1, 1], &[mem.addr, 0]).unwrap();
            drop(code);

            let bytes: Vec<u8> = (0..mem.bytes as u32 / 4)
                .flat_map(|k| (k ^ round).to_ne_bytes())
                .collect();
            rocm.write(mem, 0, &bytes).unwrap();
            rocm.free(mem);

            let new = rocm.alloc(5 << 20).unwrap();
            assert_eq!(new.addr, mem.addr);
            let words = read(&rocm, new, new.bytes / 4);
            assert!((0..).zip(&words).all(|(k, &w)| w == k ^ round));
            rocm.free(new);
        }
    }
}

/// HIP does not tell while it waits, but what is read then is not a result.
#[test]
fn failed_launches_are_errors_of_what_waits() {
    let waits = [
        |rocm: &Rocm, _| rocm.sync(),
        |rocm: &Rocm, mem| rocm.read(mem, 0, &mut [0; 4]),
    ];

    // A card that failed stays so.
    for (card, wait) in BROKEN.into_iter().zip(waits) {
        let rocm = open(card).unwrap();
        let mem = rocm.alloc(256).unwrap();
        let Some(code) = compile(&rocm, &add(1, 1)) else {
            return;
        };
        rocm.launch(&*code, [1, 1, 1], &[mem.addr, 0]).unwrap();

        let e = wait(&rocm, mem).unwrap_err();
        assert!(e.0.contains("a launch failed"), "{e}");
        assert!(rocm.write(mem, 0, &[1]).is_err());
    }
}

#[test]
fn a_full_card_gives_blocks_back() {
    // Each round would find a full card if the one before had kept something.
    for _ in 0..3 {
        let rocm = open(SMALL).unwrap();
        let small = rocm.alloc(100).unwrap();
        assert!(rocm.alloc(60 << 20).is_err());

        // Something is under way, and dead code waits for it.
        if let Some(code) = compile(&rocm, &add(1, 1)) {
            rocm.launch(&*code, [1, 1, 1], &[small.addr, 0]).unwrap();
        }
        rocm.free(small);

        let large = rocm.alloc(90 << 20).unwrap();
        // The block for small arrays does not fit any more, but a part of it does.
        let small = rocm.alloc(100).unwrap();
        assert!(rocm.alloc(20 << 20).is_err());

        rocm.write(large, (90 << 20) - 1, &[1]).unwrap();
        rocm.write(small, 99, &[1]).unwrap();
        assert!(rocm.alloc(101 << 20).is_err());
    }
}

#[test]
fn arrays_are_divided_and_joined() {
    let rocm = open(GFX1032).unwrap();
    let mems = [0, 1, 256, 257].map(|n| rocm.alloc(n).unwrap());
    let first = mems[0].addr;
    assert_eq!(mems.map(|m| m.addr - first), [0, 256, 512, 768]);

    // The smallest range that is large enough.
    let more = [4096, 256, 512, 256].map(|n| rocm.alloc(n).unwrap());
    rocm.free(more[0]);
    rocm.free(more[2]);
    assert_eq!(rocm.alloc(300).unwrap().addr, more[2].addr);

    // The middle, then the neighbors on both sides. Freeing twice does nothing.
    for k in [1, 0, 3, 2] {
        rocm.free(mems[k]);
        rocm.free(mems[k]);
    }
    let joined = rocm.alloc(256 * 5).unwrap();
    assert_eq!(joined.addr, first);

    // The old array is not the new one in its place.
    assert!(rocm.write(mems[0], 0, &[]).is_err());
    rocm.free(mems[0]);
    assert!(rocm.write(joined, 0, &[1]).is_ok());

    // Large arrays leave no gaps in the blocks of the small ones.
    let large = rocm.alloc(16 << 20).unwrap();
    assert!(large.addr.abs_diff(first) >= 16 << 20);

    assert!(rocm.alloc(usize::MAX).is_err());
    assert!(rocm.alloc(2 << 30).is_err());
}

/// Many steps that a simple generator chooses, on several threads.
#[test]
fn arrays_never_overlap() {
    let rocm = open(GFX900).unwrap();

    thread::scope(|s| {
        for seed in 1..4u64 {
            let rocm = &rocm;
            s.spawn(move || {
                let mut live: Vec<(Mem, u8)> = Vec::new();
                let mut state = seed;

                for step in 0..3000 {
                    state = (state.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1);
                    let random = (state >> 33) as usize;

                    if (random % 5 < 2 || live.len() > 100) && !live.is_empty() {
                        let (mem, mark) = live.swap_remove(random / 5 % live.len());
                        let mut out = vec![0; mem.bytes];
                        rocm.read(mem, 0, &mut out).unwrap();
                        assert!(out.iter().all(|&b| b == mark));
                        rocm.free(mem);
                        continue;
                    }

                    let mark = (step * 4 + seed) as u8;
                    let mem = rocm.alloc(random % 100_000).unwrap();
                    assert!(mem.addr.is_multiple_of(256));
                    rocm.write(mem, 0, &vec![mark; mem.bytes]).unwrap();
                    live.push((mem, mark));
                }
            });
        }
    });
}

/// Adds many numbers, which needs few registers if the loads are not all first.
fn sum(count: i64) -> Func {
    let mut b = Builder::new("sum");
    let x = b.param(Param::ptr("x", Scalar::F32, Access::Read));
    let y = b.param(Param::ptr("y", Scalar::F32, Access::Write));
    let i = b.group_id(0);
    let mut sum = b.load(Ty::F32, x, i);

    for k in 1..count {
        let at = b.with(Op::Mul, i, k * 7 + 1);
        let v = b.load(Ty::F32, x, at);
        let square = b.binary(Op::FMul, v, v);
        sum = b.binary(Op::FAdd, sum, square);
    }

    b.store(y, i, sum);

    b.finish()
}

/// Writes over many numbers that are all needed later, so no order of the loads helps.
fn swap(count: usize) -> Func {
    let mut b = Builder::new("swap");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
    let i = b.group_id(0);

    let at: Vec<Val> = (0..count as i64)
        .map(|k| b.with(Op::Add, i, k * k))
        .collect();
    let old: Vec<Val> = at.iter().map(|&at| b.load(Ty::I32, x, at)).collect();

    for (k, &at) in at.iter().enumerate() {
        let v = b.binary(Op::Xor, old[count - 1 - k], old[k / 2]);
        b.store(x, at, v);
    }

    b.finish()
}

/// The usual allocator of LLVM may make wrong code if it moves registers to memory.
#[test]
fn code_that_needs_more_registers_is_made_again() {
    let rocm = open(GFX1032).unwrap();

    let moved = |f: &Func| -> Option<usize> {
        let text = compile(&rocm, f)?.text();
        let (_, count) = text.split_once(".vgpr_spill_count:").unwrap();

        Some(count.split_whitespace().next()?.parse().unwrap())
    };

    let count = 300;
    let (Some(few), Some(many)) = (moved(&sum(count as i64)), moved(&swap(count))) else {
        return;
    };

    // The first code for the sum moves 294 registers.
    assert_eq!(few, 0);
    // The simple allocator moves numbers several times, and the usual one does not.
    assert!(many > 2 * count, "{many}");
}

/// The linker has an LLVM of its own, which must not meet the one of Yo.
#[test]
fn threads_compile_and_link_at_once() {
    let rocm = open(GFX1032).unwrap();
    let Some(want) = compile(&rocm, &add(1, 1)) else {
        return;
    };

    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..10 {
                    let code = rocm.compile(&add(1, 1)).unwrap();
                    assert_eq!(code.bytes(), want.bytes());
                }
            });
        }
    });
}
