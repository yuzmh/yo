//! The contract of a device: memory, launches, errors, and code on disk.

use std::{fs, path::PathBuf, process, sync::Arc, thread};

use yo_cpu::Cpu;
use yo_device::{Device, Level, Mem};
use yo_yl::{Access, Builder, Func, Inst, Op, Param, ParamKind, Scalar, Space, Ty};

fn cpu() -> Cpu {
    Cpu::with_cache(None, Level::Balanced).unwrap()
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

/// Compiles a kernel that writes a constant, and checks what it does.
fn write_constant(cpu: &Cpu, c: i32) {
    let mut b = Builder::new("constant");
    let y = b.param(Param::ptr("y", Scalar::I32, Access::Write));
    let i = b.group_id(0);
    let v = b.int(Ty::I32, c.into());
    b.store(y, i, v);

    let code = cpu.compile(&b.finish()).unwrap();
    let mem = cpu.alloc(4).unwrap();
    cpu.launch(&*code, [1, 1, 1], &[mem.addr]).unwrap();
    assert_eq!(words(cpu, mem), [c]);
}

fn words(cpu: &Cpu, mem: Mem) -> Vec<i32> {
    let mut out = vec![0; mem.bytes];
    cpu.read(mem, 0, &mut out).unwrap();

    out.chunks(4)
        .map(|w| i32::from_ne_bytes(w.try_into().unwrap()))
        .collect()
}

/// A folder that is gone at the end of a test.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("yo-cpu-{name}-{}", process::id());

        Self(std::env::temp_dir().join(name))
    }

    fn files(&self) -> Vec<PathBuf> {
        let dir = fs::read_dir(&self.0).unwrap();

        dir.map(|e| e.unwrap().path()).collect()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn buffers_are_aligned_and_checked() {
    let cpu = cpu();
    for bytes in [0, 1, 63, 4096, 1 << 20] {
        let mem = cpu.alloc(bytes).unwrap();
        assert!(mem.addr != 0 && mem.addr.is_multiple_of(64));
        assert!(cpu.write(mem, 0, &vec![7; bytes]).is_ok());
        assert!(cpu.write(mem, bytes, &[1]).is_err());
        assert!(cpu.read(mem, usize::MAX, &mut [0; 2]).is_err());
        cpu.free(mem);
        assert!(cpu.read(mem, 0, &mut []).is_err());
        cpu.free(mem);
    }

    assert!(cpu.alloc(usize::MAX).is_err());
    assert!(cpu.alloc(1 << 60).is_err());
}

#[test]
fn wrong_launches_are_errors() {
    let cpu = cpu();
    let code = cpu.compile(&add()).unwrap();
    let mem = cpu.alloc(64).unwrap();
    cpu.write(mem, 0, &[0; 64]).unwrap();

    let grid = [16, 1, 1];
    assert!(cpu.launch(&*code, grid, &[mem.addr]).is_err());
    assert!(cpu.launch(&*code, grid, &[mem.addr, 1, 2]).is_err());
    assert!(cpu.launch(&*code, grid, &[0, 1]).is_err());
    assert!(cpu.launch(&*code, grid, &[mem.addr + 1, 1]).is_err());
    assert!(cpu.launch(&*code, grid, &[mem.addr, 6]).is_err());
    assert!(cpu.launch(&*code, [1 << 31, 1, 1], &[mem.addr, 1]).is_err());
    assert!(
        cpu.launch(&*code, [i32::MAX as u32; 3], &[mem.addr, 1])
            .is_err()
    );

    assert!(cpu.launch(&*code, [0, 1, 1], &[mem.addr, 1]).is_ok());
    assert_eq!(words(&cpu, mem), [0; 16]);
    // The upper bits of a negative number are zeros.
    let minus = u64::from(-5i32 as u32);
    assert!(cpu.launch(&*code, grid, &[mem.addr, minus]).is_ok());
    assert_eq!(words(&cpu, mem), [-5; 16]);
    assert!(cpu.sync().is_ok());
}

#[test]
fn what_cannot_be_compiled_is_an_error() {
    let cpu = cpu();

    let mut threads = add();
    threads.threads = 8;
    assert!(cpu.compile(&threads).is_err());

    let mut b = Builder::new("tile");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
    let t = b.tile(Scalar::I32, &[8]);
    let i = b.iota(t);
    b.store(x, i, i);
    assert!(cpu.compile(&b.finish()).is_err());

    let mut b = Builder::new("align");
    let mut x = Param::ptr("x", Scalar::I32, Access::ReadWrite);
    x.kind = ParamKind::Ptr {
        access: Access::ReadWrite,
        noalias: false,
        align: 3,
    };
    b.param(x);
    assert!(cpu.compile(&b.finish()).is_err());
}

#[test]
fn every_point_runs_once() {
    let cpu = cpu();
    let mut b = Builder::new("points");
    let y = b.param(Param::ptr("y", Scalar::I32, Access::ReadWrite));
    let id = [0, 1, 2].map(|k| b.group_id(k));
    let grid = [0, 1].map(|k| b.grid(k));
    let at = b.binary(Op::Mul, id[2], grid[1]);
    let at = b.binary(Op::Add, at, id[1]);
    let at = b.binary(Op::Mul, at, grid[0]);
    let at = b.binary(Op::Add, at, id[0]);
    let v = b.load(Ty::I32, y, at);
    let v = b.binary(Op::Add, v, at);
    b.store(y, at, v);
    let code = cpu.compile(&b.finish()).unwrap();

    for grid in [
        [1, 1, 1],
        [7, 1, 1],
        [100, 30, 7],
        [1, 90_000, 2],
        [1 << 20, 1, 1],
    ] {
        let n = grid.iter().product::<u32>() as usize;
        let mem = cpu.alloc(n * 4).unwrap();
        cpu.write(mem, 0, &vec![0; n * 4]).unwrap();
        // The first launch measures, and the others split the grid by it.
        for _ in 0..4 {
            cpu.launch(&*code, grid, &[mem.addr]).unwrap();
        }

        let out = words(&cpu, mem);
        assert!(out.iter().enumerate().all(|(k, &v)| v == 4 * k as i32));
        cpu.free(mem);
    }
}

#[test]
fn many_launches_from_many_threads() {
    let cpu = Arc::new(cpu());
    let code = cpu.compile(&add()).unwrap();

    thread::scope(|s| {
        for part in 0..4 {
            let (cpu, code) = (&cpu, &code);
            s.spawn(move || {
                // Some are short enough to run on this thread, and others are not.
                let n = [16, 1000, 50_000, 200_000][part];
                let mem = cpu.alloc(n * 4).unwrap();
                cpu.write(mem, 0, &vec![0; n * 4]).unwrap();
                for k in 0..2000 {
                    let c = if k % 2 == 0 { 3 } else { 1 };
                    cpu.launch(&**code, [n as u32, 1, 1], &[mem.addr, c])
                        .unwrap();
                }

                assert!(words(cpu, mem).iter().all(|&v| v == 4000));
                cpu.free(mem);
            });
        }
    });
}

/// Points that share a sum, which only atomics may change.
#[test]
fn threads_add_atomically() {
    let cpu = cpu();
    let mut b = Builder::new("sum");
    let y = b.param(Param::ptr("y", Scalar::I32, Access::ReadWrite));
    let i = b.group_id(0);
    let zero = b.int(Ty::I32, 0);
    b.push(Inst::new(Op::Atomic, Ty::I32, &[y, zero, i]).with_sub(Op::Add as u8));
    let code = cpu.compile(&b.finish()).unwrap();

    let mem = cpu.alloc(4).unwrap();
    cpu.write(mem, 0, &[0; 4]).unwrap();
    for _ in 0..3 {
        cpu.launch(&*code, [60_000, 1, 1], &[mem.addr]).unwrap();
    }
    let want = (0..60_000u32).fold(0u32, |n, k| n.wrapping_add(k * 3)) as i32;
    assert_eq!(words(&cpu, mem), [want]);
}

/// Memory that does not fit the stack belongs to one thread at a time.
#[test]
fn large_private_memory_is_not_shared() {
    let cpu = cpu();
    let mut b = Builder::new("large");
    let y = b.param(Param::ptr("y", Scalar::I32, Access::ReadWrite));
    let i = b.group_id(0);
    let own = b.alloc(Space::Private, Scalar::I32, 100_000);
    let [lo, hi, step] = [0, 100_000, 1].map(|c| b.int(Ty::I32, c));
    b.for_loop([lo, hi, step], &[], yo_yl::Flags::NONE, |b, k, _| {
        let v = b.binary(Op::Mul, k, i);
        b.store(own, k, v);
        vec![]
    });
    let sum = b.for_loop([lo, hi, step], &[lo], yo_yl::Flags::NONE, |b, k, c| {
        let v = b.load(Ty::I32, own, k);
        vec![b.binary(Op::Add, c[0], v)]
    });
    b.store(y, i, sum[0]);
    let code = cpu.compile(&b.finish()).unwrap();

    let mem = cpu.alloc(64 * 4).unwrap();
    cpu.launch(&*code, [64, 1, 1], &[mem.addr]).unwrap();
    let one = (0..100_000i32).fold(0, |n: i32, k| n.wrapping_add(k));
    let want: Vec<i32> = (0..64).map(|i| one.wrapping_mul(i)).collect();
    assert_eq!(words(&cpu, mem), want);
}

#[test]
fn code_is_text_and_bytes() {
    let cpu = cpu();
    let code = cpu.compile(&add()).unwrap();

    assert!(code.text().contains("yo_entry"));
    assert!(code.bytes() > 100);
}

/// Functions without an own lowering come from the C library.
#[test]
fn functions_of_the_system_are_linked() {
    let cpu = cpu();
    let mut b = Builder::new("exp");
    let y = b.param(Param::ptr("y", Scalar::F64, Access::ReadWrite));
    let i = b.group_id(0);
    let v = b.load(Ty::scalar(Scalar::F64), y, i);
    let v = b.unary(Op::Exp, v);
    b.store(y, i, v);
    let code = cpu.compile(&b.finish()).unwrap();

    let mem = cpu.alloc(8).unwrap();
    cpu.write(mem, 0, &1f64.to_ne_bytes()).unwrap();
    cpu.launch(&*code, [1, 1, 1], &[mem.addr]).unwrap();
    let mut out = [0; 8];
    cpu.read(mem, 0, &mut out).unwrap();
    assert_eq!(f64::from_ne_bytes(out), 1f64.exp());
}

#[test]
fn kernels_come_and_go() {
    let cpu = cpu();
    let mem = cpu.alloc(4).unwrap();
    cpu.write(mem, 0, &[0; 4]).unwrap();
    for _ in 0..100 {
        let codes = [0, 1].map(|_| cpu.compile(&add()).unwrap());
        for code in &codes {
            cpu.launch(&**code, [1, 1, 1], &[mem.addr, 1]).unwrap();
        }
    }

    assert_eq!(words(&cpu, mem), [200]);
}

#[test]
fn code_is_kept_on_disk() {
    let dir = Folder::new("kept");
    let run = |cpu: &Cpu| {
        let code = cpu.compile(&add()).unwrap();
        let mem = cpu.alloc(4).unwrap();
        cpu.write(mem, 0, &[0; 4]).unwrap();
        cpu.launch(&*code, [1, 1, 1], &[mem.addr, 2]).unwrap();
        assert_eq!(words(cpu, mem), [2]);
    };

    run(&Cpu::with_cache(Some(dir.0.clone()), Level::Balanced).unwrap());
    let files = dir.files();
    assert_eq!(files.len(), 1);
    let good = fs::read(&files[0]).unwrap();

    // What is broken in any way is replaced.
    let mut flipped = good.clone();
    flipped[good.len() / 2] ^= 1;
    for bad in [&good[..good.len() / 2], &good[..10], &[], &flipped] {
        fs::write(&files[0], bad).unwrap();
        run(&Cpu::with_cache(Some(dir.0.clone()), Level::Balanced).unwrap());
        assert_eq!(fs::read(&files[0]).unwrap(), good);
    }

    let time = |path: &PathBuf| fs::metadata(path).unwrap().modified().unwrap();
    let before = time(&files[0]);
    run(&Cpu::with_cache(Some(dir.0.clone()), Level::Balanced).unwrap());
    assert_eq!(time(&files[0]), before, "the file was not used");
}

#[test]
fn kernels_do_not_share_files() {
    let dir = Folder::new("apart");
    let cpu = Cpu::with_cache(Some(dir.0.clone()), Level::Balanced).unwrap();
    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for c in 0..5 {
                    write_constant(&cpu, c);
                }
            });
        }
    });

    assert_eq!(dir.files().len(), 5);
}

/// A file may end up under the name of another kernel, if processes write at once or a
/// person moves it.
#[test]
fn code_of_another_kernel_is_not_used() {
    let dir = Folder::new("moved");
    let open = || Cpu::with_cache(Some(dir.0.clone()), Level::Balanced).unwrap();

    write_constant(&open(), 1);
    let first = dir.files().remove(0);
    let code = fs::read(&first).unwrap();

    write_constant(&open(), 2);
    for path in dir.files() {
        fs::write(path, &code).unwrap();
    }

    write_constant(&open(), 1);
    write_constant(&open(), 2);
}

#[test]
fn a_folder_that_cannot_exist_does_not_matter() {
    let cpu = Cpu::with_cache(Some("/proc/nothing/here".into()), Level::Balanced).unwrap();
    assert!(cpu.compile(&add()).is_ok());
}
