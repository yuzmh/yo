//! Where the time goes from a kernel to machine code, and what the pipelines of LLVM are
//! worth.

mod kernels;

use std::{fs, process, time::Instant};

use kernels::{add, add_points, count, matmul, numbers, softmax, sum};
use llvr::{
    CodeGenLevel, Context, FileType, MachineOpts, PassOpts, Pipeline, RelocModel, Target,
    TargetMachine,
};
use yo_cpu::Cpu;
use yo_device::Device;
use yo_opt::{Level, optimize};
use yo_yl::{Func, Op, Scalar};

fn all() -> [(&'static str, Func); 7] {
    [
        ("add, points", add_points()),
        ("add, tiles", add(Scalar::F32, Op::FAdd, 256)),
        ("dot", sum(4096, true)),
        ("softmax", softmax(1024)),
        ("xor of 1 bit", add(Scalar::BOOL, Op::Xor, 8192)),
        ("sum of 4 bits", count(4, 4096)),
        ("matmul", matmul(4, 16, 256)),
    ]
}

/// Returns the best of several times in microseconds. The rest is noise of the system.
fn best<R>(mut f: impl FnMut() -> R) -> f64 {
    (0..15)
        .map(|_| {
            let start = Instant::now();
            let out = f();
            let time = start.elapsed().as_nanos() as f64 / 1e3;
            drop(out);

            time
        })
        .fold(f64::MAX, f64::min)
}

fn main() {
    let dir = std::env::temp_dir().join(format!("yo-bench-{}", process::id()));
    let cpu = Cpu::with_cache(Some(dir.clone()), Level::Balanced).unwrap();
    let plain = Cpu::with_cache(None, Level::Balanced).unwrap();

    println!("microseconds            yo    translate       cold       cached");
    for (name, f) in all() {
        let (g, _) = optimize(&f, cpu.caps(), Level::Balanced).unwrap();
        let ctx = Context::new();
        cpu.compile(&g).unwrap();

        let yo = best(|| optimize(&f, cpu.caps(), Level::Balanced).unwrap());
        let ir = best(|| yo_llvm::translate(&ctx, &g, &Target::host_features()).unwrap());
        let cold = best(|| plain.compile(&g).unwrap());
        let hit = best(|| cpu.compile(&g).unwrap());
        println!("{name:<16} {yo:>9.0} {ir:>12.0} {cold:>10.0} {hit:>12.0}");
    }

    pipelines(&cpu);
    let _ = fs::remove_dir_all(dir);
}

/// Compares pipelines by the time of the passes, of code generation, and of the kernel.
fn pipelines(cpu: &Cpu) {
    let mem = [0; 3].map(|_| numbers(cpu, 1 << 18));
    let entry_args = mem.map(|m| m.addr);

    for passes in PIPELINES {
        println!("\n{passes}");
        println!("microseconds        passes      codegen          run");

        for (name, f) in all() {
            let (g, _) = optimize(&f, cpu.caps(), Level::Balanced).unwrap();
            for level in [
                CodeGenLevel::Less,
                CodeGenLevel::Default,
                CodeGenLevel::Aggressive,
            ] {
                let machine = machine(level);
                let (mut opt, mut code) = (f64::MAX, f64::MAX);
                let mut object = None;

                for _ in 0..5 {
                    let ctx = Context::new();
                    let mut module =
                        yo_llvm::translate(&ctx, &g, &Target::host_features()).unwrap();
                    module.set_triple(&machine.triple());
                    machine.layout().apply(&mut module);

                    let start = Instant::now();
                    Pipeline::from(passes)
                        .run(&mut module, Some(&machine), &PassOpts::new())
                        .unwrap();
                    opt = opt.min(start.elapsed().as_nanos() as f64 / 1e3);

                    let start = Instant::now();
                    object = Some(machine.emit(&mut module, FileType::Object).unwrap());
                    code = code.min(start.elapsed().as_nanos() as f64 / 1e3);
                }

                let run = time(&object.expect("an object"), &entry_args, name);
                println!("{name:<16} {opt:>9.0} {code:>12.0} {run:>12.2}  {level:?}");
            }
        }
    }
}

const PIPELINES: [&str; 3] = ["default<O1>", "default<O2>", "default<O3>"];

fn machine(level: CodeGenLevel) -> TargetMachine {
    let opts = MachineOpts {
        cpu: &Target::host_cpu(),
        features: &Target::host_features(),
        level,
        reloc: RelocModel::Pic,
        ..MachineOpts::default()
    };

    TargetMachine::new(&Target::default_triple(), &opts).unwrap()
}

/// Runs code on this thread for 16 Ki numbers, and returns the microseconds.
fn time(object: &[u8], args: &[u64; 3], name: &str) -> f64 {
    let jit = llvr::LLJIT::new().unwrap();
    jit.main()
        .add_object(llvr::Buffer::new(object, "kernel"))
        .unwrap();
    let entry = jit.get::<yo_llvm::Entry>(yo_llvm::ENTRY).unwrap();

    let points = match name {
        "add, points" => 16384,
        "add, tiles" => 64,
        "dot" => 4,
        "softmax" => 16,
        "xor of 1 bit" => 64,
        "sum of 4 bits" => 32,
        _ => 16,
    };
    // Kernels with two buffers take the first and the last.
    let args = match name {
        "softmax" | "sum of 4 bits" => [args[0], args[2], 0],
        _ => *args,
    };

    let run = || {
        // SAFETY: the buffers have more elements than the points touch, and none of these
        // kernels needs scratch memory.
        unsafe {
            entry(
                args.as_ptr(),
                &[points, 1, 1],
                0,
                points,
                0,
                0,
                std::ptr::null_mut(),
            );
        }
    };
    (0..200).for_each(|_| run());

    best(run)
}
