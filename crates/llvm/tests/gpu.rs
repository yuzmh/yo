//! Code for graphics processors. It cannot run here, so LLVM checks and compiles it.

#[path = "../../opt/benches/kern/mod.rs"]
#[allow(dead_code, reason = "a benchmark uses the rest")]
mod kern;

use std::{env, fs, thread};

use llvr::{Context, FileType, MachineOpts, PassOpts, Pipeline, RelocModel, Target, TargetMachine};
use yo_device::{Caps, Level};
use yo_llvm::{divide, emit, gpu, tail};
use yo_opt::optimize;
use yo_yl::{Access, Builder, Flags, Func, Inst, Op, Param, ParamKind, Scalar, Ty};

/// Chips of each family that ROCm drives, with the threads of their subgroups.
const CHIPS: [(&str, u32); 11] = [
    ("gfx900", 64),
    ("gfx906", 64),
    ("gfx90a", 64),
    ("gfx942", 64),
    ("gfx950", 64),
    ("gfx1010", 32),
    ("gfx1032", 32),
    ("gfx1100", 32),
    ("gfx1152", 32),
    ("gfx1201", 32),
    ("gfx1250", 32),
];

/// Returns whether this LLVM has code for GPUs.
fn is_there() -> bool {
    Target::init("AMDGPU")
        .inspect_err(|e| println!("skipped: {e}"))
        .is_ok()
}

fn machine(chip: &str, subgroup: u32) -> TargetMachine {
    let opts = MachineOpts {
        cpu: chip,
        features: &format!("+wavefrontsize{subgroup}"),
        reloc: RelocModel::Pic,
        ..MachineOpts::default()
    };

    TargetMachine::new("amdgcn-amd-amdhsa", &opts).unwrap()
}

/// Returns the assembly of a kernel.
fn assembly(machine: &TargetMachine, f: &Func) -> String {
    let out = emit(
        |ctx| gpu(ctx, f, machine, true),
        machine,
        "default<O2>",
        FileType::Asm,
    );
    let out = out.unwrap_or_else(|e| panic!("{e}\n{f}"));

    String::from_utf8_lossy(&out).into_owned()
}

/// Returns a kernel for each function of double precision. LLVM has no code for most of them.
fn functions() -> impl Iterator<Item = (String, Func)> {
    let ops = [
        Op::Exp,
        Op::Exp2,
        Op::Log,
        Op::Log2,
        Op::Sin,
        Op::Cos,
        Op::Tanh,
        Op::Pow,
    ];

    ops.into_iter().flat_map(|op| {
        [("", Flags::NONE), (".fast", Flags::FAST)]
            .map(|(kind, flags)| (format!("{op:?}{kind}"), function(op, flags)))
    })
}

/// Returns a kernel in which each thread applies a function to one element.
fn function(op: Op, flags: Flags) -> Func {
    let mut b = Builder::new("math");
    let x = b.param(Param::ptr("x", Scalar::F64, Access::ReadWrite));
    let y = b.param(Param::ptr("y", Scalar::F64, Access::Read));

    let i = b.group_id(0);
    let args = [x, y].map(|p| b.load(Ty::scalar(Scalar::F64), p, i));
    let out = b.elem(op, &args[..op.arity()], flags);
    b.store(x, i, out);

    b.finish()
}

#[test]
fn kernels_compile() {
    if !is_there() {
        return;
    }

    thread::scope(|s| {
        for chips in CHIPS.chunks(4) {
            s.spawn(|| chips.iter().for_each(|&(chip, n)| compile(chip, n)));
        }
    });
}

/// Compiles all kernels for a chip. `YO_ASM` names a folder for the results.
fn compile(chip: &str, subgroup: u32) {
    let machine = machine(chip, subgroup);
    let caps = Caps {
        subgroups: (subgroup, subgroup),
        ..kern::gpu()
    };

    let kernels = kern::kernels().into_iter();
    let kernels = kernels.map(|(name, f)| (name.to_owned(), f));

    for (name, kernel) in kernels.chain(functions()) {
        for level in [Level::None, Level::Balanced] {
            let (f, _) = optimize(&kernel, &caps, level).unwrap();
            let text = assembly(&machine, &f);

            assert!(text.contains("yo_entry.kd"), "{chip}: {text}");

            if let Ok(folder) = env::var("YO_ASM") {
                let name = format!("{folder}/{name}-{chip}-{level:?}");
                fs::write(format!("{name}.yl"), f.to_string()).unwrap();
                fs::write(format!("{name}.s"), text).unwrap();
            }
        }
    }
}

/// LLVM ends the process for functions that it has no code for.
#[test]
fn missing_functions_are_errors() {
    if !is_there() {
        return;
    }
    let machine = machine("gfx1032", 32);

    for op in [Op::Log, Op::Log2, Op::Sin, Op::Cos, Op::Tanh] {
        let mut b = Builder::new("missing");
        let x = b.param(Param::ptr("x", Scalar::F64, Access::ReadWrite));
        let i = b.group_id(0);
        let v = b.load(Ty::scalar(Scalar::F64), x, i);
        let v = b.unary(op, v);
        b.store(x, i, v);

        assert!(
            gpu(&Context::new(), &b.finish(), &machine, true).is_err(),
            "{op:?}"
        );
    }
}

/// Returns a kernel for the threads of a group: each writes its element, waits, and reads it
/// again.
fn meet(threads: u32, subgroup: u32) -> Func {
    let mut b = Builder::new("meet");
    b.func_mut().threads = threads;
    b.func_mut().subgroup = subgroup;

    let [x, y] = ["x", "y"].map(|name| {
        let mut param = Param::ptr(name, Scalar::I32, Access::ReadWrite);
        if let ParamKind::Ptr { noalias, .. } = &mut param.kind {
            *noalias = true;
        }

        b.param(param)
    });
    let at = b.push(Inst::new(Op::LocalId, Ty::I32, &[]));
    let seven = b.int(Ty::I32, 7);
    b.store(x, at, seven);
    b.push(Inst::new(Op::Barrier, Ty::VOID, &[]));

    // Another thread may have changed it.
    let v = b.load(Ty::I32, x, at);
    b.store(y, at, v);

    b.finish()
}

/// LLVM takes a parameter that is `noalias` for memory that no other thread changes.
#[test]
fn barriers_keep_accesses_on_their_side() {
    if !is_there() {
        return;
    }

    for (chip, subgroup) in CHIPS {
        let machine = machine(chip, subgroup);
        let ctx = Context::new();
        let mut module = gpu(&ctx, &meet(256, subgroup), &machine, true).unwrap();
        Pipeline::from("default<O2>")
            .run(&mut module, Some(&machine), &PassOpts::new())
            .unwrap();

        let text = module.to_string();
        let (before, after) = text.split_once("s.barrier()").unwrap();
        assert!(before.contains("store i32 7"), "{chip}: {text}");
        assert!(after.contains("load i32"), "{chip}: {text}");
    }
}

#[test]
fn other_subgroups_are_errors() {
    if !is_there() {
        return;
    }

    for (chip, subgroup) in CHIPS {
        let f = meet(256, 96 - subgroup);
        let out = gpu(&Context::new(), &f, &machine(chip, subgroup), true).err();

        assert!(out.is_some_and(|e| e.0.contains("subgroups")), "{chip}");
    }
}

/// LLVM reports a lack of registers and goes on.
#[test]
fn reports_of_llvm_are_errors() {
    if !is_there() {
        return;
    }
    let machine = machine("gfx1032", 32);
    let f = meet(256, 32);

    let out = emit(
        |ctx| {
            let module = gpu(ctx, &f, &machine, true)?;
            for f in module.funcs() {
                f.set_attr("amdgpu-num-vgpr", "1");
            }

            Ok(module)
        },
        &machine,
        "default<O2>",
        FileType::Asm,
    );

    assert!(out.is_err_and(|e| e.0.contains("registers")));
}

/// Checks that blocks cover the grid with at most `waste` threads for each point.
fn covers(grid: [u32; 3], wave: u32, waste: f64) {
    let (blocks, block) = divide(1, grid, wave).unwrap();
    assert!(block.iter().product::<u32>() <= 64, "{grid:?} {block:?}");

    for k in 0..3 {
        let count = |blocks: u32| u64::from(blocks) * u64::from(block[k]);
        assert!(count(blocks[k]) >= u64::from(grid[k]));
        assert!(count(blocks[k] - 1) < u64::from(grid[k]), "an empty block");
    }

    let total = |n: [u32; 3]| n.iter().map(|&n| f64::from(n)).product::<f64>();
    let threads = total(blocks) * total(block);
    assert!(
        threads <= waste * total(grid),
        "{grid:?} {blocks:?} {block:?}"
    );
}

#[test]
fn blocks_cover_the_grid() {
    const MOST: u32 = i32::MAX as u32;

    for wave in [32, 64] {
        covers([1, 1, 1], wave, 1.0);
        covers([1 << 20, 1, 1], wave, 1.0);
        covers([1920, 1080, 1], wave, 1.1);
        covers([300, 1000, 1], wave, 1.3);
        covers([1, 1000, 7], wave, 1.1);
        covers([5, 5, 5], wave, 1.5);
        covers([MOST, 1, 1], wave, 1.1);
        covers([3, MOST, 1], wave, 1.1);

        for n in 1..3000 {
            covers([n, 1, 1], wave, 2.0);
        }
    }
}

#[test]
fn blocks_are_as_the_kernel_asks() {
    let one = |grid| divide(1, grid, 32);
    assert_eq!(one([4096, 4, 1]), Some(([64, 4, 1], [64, 1, 1])));
    assert_eq!(one([300, 1, 1]), Some(([5, 1, 1], [64, 1, 1])));
    assert_eq!(one([4, 4, 100]), Some(([1, 1, 25], [4, 4, 4])));
    assert_eq!(one([1, 1 << 31, 1]), None);

    let many = |grid| divide(64, grid, 32);
    assert_eq!(many([10, 20, 30]), Some(([10, 20, 30], [64, 1, 1])));
    assert_eq!(many([1 << 26, 1, 1]), None);
}

#[test]
fn the_grid_lies_behind_the_parameters() {
    let bytes = tail([1, 2, 3], [4, 5, 6]).map(u64::to_le_bytes).concat();
    let halves: Vec<u8> = bytes.into_iter().step_by(4).collect();

    assert_eq!(halves, [1, 2, 3, 4, 5, 6]);
}
