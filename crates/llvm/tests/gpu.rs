//! Code for graphics processors. It cannot run here, so LLVM checks and compiles it.

#[path = "../../opt/benches/kern/mod.rs"]
#[allow(dead_code, reason = "a benchmark uses the rest")]
mod kern;

use std::{env, fs, thread};

use llvr::{
    Context, FileType, MachineOpts, PassOpts, Pipeline, RelocModel, Target, TargetMachine, Verify,
};
use yo_device::{Caps, Level};
use yo_llvm::gpu;
use yo_opt::optimize;
use yo_yl::{Access, Builder, Flags, Func, Op, Param, Scalar, Ty};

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
    let ctx = Context::new();
    let mut module = gpu(&ctx, f, machine).unwrap_or_else(|e| panic!("{e}\n{f}"));
    module
        .verify()
        .unwrap_or_else(|e| panic!("{e}\n{f}\n{module}"));

    Pipeline::from("default<O2>")
        .run(&mut module, Some(machine), &PassOpts::new())
        .unwrap();
    let out = machine.emit(&mut module, FileType::Asm).unwrap();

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
            gpu(&Context::new(), &b.finish(), &machine).is_err(),
            "{op:?}"
        );
    }
}
