//! Code for graphics processors. It cannot run here, so LLVM checks and compiles it.

#[path = "../../opt/benches/kern/mod.rs"]
#[allow(dead_code, reason = "a benchmark uses the rest")]
mod kern;

use llvr::{
    Context, FileType, MachineOpts, PassOpts, Pipeline, RelocModel, Target, TargetMachine, Verify,
};
use yo_device::Level;
use yo_llvm::gpu;
use yo_opt::optimize;
use yo_yl::{Access, Builder, Flags, Func, Op, Param, Scalar, Ty};

/// Returns a processor with subgroups of 32 threads, unless this LLVM has no code for it.
fn machine() -> Option<TargetMachine> {
    if let Err(e) = Target::init("AMDGPU") {
        println!("skipped: {e}");
        return None;
    }

    let opts = MachineOpts {
        cpu: "gfx1032",
        features: "+wavefrontsize32",
        reloc: RelocModel::Pic,
        ..MachineOpts::default()
    };

    Some(TargetMachine::new("amdgcn-amd-amdhsa", &opts).unwrap())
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
    let Some(machine) = machine() else { return };

    let kernels = kern::kernels().into_iter();
    let kernels = kernels.map(|(name, f)| (name.to_owned(), f));

    for (name, kernel) in kernels.chain(functions()) {
        for level in [Level::None, Level::Balanced] {
            let (f, _) = optimize(&kernel, &kern::gpu(), level).unwrap();
            let text = assembly(&machine, &f);

            assert!(text.contains("yo_entry.kd"), "{text}");

            if let Ok(folder) = std::env::var("YO_ASM") {
                let name = format!("{folder}/{name}-{level:?}");
                std::fs::write(format!("{name}.yl"), f.to_string()).unwrap();
                std::fs::write(format!("{name}.s"), text).unwrap();
            }
        }
    }
}
