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
use yo_yl::Func;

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

#[test]
fn kernels_compile() {
    let Some(machine) = machine() else { return };

    for (name, kernel) in kern::kernels() {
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
