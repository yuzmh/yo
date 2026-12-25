//! From a module to machine code.

use std::sync::{Arc, Mutex, PoisonError};

use llvr::{
    Buffer, CodeGenLevel, Context, FileType, Module, PassOpts, Pipeline, Severity, TargetMachine,
    Verify, blake3::Blake3, rt,
};
use yo_device::{Error, Level, Result};

/// Returns the passes of LLVM, and how hard it tries to choose instructions.
///
/// In the benchmark `compile` of the CPU, O3 takes up to twice as long for code that is
/// seldom faster, so it is left to those who ask for it. Code of O1 is up to four times
/// slower.
pub fn pipeline(level: Level) -> (&'static str, CodeGenLevel) {
    match level {
        Level::None | Level::Balanced => ("default<O2>", CodeGenLevel::Default),
        Level::Max => ("default<O3>", CodeGenLevel::Aggressive),
    }
}

/// Returns what stored code depends on besides the kernel and the options: the versions of
/// LLVM and Yo, the source of this crate, and `own`, the source of a backend.
pub fn version(own: &[&[u8]]) -> String {
    let source: [&[u8]; 6] = [
        include_bytes!("unit.rs"),
        include_bytes!("body.rs"),
        include_bytes!("emit.rs"),
        include_bytes!("gpu.rs"),
        include_bytes!("mem.rs"),
        include_bytes!("word.rs"),
    ];

    let mut hash = Blake3::new();
    for file in source.iter().chain(own) {
        hash.update(file);
    }
    let hash = u64::from_le_bytes(*hash.finish().first_chunk().expect("32 bytes"));

    let (major, minor, patch) = rt::version();
    let yo = env!("CARGO_PKG_VERSION");

    format!("LLVM {major}.{minor}.{patch} Yo {yo} {hash:x}")
}

/// Runs passes on the module that `build` makes, and generates its code for a machine.
///
/// LLVM reports some errors, such as a lack of registers, and goes on with code that is
/// wrong. Here they are errors like all others.
pub fn emit(
    build: impl for<'c> FnOnce(&'c Context) -> Result<Module<'c>>,
    machine: &TargetMachine,
    passes: &str,
    kind: FileType,
) -> Result<Buffer> {
    let first = Arc::new(Mutex::new(None));
    let slot = first.clone();

    let mut ctx = Context::new();
    ctx.on_diagnostic(move |found| {
        if found.severity() == Severity::Error {
            let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
            slot.get_or_insert_with(|| failed(found));
        }
    });

    let mut module = build(&ctx)?;
    if cfg!(debug_assertions) {
        module.verify().map_err(failed)?;
    }

    let code = Pipeline::from(passes)
        .run(&mut module, Some(machine), &PassOpts::new())
        .and_then(|()| machine.emit(&mut module, kind))
        .map_err(failed)?;

    match first.lock().unwrap_or_else(PoisonError::into_inner).take() {
        Some(e) => Err(e),
        None => Ok(code),
    }
}

/// Turns an error of LLVM into one of a device.
pub fn failed(e: impl std::fmt::Display) -> Error {
    Error::new(format!("LLVM: {e}"))
}
