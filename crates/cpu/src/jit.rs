//! From a kernel to machine code in memory.

use std::{
    ptr,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU32, AtomicUsize, Ordering},
    },
};

use llvr::{
    Buffer, CodeGenLevel, Context, FileType, LLJIT, MachineOpts, PassOpts, Pipeline, RelocModel,
    Target, TargetMachine, Verify, orc::Generator,
};
use yo_device::{Code, Error, Level, Result};
use yo_llvm::{ENTRY, Entry, scratch, translate};
use yo_yl::Func;

use crate::{
    cache::{Cache, key},
    half,
};

/// Returns the passes of LLVM, and how hard it tries to choose instructions.
///
/// In the benchmark `compile`, O3 takes up to twice as long for code that is seldom
/// faster, so it is left to those who ask for it. Code of O1 is up to four times slower.
fn pipeline(level: Level) -> (&'static str, CodeGenLevel) {
    match level {
        Level::None | Level::Balanced => ("default<O2>", CodeGenLevel::Default),
        Level::Max => ("default<O3>", CodeGenLevel::Aggressive),
    }
}

/// Returns the features of the processor.
fn features() -> String {
    let mut all = Target::host_features().to_string();

    // LLVM does not tell on each system, but every ARM processor of 64 bits has them.
    if cfg!(target_arch = "aarch64") {
        all.push_str(",+neon");
    }

    all
}

pub(crate) fn failed(e: llvr::Error) -> Error {
    Error::new(format!("LLVM: {e}"))
}

/// Locks data that is valid after every step, so that a panic elsewhere does not matter.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Compiles kernels and owns their code.
pub(crate) struct Compiler {
    jit: LLJIT,
    level: Level,
    /// Machines that no thread uses. One takes 0.2 ms to create.
    machines: Mutex<Vec<TargetMachine>>,
    cache: Option<Cache>,
    /// What code depends on besides the kernel.
    tag: String,
    /// What the processor has, as LLVM writes it.
    features: String,
    /// The names of libraries whose kernel is gone. A library cannot be removed.
    spare: Mutex<Vec<String>>,
    libs: AtomicUsize,
}

/// A kernel that is ready to run.
pub(crate) struct Kernel {
    pub entry: Entry,
    pub func: Func,
    /// The bytes of scratch memory that each thread provides.
    pub scratch: usize,
    /// The bits of the measured nanoseconds for each grid point, or 0.
    pub speed: AtomicU32,
    bytes: usize,
    /// The library in the JIT with nothing but this kernel.
    lib: String,
    compiler: Arc<Compiler>,
}

impl Compiler {
    pub fn new(cache: Option<Cache>, tag: &str, level: Level) -> Result<Self> {
        let (passes, _) = pipeline(level);

        Ok(Self {
            jit: LLJIT::new().map_err(failed)?,
            level,
            machines: Mutex::default(),
            cache,
            tag: format!("{tag} {passes}"),
            features: features(),
            spare: Mutex::default(),
            libs: AtomicUsize::new(0),
        })
    }

    pub fn compile(self: &Arc<Self>, f: &Func) -> Result<Kernel> {
        let stored = self.cache.as_ref().map(|cache| (cache, key(f, &self.tag)));

        if let Some((cache, key)) = &stored
            && let Some(object) = cache.load(key)
            && let Ok(kernel) = self.link(f, &object)
        {
            return Ok(kernel);
        }

        let object = self.generate(f, FileType::Object)?;
        if let Some((cache, key)) = &stored {
            cache.store(key, &object);
        }

        self.link(f, &object)
    }

    /// Runs LLVM.
    fn generate(&self, f: &Func, kind: FileType) -> Result<Buffer> {
        let spare = lock(&self.machines).pop();
        let machine = match spare {
            Some(machine) => machine,
            None => machine(&self.features, self.level)?,
        };

        let ctx = Context::new();
        let mut module = translate(&ctx, f, &self.features)?;
        module.set_triple(&machine.triple());
        machine.layout().apply(&mut module);
        if cfg!(debug_assertions) {
            module.verify().map_err(failed)?;
        }

        let passes = Pipeline::from(pipeline(self.level).0);
        let out = passes
            .run(&mut module, Some(&machine), &PassOpts::new())
            .and_then(|()| machine.emit(&mut module, kind))
            .map_err(failed);
        lock(&self.machines).push(machine);

        out
    }

    /// Loads an object file into a library of its own, since all have the same symbol.
    fn link(self: &Arc<Self>, f: &Func, object: &[u8]) -> Result<Kernel> {
        let spare = lock(&self.spare).pop();
        let name = match spare {
            Some(name) => name,
            None => self.library().map_err(failed)?,
        };
        let lib = (self.jit.dylib(&name)).ok_or_else(|| Error::new("a library is lost"))?;

        let found = lib
            .define(half::unit(&self.jit))
            .and_then(|()| lib.add_object(Buffer::new(object, "kernel")))
            .and_then(|()| lib.lookup(ENTRY));
        let addr = match found {
            Ok(addr) if addr != 0 => addr,
            other => {
                self.unlink(name);
                let text = other.map_or_else(|e| e.to_string(), |_| "no entry".into());
                return Err(Error::new(format!("LLVM cannot link a kernel: {text}")));
            }
        };
        let addr = ptr::with_exposed_provenance::<()>(addr as usize);

        Ok(Kernel {
            // SAFETY: the function has this name and type in every module of `yo_llvm`,
            // and its code stays until the kernel is dropped.
            entry: unsafe { std::mem::transmute::<*const (), Entry>(addr) },
            scratch: scratch(f),
            func: f.clone(),
            speed: AtomicU32::new(0),
            bytes: object.len(),
            lib: name,
            compiler: self.clone(),
        })
    }

    /// Creates a library that finds functions such as `memset` and `pow` in this process.
    fn library(&self) -> llvr::Result<String> {
        let name = format!("yo{}", self.libs.fetch_add(1, Ordering::Relaxed));
        let lib = self.jit.add_bare_dylib(&name)?;
        lib.attach(Generator::process(&self.jit, |_| true)?);

        Ok(name)
    }

    /// Frees the code in a library, and keeps the library for another kernel.
    fn unlink(&self, name: String) {
        if self.jit.dylib(&name).is_some_and(|lib| lib.clear().is_ok()) {
            lock(&self.spare).push(name);
        }
    }
}

/// Describes the processor of this computer.
fn machine(features: &str, level: Level) -> Result<TargetMachine> {
    Target::init_native().map_err(failed)?;

    let opts = MachineOpts {
        cpu: &Target::host_cpu(),
        features,
        level: pipeline(level).1,
        reloc: RelocModel::Pic,
        ..MachineOpts::default()
    };

    TargetMachine::new(&Target::default_triple(), &opts).map_err(failed)
}

impl Code for Kernel {
    fn text(&self) -> String {
        match self.compiler.generate(&self.func, FileType::Asm) {
            Ok(text) => String::from_utf8_lossy(&text).into_owned(),
            Err(e) => format!("# {e}"),
        }
    }

    fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        self.compiler.unlink(std::mem::take(&mut self.lib));
    }
}
