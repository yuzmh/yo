//! From a kernel to code on a card.

use std::{
    ffi::CString,
    mem,
    sync::{Arc, atomic::AtomicU64},
};

use llvr::{
    Buffer, CodeGenLevel, Context, FileType, MachineOpts, PassOpts, Pipeline, RelocModel, Target,
    TargetMachine, Verify, rt,
};
use yo_device::{Code, Error, Level, Result};
use yo_llvm::{Cache, ENTRY, Group, gpu, group, key};
use yo_yl::{Func, ParamKind};

use crate::{
    card::{Card, Loaded},
    chip::Chip,
    link::Linker,
};

/// The system of LLVM for cards that ROCm drives.
const TRIPLE: &str = "amdgcn-amd-amdhsa";

/// More features for LLVM. With `,+cumode`, the threads of a group stay on one half of a
/// pair of compute units of `gfx10` and later.
const MODE: &str = "";

/// Returns the passes of LLVM, and how hard it tries to choose instructions.
fn pipeline(level: Level) -> (&'static str, CodeGenLevel) {
    match level {
        Level::None | Level::Balanced => ("default<O2>", CodeGenLevel::Default),
        Level::Max => ("default<O3>", CodeGenLevel::Aggressive),
    }
}

fn failed(e: llvr::Error) -> Error {
    Error::new(format!("LLVM: {e}"))
}

/// Compiles kernels for one kind of chip.
pub(crate) struct Compiler {
    chip: Chip,
    level: Level,
    cache: Option<Cache>,

    /// What code depends on besides the kernel.
    tag: String,
}

impl Compiler {
    /// Returns a compiler, if LLVM can write code for these cards.
    pub fn new(chip: Chip, cache: Option<Cache>, level: Level) -> Result<Self> {
        Target::init("AMDGPU").map_err(failed)?;

        let (major, minor, patch) = rt::version();
        let tag = format!(
            "{} {} LLVM {major}.{minor}.{patch} {:x} {}",
            chip.id,
            chip.features() + MODE,
            yo_llvm::VERSION,
            pipeline(level).0
        );

        Ok(Self {
            chip,
            level,
            cache,
            tag,
        })
    }

    /// Returns what tells the code of this compiler from that of others.
    pub fn tag(&self) -> &str {
        &self.tag
    }

    /// Runs LLVM.
    pub fn generate(&self, f: &Func, kind: FileType) -> Result<Buffer> {
        let (passes, level) = pipeline(self.level);
        let opts = MachineOpts {
            cpu: self.chip.cpu(),
            features: &(self.chip.features() + MODE),
            level,
            reloc: RelocModel::Pic,
            ..MachineOpts::default()
        };
        let machine = TargetMachine::new(TRIPLE, &opts).map_err(failed)?;

        let ctx = Context::new();
        let mut module = gpu(&ctx, f, &machine)?;
        if cfg!(debug_assertions) {
            module.verify().map_err(failed)?;
        }

        // A thread is one lane already. Vectors would only be taken apart again, after LLVM
        // unrolled the loops for them.
        let opts = PassOpts::new().vectorize(false).interleave(false);

        Pipeline::from(passes)
            .run(&mut module, Some(&machine), &opts)
            .and_then(|()| machine.emit(&mut module, kind))
            .map_err(failed)
    }

    /// Returns a kernel as a shared object.
    pub fn image(&self, f: &Func) -> Result<Vec<u8>> {
        let object = self.generate(f, FileType::Object)?;

        Linker::open()?.link(&object, &self.chip.id)
    }

    /// Compiles a kernel and loads it, or takes it from the disk.
    pub fn compile(self: &Arc<Self>, card: &Arc<Card>, f: &Func) -> Result<Kernel> {
        let stored = self.cache.as_ref().map(|cache| (cache, key(f, &self.tag)));

        if let Some((cache, key)) = &stored
            && let Some(image) = cache.load(key)
            && let Ok(kernel) = self.load(card, f, image)
        {
            return Ok(kernel);
        }

        let image = self.image(f)?;
        if let Some((cache, key)) = &stored {
            cache.store(key, &image);
        }

        self.load(card, f, image)
    }

    fn load(self: &Arc<Self>, card: &Arc<Card>, f: &Func, image: Vec<u8>) -> Result<Kernel> {
        let name = CString::new(ENTRY).map_err(Error::new)?;
        let loaded = card.load(image, &name)?;

        let is_ptr = |k: &u32| matches!(f.params[*k as usize].kind, ParamKind::Ptr { .. });

        Ok(Kernel {
            group: group(f),
            pointers: (0..f.params.len() as u32).filter(is_ptr).collect(),
            func: f.clone(),
            used: AtomicU64::new(0),
            loaded,
            card: card.clone(),
            compiler: self.clone(),
        })
    }
}

/// A kernel on a card.
pub(crate) struct Kernel {
    pub func: Func,
    pub group: Group,

    /// The numbers of the parameters that are pointers.
    pub pointers: Vec<u32>,

    /// The number of the last launch.
    pub used: AtomicU64,

    pub loaded: Loaded,
    pub card: Arc<Card>,
    compiler: Arc<Compiler>,
}

impl Code for Kernel {
    fn text(&self) -> String {
        match self.compiler.generate(&self.func, FileType::Asm) {
            Ok(text) => String::from_utf8_lossy(&text).into_owned(),
            Err(e) => format!("; {e}"),
        }
    }

    fn bytes(&self) -> usize {
        self.loaded.image.len()
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        let used = *self.used.get_mut();

        self.card.bury(mem::take(&mut self.loaded), used);
    }
}
