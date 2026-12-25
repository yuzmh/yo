//! From a kernel to code on a card.

use std::{ffi::CString, mem, sync::Arc};

use llvr::{Buffer, CodeGenLevel, FileType, MachineOpts, RelocModel, Target, TargetMachine};
use yo_device::{Code, Error, Level, Result};
use yo_llvm::{Cache, ENTRY, emit, failed, gpu, key, pipeline, version};
use yo_yl::{Func, ParamKind};

use crate::{
    card::{Card, Loaded},
    chip::Chip,
    link::Linker,
};

/// The system of LLVM for cards that ROCm drives.
const TRIPLE: &str = "amdgcn-amd-amdhsa";

/// Returns whether code, as an object or as text, moves registers to memory. LLVM counts
/// that for the loader.
fn spills(code: &[u8]) -> bool {
    [b".sgpr_spill_count", b".vgpr_spill_count"]
        .iter()
        .any(|name| {
            let Some(at) = code.windows(name.len()).position(|w| w == *name) else {
                return true;
            };
            let count = &code[at + name.len()..];

            // Objects have a byte there, and text has digits behind a colon.
            !match count.strip_prefix(b":") {
                Some(text) => text.trim_ascii_start().starts_with(b"0"),
                None => count.starts_with(&[0]),
            }
        })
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

        let own: [&[u8]; 3] = [
            include_bytes!("chip.rs"),
            include_bytes!("code.rs"),
            include_bytes!("link.rs"),
        ];
        let tag = format!(
            "{} {} {} {}",
            chip.id,
            chip.features(),
            version(&own),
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
    ///
    /// Its allocator of registers splits groups of them, such as the arguments of the
    /// kernel, and when it then moves a part to memory, it writes over the rest:
    /// <https://github.com/llvm/llvm-project/issues/225054>. So code that moves registers to
    /// memory is not used, but made again: first with fewer registers in use at once, and
    /// then with the simple allocator, which splits nothing.
    fn generate(&self, f: &Func, kind: FileType) -> Result<Buffer> {
        let (passes, level) = pipeline(self.level);

        for fast in [true, false] {
            let code = self.emit(f, kind, passes, level, fast);

            if code.as_ref().is_ok_and(|code| !spills(code)) {
                return code;
            }
        }

        self.emit(f, kind, passes, CodeGenLevel::None, false)
    }

    fn emit(
        &self,
        f: &Func,
        kind: FileType,
        passes: &str,
        level: CodeGenLevel,
        fast: bool,
    ) -> Result<Buffer> {
        let opts = MachineOpts {
            cpu: self.chip.cpu(),
            features: &self.chip.features(),
            level,
            reloc: RelocModel::Pic,
            ..MachineOpts::default()
        };
        let machine = TargetMachine::new(TRIPLE, &opts).map_err(failed)?;

        emit(|ctx| gpu(ctx, f, &machine, fast), &machine, passes, kind)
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

        let object = self.generate(f, FileType::Object)?;
        let image = Linker::open()?.link(&object, &self.chip.id)?;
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
            pointers: (0..f.params.len() as u32).filter(is_ptr).collect(),
            func: f.clone(),
            loaded,
            card: card.clone(),
            compiler: self.clone(),
        })
    }
}

/// A kernel on a card.
pub(crate) struct Kernel {
    pub func: Func,

    /// The numbers of the parameters that are pointers.
    pub pointers: Vec<u32>,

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
        self.card.bury(mem::take(&mut self.loaded));
    }
}
