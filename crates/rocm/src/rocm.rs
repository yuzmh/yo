//! The device: what a card can do, and launches.

use std::{any::Any, path::PathBuf, sync::Arc};

use yo_device::{Caps, Code, Device, Error, Kind, Level, Mem, Result};
use yo_llvm::{Cache, divide, tail};
use yo_yl::{Func, ParamKind};

use crate::{
    card::Card,
    chip::Chip,
    code::{Compiler, Kernel},
    hip::{Hip, attr},
};

/// The most threads of a group. Cards have no more, and the code of kernels counts on it.
const THREADS: u32 = 1024;

/// The words of a launch that need no memory of the heap.
const WORDS: usize = 64;

/// A GPU of AMD.
///
/// Launches return at once, and run one after another. Several threads may use the device.
/// If the card fails, for example because a kernel leaves its arrays, the next calls return
/// the error, and the device cannot be used any more.
pub struct Rocm {
    caps: Caps,
    compiler: Arc<Compiler>,
    card: Arc<Card>,
}

impl Rocm {
    /// Opens the card with a number, for which LLVM optimizes as the level says. Compiled
    /// kernels are kept in the cache folder of the user.
    ///
    /// Without ROCm or a card, this is an error.
    pub fn open(index: u32, level: Level) -> Result<Self> {
        Self::new(index, Cache::of_user("rocm"), level)
    }

    /// Opens a card, with compiled kernels in a folder, or only in memory.
    pub fn with_cache(index: u32, dir: Option<PathBuf>, level: Level) -> Result<Self> {
        Self::new(index, dir.map(Cache::at), level)
    }

    fn new(index: u32, cache: Option<Cache>, level: Level) -> Result<Self> {
        let hip = Hip::open()?;
        let index = i32::try_from(index)
            .ok()
            .filter(|&k| k < hip.count)
            .ok_or_else(|| {
                Error::new(format!(
                    "rocm: there is no card {index}: this computer has {}, counted from 0",
                    hip.count
                ))
            })?;

        let id = hip.chip(index)?;
        let subgroup = hip.attribute(index, attr::SUBGROUP)?;
        if !id.starts_with("gfx") || ![32, 64].contains(&subgroup) {
            return Err(Error::new(format!(
                "rocm: Yo does not know the chip {id:?} with subgroups of {subgroup}"
            )));
        }

        let compiler = Compiler::new(Chip { id, subgroup }, cache, level)?;

        let caps = Caps {
            name: hip.name(index)?,
            kind: Kind::Gpu,
            // Each thread has registers of one number.
            vector_bits: 32,
            max_threads: hip.attribute(index, attr::THREADS)?.min(THREADS),
            subgroups: (subgroup, subgroup),
            shared_bytes: hip.attribute(index, attr::SHARED)?,
            f16: true,
            f64: true,
            small_ints: true,
            i64: true,
            // LLVM writes a loop for chips without the instruction.
            atomic_f32: true,
            native_math: true,
            tag: compiler.tag().into(),
        };

        Ok(Self {
            caps,
            compiler: Arc::new(compiler),
            card: Arc::new(Card::open(hip, index)?),
        })
    }
}

impl Device for Rocm {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn alloc(&self, bytes: usize) -> Result<Mem> {
        self.card.alloc(bytes)
    }

    fn free(&self, mem: Mem) {
        self.card.free(mem);
    }

    fn write(&self, mem: Mem, offset: usize, bytes: &[u8]) -> Result<()> {
        self.card.write(mem, offset, bytes)
    }

    fn read(&self, mem: Mem, offset: usize, out: &mut [u8]) -> Result<()> {
        self.card.read(mem, offset, out)
    }

    fn compile(&self, func: &Func) -> Result<Box<dyn Code>> {
        Ok(Box::new(self.compiler.compile(&self.card, func)?))
    }

    fn launch(&self, code: &dyn Code, grid: [u32; 3], args: &[u64]) -> Result<()> {
        let code: &dyn Any = code;
        let Some(kernel) =
            (code.downcast_ref::<Kernel>()).filter(|kernel| Arc::ptr_eq(&kernel.card, &self.card))
        else {
            return Err(Error::new("the code belongs to another device"));
        };
        check(&kernel.func, args)?;

        if grid.contains(&0) {
            return Ok(());
        }

        let (blocks, block) = divide(kernel.func.threads, grid, self.caps.subgroups.0)
            .ok_or_else(|| Error::new(format!("rocm: the grid {grid:?} is too large")))?;

        let tail = tail(grid, block);
        let count = args.len() + tail.len();
        let mut few = [0; WORDS];
        let mut many = Vec::new();
        let words = if count <= WORDS {
            &mut few[..count]
        } else {
            many.resize(count, 0);
            &mut many[..]
        };

        let (front, back) = words.split_at_mut(args.len());
        front.copy_from_slice(args);
        back.copy_from_slice(&tail);

        (self.card).launch(&kernel.loaded, blocks, block, words, &kernel.pointers)
    }

    fn sync(&self) -> Result<()> {
        self.card.sync()
    }
}

/// Checks what the code of a kernel relies on. Whether pointers lead into arrays is checked
/// at the launch.
fn check(f: &Func, args: &[u64]) -> Result<()> {
    if args.len() != f.params.len() {
        return Err(Error::new(format!(
            "`{}` takes {} arguments, not {}",
            f.name,
            f.params.len(),
            args.len()
        )));
    }

    for (param, &word) in f.params.iter().zip(args) {
        let ok = match param.kind {
            ParamKind::Ptr { align, .. } => word.is_multiple_of(align.into()),

            ParamKind::Scalar {
                range: Some((min, max)),
            } if param.elem.is_int() => (min..=max).contains(&param.elem.signed(word)),

            ParamKind::Scalar { .. } => true,
        };

        if !ok {
            return Err(Error::new(format!(
                "`{}` of `{}` cannot be {word:#x}",
                param.name, f.name
            )));
        }
    }

    Ok(())
}
