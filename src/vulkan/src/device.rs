//! A device of Vulkan behind the contract of [`yo_device`].

use std::{
    any::Any,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use yo_device::{Caps, Code, Device, Error, Mem, Result};
use yo_yl::{Access, Func, Param, ParamKind};

use crate::{
    gpu::{self, Gpu},
    kernel::{Cache, Kernel},
    queue::{Queue, Use},
};

/// Returns the names of the devices that Yo can use, the fastest kind first. Their
/// places are what [`Vulkan::open`] takes.
pub fn devices() -> Result<Vec<String>> {
    gpu::names()
}

/// An open device.
pub struct Vulkan {
    queue: Mutex<Queue>,
    cache: Cache,
    gpu: Arc<Gpu>,
}

impl Vulkan {
    /// Opens the device with an index in [`devices`].
    pub fn open(index: usize) -> Result<Self> {
        let gpu = Gpu::open(index)?;

        Ok(Self {
            queue: Mutex::new(Queue::new(gpu.clone())?),
            cache: Cache::new(gpu.clone())?,
            gpu,
        })
    }

    /// Returns the queue, unless the device was lost.
    fn queue(&self) -> Result<MutexGuard<'_, Queue>> {
        // A panic leaves no half recorded command behind.
        let queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        queue.check()?;

        Ok(queue)
    }
}

/// Checks that a copy lies within a buffer.
fn check_range(mem: Mem, offset: usize, bytes: usize) -> Result<()> {
    let end = offset.checked_add(bytes);
    if end.is_some_and(|end| end <= mem.bytes) {
        return Ok(());
    }

    Err(Error::new(format!(
        "vulkan: {bytes} bytes at {offset} are not in a buffer of {}",
        mem.bytes
    )))
}

/// Checks that a number has the values that the kernel relies on.
fn check_number(param: &Param, word: u64) -> Result<()> {
    let ParamKind::Scalar {
        range: Some((min, max)),
    } = param.kind
    else {
        return Ok(());
    };

    let shift = 64 - param.elem.bits();
    let value = (word << shift) as i64 >> shift;
    if (min..=max).contains(&value) {
        return Ok(());
    }

    Err(Error::new(format!(
        "{} is {value}, but has to lie from {min} to {max}",
        param.name
    )))
}

impl Device for Vulkan {
    fn caps(&self) -> &Caps {
        &self.gpu.target.caps
    }

    fn alloc(&self, bytes: usize) -> Result<Mem> {
        self.queue()?.heap.alloc(&self.gpu, bytes)
    }

    fn free(&self, mem: Mem) {
        if let Ok(mut queue) = self.queue() {
            queue.free(mem);
        }
    }

    fn write(&self, mem: Mem, offset: usize, bytes: &[u8]) -> Result<()> {
        check_range(mem, offset, bytes.len())?;

        self.queue()?.write(mem, offset, bytes)
    }

    fn read(&self, mem: Mem, offset: usize, out: &mut [u8]) -> Result<()> {
        check_range(mem, offset, out.len())?;

        self.queue()?.read(mem, offset, out)
    }

    fn compile(&self, func: &Func) -> Result<Box<dyn Code>> {
        let kernel = Kernel::new(self.gpu.clone(), func, &self.cache)?;

        Ok(Box::new(kernel))
    }

    fn launch(&self, code: &dyn Code, grid: [u32; 3], args: &[u64]) -> Result<()> {
        let kernel = (code as &dyn Any)
            .downcast_ref::<Kernel>()
            .filter(|k| k.program.is_for(&self.gpu))
            .ok_or_else(|| Error::new("vulkan: the kernel is for another device"))?;
        let wrong = |what: String| Err(Error::new(format!("{}: {what}", kernel.name)));

        if args.len() != kernel.params.len() {
            let want = kernel.params.len();
            return wrong(format!("takes {want} arguments, not {}", args.len()));
        }
        if grid.contains(&0) {
            return Ok(());
        }

        let (pipeline, groups) = kernel.fit(grid, &self.cache)?;
        let limits = self.gpu.limits.max_compute_work_group_count;
        if (0..3).any(|k| groups[k] > limits[k]) {
            return wrong(format!(
                "the grid {grid:?} is larger than the device permits"
            ));
        }

        let mut queue = self.queue()?;
        let mut uses = Vec::with_capacity(args.len());
        for (param, &word) in kernel.params.iter().zip(args) {
            let ParamKind::Ptr { access, align, .. } = param.kind else {
                check_number(param, word)?;
                continue;
            };
            let Some(live) = queue.heap.at(word) else {
                return wrong(format!("{} leads to no buffer of the device", param.name));
            };
            if !word.is_multiple_of(u64::from(align)) {
                return wrong(format!("{} is not aligned to {align} bytes", param.name));
            }
            uses.push(Use {
                mem: live.mem,
                reads: access != Access::Write,
                writes: access != Access::Read,
            });
        }

        let mut words = vec![grid[0], grid[1], grid[2], 0];
        if kernel.indirect {
            let at = queue.spill(args)?;
            words.extend(halves(at));
        } else {
            words.extend(args.iter().copied().flat_map(halves));
        }

        queue.launch(&kernel.program, pipeline, groups, &words, &uses)
    }

    fn sync(&self) -> Result<()> {
        self.queue()?.sync()
    }
}

fn halves(word: u64) -> [u32; 2] {
    [word as u32, (word >> 32) as u32]
}
