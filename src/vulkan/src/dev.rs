//! A device of Vulkan behind the contract of [`yo_device`].

use std::{
    any::Any,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use yo_device::{Caps, Code, Device, Error, Mem, Result, Source};
use yo_yl::{Access, Func, Param, ParamKind, Scalar};

use crate::{
    code::{Cache, Kernel},
    gpu::{self, Gpu},
    queue::{Launch, Queue, Use},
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

    /// The most workgroups of one dispatch.
    most_groups: [u32; 3],
    gpu: Arc<Gpu>,
}

impl Vulkan {
    /// Opens the device with an index in [`devices`].
    pub fn open(index: usize) -> Result<Self> {
        let gpu = Gpu::open(index)?;

        Ok(Self {
            queue: Mutex::new(Queue::new(gpu.clone())?),
            cache: Cache::new(gpu.clone())?,
            most_groups: gpu.limits.max_compute_work_group_count,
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

/// Launches.
impl Vulkan {
    /// Whether arithmetic on a floating-point type keeps numbers below the normal range.
    /// Other devices may take them, and results like them, for zeros.
    pub fn keeps_denormals(&self, elem: Scalar) -> bool {
        // Those that the device lacks are computed in single precision.
        let elem = match elem {
            Scalar::BF16 => Scalar::F32,
            Scalar::F16 if !self.caps().f16 => Scalar::F32,
            elem => elem,
        };

        self.gpu.target.controls.denorm[elem.bits() as usize / 32]
    }

    /// Runs a kernel several times, one after another, and returns the seconds that the
    /// device needed for each on average, by its own clock.
    ///
    /// A device that did nothing before runs slowly at first, so only later calls tell
    /// something about the kernel.
    ///
    /// # Contract
    ///
    /// As for [`launch`](Device::launch).
    pub fn time(&self, code: &dyn Code, grid: [u32; 3], args: &[u64], runs: u32) -> Result<f64> {
        if grid.contains(&0) || runs == 0 {
            return Ok(0.0);
        }

        let mut queue = self.queue()?;
        let mut launch = self.prepare(&mut queue, code, grid, args)?;

        Ok(queue.time(&mut launch, runs)? / f64::from(runs))
    }

    /// Sets how many workgroups a dispatch may have in each dimension, up to what the
    /// device permits. Larger grids take several dispatches. This tests them where no grid
    /// is large enough.
    pub fn limit_groups(&mut self, most: [u32; 3]) {
        let limits = self.gpu.limits.max_compute_work_group_count;

        self.most_groups = [0, 1, 2].map(|k| most[k].clamp(1, limits[k]));
    }

    /// Checks the arguments of a launch, and returns all that the queue needs.
    fn prepare<'a>(
        &self,
        queue: &mut Queue,
        code: &'a dyn Code,
        grid: [u32; 3],
        args: &[u64],
    ) -> Result<Launch<'a>> {
        let kernel = (code as &dyn Any)
            .downcast_ref::<Kernel>()
            .filter(|k| k.program.is_for(&self.gpu))
            .ok_or_else(|| Error::new("vulkan: the kernel is for another device"))?;
        let wrong = |what: String| Err(Error::new(format!("{}: {what}", kernel.name)));

        if args.len() != kernel.params.len() {
            let want = kernel.params.len();
            return wrong(format!("takes {want} arguments, not {}", args.len()));
        }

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

        // The numbers of groups have a sign in kernels.
        if grid.iter().any(|&n| n > i32::MAX as u32) {
            return wrong(format!(
                "the grid {grid:?} is larger than numbers of 32 bits permit"
            ));
        }

        let (pipeline, groups) = kernel.fit(grid, self.most_groups, &self.cache)?;

        let mut words = vec![grid[0], grid[1], grid[2], 0];
        if kernel.indirect {
            let at = queue.spill(args)?;
            words.extend(halves(at));
        } else {
            words.extend(args.iter().copied().flat_map(halves));
        }

        Ok(Launch {
            program: &kernel.program,
            pipeline,
            groups,
            most: self.most_groups,
            words,
            uses,
        })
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
        self.queue()?.alloc(bytes)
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

    /// Makes a kernel from a module of SPIR-V, or from text for a compiler of this
    /// machine. The [documentation of the crate](crate#shaders-by-hand) says what the
    /// code can rely on, and what it has to do.
    fn load(&self, source: &Source<'_>) -> Result<Box<dyn Code>> {
        let kernel = Kernel::load(self.gpu.clone(), source, &self.cache)?;

        Ok(Box::new(kernel))
    }

    fn launch(&self, code: &dyn Code, grid: [u32; 3], args: &[u64]) -> Result<()> {
        if grid.contains(&0) {
            return Ok(());
        }

        let mut queue = self.queue()?;
        let mut launch = self.prepare(&mut queue, code, grid, args)?;

        queue.launch(&mut launch)
    }

    fn sync(&self) -> Result<()> {
        self.queue()?.sync()
    }
}

fn halves(word: u64) -> [u32; 2] {
    [word as u32, (word >> 32) as u32]
}
