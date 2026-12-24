//! The device: memory and launches.

use std::{
    alloc::{Layout, alloc, dealloc},
    any::Any,
    cell::RefCell,
    ops::Range,
    path::PathBuf,
    ptr::NonNull,
    sync::{Arc, Mutex, atomic::Ordering},
    time::Instant,
};

use llvr::{Target, rt};
use rustc_hash::FxHashMap;
use yo_device::{Caps, Code, Device, Error, Kind, Level, Mem, Result};
use yo_yl::{Func, ParamKind};

use crate::{
    cache::Cache,
    jit::{Compiler, Kernel, failed, lock},
    pool::Pool,
};

/// The alignment of buffers in bytes, which is a line of the cache.
const ALIGN: usize = 64;

/// The least nanoseconds of work that are worth another thread.
const GRAIN: f32 = 10_000.0;

/// The processor of this computer.
///
/// Launches return when the kernel has ended. Several threads may launch at once; those
/// kernels then run one after another, except for short ones, which run on the thread
/// that launches them.
pub struct Cpu {
    caps: Caps,
    compiler: Arc<Compiler>,
    pool: Pool,
    buffers: Mutex<Buffers>,
}

/// The live buffers by key.
#[derive(Default)]
struct Buffers {
    all: FxHashMap<u64, Buffer>,
    last: u64,
}

struct Buffer {
    ptr: NonNull<u8>,
    layout: Layout,
    bytes: usize,
}

// SAFETY: a buffer is only memory. The lock around all buffers orders copies.
unsafe impl Send for Buffer {}

impl Cpu {
    /// Returns the processor, for which LLVM optimizes as the level says. Compiled kernels
    /// are kept in the cache folder of the user.
    pub fn new(level: Level) -> Result<Self> {
        Self::open(Cache::of_user(), level)
    }

    /// Returns the processor, with compiled kernels in a folder, or only in memory.
    pub fn with_cache(dir: Option<PathBuf>, level: Level) -> Result<Self> {
        Self::open(dir.map(Cache::at), level)
    }

    fn open(cache: Option<Cache>, level: Level) -> Result<Self> {
        Target::init_native().map_err(failed)?;
        let caps = caps();

        Ok(Self {
            compiler: Arc::new(Compiler::new(cache, &caps.tag, level)?),
            caps,
            pool: Pool::new(),
            buffers: Mutex::default(),
        })
    }
}

/// Describes the processor.
fn caps() -> Caps {
    let cpu = Target::host_cpu();
    let features = Target::host_features();
    let has = |name: &str| {
        features
            .split(',')
            .any(|f| f.strip_prefix('+') == Some(name))
    };
    let (major, minor, patch) = rt::version();

    Caps {
        name: format!("CPU {cpu}"),
        kind: Kind::Cpu,
        // Several processors slow down with registers of 512 bits.
        vector_bits: if has("avx") { 256 } else { 128 },
        max_threads: 1,
        subgroups: (1, 1),
        // A group is one thread, and what it shares is memory like any other.
        shared_bytes: u32::MAX,
        f16: has("avx512fp16") || has("fullfp16"),
        f64: true,
        small_ints: true,
        i64: true,
        atomic_f32: true,
        native_math: false,
        tag: format!(
            "{cpu} {features} LLVM {major}.{minor}.{patch} {:x}",
            yo_llvm::VERSION
        ),
    }
}

impl Buffers {
    fn find(&self, mem: Mem, offset: usize, len: usize) -> Result<*mut u8> {
        let Some(buffer) = self.all.get(&mem.key) else {
            return Err(Error::new("the memory was freed"));
        };
        if offset.checked_add(len).is_none_or(|end| end > buffer.bytes) {
            return Err(Error::new(format!(
                "{len} bytes at {offset} are outside of a buffer of {} bytes",
                buffer.bytes
            )));
        }

        // SAFETY: the offset is within the buffer.
        Ok(unsafe { buffer.ptr.as_ptr().add(offset) })
    }
}

impl Device for Cpu {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn alloc(&self, bytes: usize) -> Result<Mem> {
        let layout = Layout::from_size_align(bytes.max(1), ALIGN).map_err(Error::new)?;
        // SAFETY: the size is not zero.
        let ptr = NonNull::new(unsafe { alloc(layout) })
            .ok_or_else(|| Error::new(format!("no memory for {bytes} bytes")))?;

        let mut buffers = lock(&self.buffers);
        buffers.last += 1;
        let key = buffers.last;
        buffers.all.insert(key, Buffer { ptr, layout, bytes });

        Ok(Mem {
            addr: ptr.as_ptr().expose_provenance() as u64,
            bytes,
            key,
        })
    }

    fn free(&self, mem: Mem) {
        if let Some(buffer) = lock(&self.buffers).all.remove(&mem.key) {
            // SAFETY: the memory comes from `alloc` with this layout, and is freed once.
            unsafe { dealloc(buffer.ptr.as_ptr(), buffer.layout) }
        }
    }

    fn write(&self, mem: Mem, offset: usize, bytes: &[u8]) -> Result<()> {
        let buffers = lock(&self.buffers);
        let to = buffers.find(mem, offset, bytes.len())?;
        // SAFETY: the range is within a live buffer, which safe code cannot borrow.
        unsafe { to.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) }

        Ok(())
    }

    fn read(&self, mem: Mem, offset: usize, out: &mut [u8]) -> Result<()> {
        let buffers = lock(&self.buffers);
        let from = buffers.find(mem, offset, out.len())?;
        // SAFETY: as in `write`.
        unsafe { from.copy_to_nonoverlapping(out.as_mut_ptr(), out.len()) }

        Ok(())
    }

    fn compile(&self, func: &Func) -> Result<Box<dyn Code>> {
        Ok(Box::new(self.compiler.compile(func)?))
    }

    fn launch(&self, code: &dyn Code, grid: [u32; 3], args: &[u64]) -> Result<()> {
        let code: &dyn Any = code;
        let Some(kernel) = code.downcast_ref::<Kernel>() else {
            return Err(Error::new("the code belongs to another device"));
        };
        check(&kernel.func, args)?;
        let points = points(grid)?;
        if points == 0 {
            return Ok(());
        }

        let job = Job { kernel, grid, args };
        let mut done = 0;
        if job.speed() == 0.0 && points > 1 {
            // One point tells how long all of them take.
            job.run(0..1);
            done = 1;
        }

        let rest = points - done;
        let threads = self.pool.threads();
        if threads == 1 || rest as f32 * job.speed() < GRAIN || rest == 1 {
            job.run(done..points);
            return Ok(());
        }

        let size = job.chunk(rest, threads);
        let run = |k: usize| {
            let from = done + k * size;
            job.go(from..points.min(from + size));
        };
        let (count, time) = self.pool.run(rest.div_ceil(size), &run);
        job.learn(count * size, time.as_nanos() as f32);

        Ok(())
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

impl Drop for Cpu {
    fn drop(&mut self) {
        for (_, buffer) in lock(&self.buffers).all.drain() {
            // SAFETY: as in `free`.
            unsafe { dealloc(buffer.ptr.as_ptr(), buffer.layout) }
        }
    }
}

/// Checks what the code of a kernel relies on.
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
            ParamKind::Ptr { align, .. } => word != 0 && word.is_multiple_of(align.into()),

            ParamKind::Scalar {
                range: Some((min, max)),
            } if param.elem.is_int() => {
                let shift = 64 - param.elem.bits();
                (min..=max).contains(&((word as i64) << shift >> shift))
            }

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

/// Returns the number of points of a grid.
fn points(grid: [u32; 3]) -> Result<usize> {
    let count = (grid.iter()).try_fold(1usize, |n, &d| n.checked_mul(d as usize));

    match count {
        Some(count) if grid.iter().all(|&d| d <= i32::MAX as u32) => Ok(count),
        _ => Err(Error::new(format!("the grid {grid:?} is too large"))),
    }
}

/// One launch.
struct Job<'a> {
    kernel: &'a Kernel,
    grid: [u32; 3],
    args: &'a [u64],
}

impl Job<'_> {
    /// Returns the nanoseconds of a point in earlier launches, or 0.
    fn speed(&self) -> f32 {
        f32::from_bits(self.kernel.speed.load(Ordering::Relaxed))
    }

    /// Remembers how long some points took. Older launches count less and less.
    fn learn(&self, points: usize, time: f32) {
        if points == 0 {
            return;
        }

        let new = (time / points as f32).max(1e-6);
        let old = self.speed();
        let speed = if old == 0.0 { new } else { (old + new) / 2.0 };
        self.kernel.speed.store(speed.to_bits(), Ordering::Relaxed);
    }

    /// Returns the points of a chunk. There are several for each thread, as cores differ
    /// in speed, but none so small that taking it costs more than running it.
    fn chunk(&self, points: usize, threads: usize) -> usize {
        let least = (GRAIN / 4.0 / self.speed()) as usize;
        let size = points.div_ceil(threads * 8).max(least).max(1);

        // Whole vectors, and no line of the cache that two threads write.
        if size > 32 {
            size.next_multiple_of(64)
        } else {
            size
        }
    }

    /// Runs points on this thread and measures them.
    fn run(&self, points: Range<usize>) {
        let count = points.len();
        let start = Instant::now();
        self.go(points);
        self.learn(count, start.elapsed().as_nanos() as f32);
    }

    /// Runs points by their number, where `x` counts fastest.
    fn go(&self, points: Range<usize>) {
        let [w, h] = [0, 1].map(|k| self.grid[k] as usize);

        with_scratch(self.kernel.scratch, |scratch| {
            let mut at = points.start;
            while at < points.end {
                let x = at % w;
                let end = w.min(x + points.end - at);
                let (y, z) = (at / w % h, at / w / h);

                // SAFETY: the grid and the arguments are checked, and `scratch` has the
                // size that the kernel asks for. The rest is the contract of `launch`.
                unsafe {
                    (self.kernel.entry)(
                        self.args.as_ptr(),
                        &self.grid,
                        x as u32,
                        end as u32,
                        y as u32,
                        z as u32,
                        scratch,
                    );
                }
                at += end - x;
            }
        });
    }
}

/// A line of the cache.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line(#[expect(dead_code, reason = "only kernels use the bytes")] [u8; ALIGN]);

/// Calls `f` with memory of this thread that has at least `bytes` bytes.
fn with_scratch(bytes: usize, f: impl FnOnce(*mut u8)) {
    thread_local! {
        static LINES: RefCell<Vec<Line>> = const { RefCell::new(Vec::new()) };
    }

    LINES.with_borrow_mut(|lines| {
        let count = bytes.div_ceil(ALIGN);
        if lines.len() < count {
            lines.resize(count, Line([0; ALIGN]));
        }

        f(lines.as_mut_ptr().cast());
    });
}
