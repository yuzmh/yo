//! Work for a device, recorded in batches.
//!
//! Launches and copies go into the command buffer of the open batch. It is submitted
//! when the device has nothing else to do, when it is full, or when somebody waits.
//! A timeline semaphore counts the batches that ended, which tells when command
//! buffers, freed memory and the [`Ring`] can be used again.
//!
//! Commands of one queue overlap unless a barrier separates them. The queue notes how
//! each buffer was used since the last barrier, and adds one only if a command needs
//! what an earlier one wrote, or writes what it needs.

use std::{collections::VecDeque, sync::Arc};

use ash::vk;
use rustc_hash::FxHashMap;
use yo_device::{Error, Mem, Result};

use crate::{
    code::Program,
    emit::PART_BITS,
    gpu::{Gpu, failed},
    heap::{Block, Heap, Live},
};

/// Launches of a batch after which it is submitted. The benchmark `launch` compares
/// sizes: beyond this one, fewer submissions save nothing.
const BATCH: u32 = 64;

/// Bytes of the ring.
const RING: u64 = 32 << 20;

/// The most bytes that one copy takes from the ring, so that the next can be prepared
/// while the device works on it.
const CHUNK: u64 = RING / 4;

/// Memory of the host that both sides see. Uploads, downloads and long lists of
/// arguments pass through it, in order.
struct Ring {
    block: Block,

    /// The place after the newest reservation, and that of the oldest one that may
    /// still be in use. Both only grow, and count modulo the size.
    head: u64,
    tail: u64,

    /// Where the reservations of each batch end.
    ends: VecDeque<(u64, u64)>,
}

/// Work that is submitted together.
struct Batch {
    commands: vk::CommandBuffer,
    launches: u32,

    /// Kernels must not disappear while they run.
    programs: Vec<Arc<Program>>,

    /// The pipeline of the last launch.
    bound: vk::Pipeline,
}

/// How a command uses a buffer.
#[derive(Clone, Copy)]
pub(crate) struct Use {
    pub mem: Mem,
    pub reads: bool,
    pub writes: bool,
}

/// A kernel with everything that its launch needs.
pub(crate) struct Launch<'a> {
    pub program: &'a Arc<Program>,
    pub pipeline: vk::Pipeline,

    /// The workgroups of the whole grid, and how many a dispatch may have.
    pub groups: [u32; 3],
    pub most: [u32; 3],

    /// The push constants. The fourth word is the number of the dispatch.
    pub words: Vec<u32>,
    pub uses: Vec<Use>,
}

pub(crate) struct Queue {
    gpu: Arc<Gpu>,
    pub heap: Heap,
    ring: Ring,
    pool: vk::CommandPool,
    timeline: vk::Semaphore,

    /// Two queries for times, once somebody asked for one.
    clock: vk::QueryPool,

    /// The number of the open batch, and that of the last one that is known to have
    /// ended. Batches count from 1.
    now: u64,
    done: u64,
    open: Option<Batch>,
    sent: VecDeque<(u64, Batch)>,
    idle: Vec<vk::CommandBuffer>,

    /// Freed buffers, with the last batch that uses them.
    freed: Vec<Live>,

    /// Buffers that commands read or wrote since the last barrier, by address.
    touched: FxHashMap<u64, (bool, bool)>,

    /// An error after which the device does nothing any more.
    lost: Option<Error>,
}

// SAFETY: The handles may move between threads, and the owner guards their use.
unsafe impl Send for Queue {}

impl Queue {
    pub fn new(gpu: Arc<Gpu>) -> Result<Self> {
        let heap = Heap::new(&gpu)?;
        let block = Block::new(&gpu, RING, host_memory(&gpu)?)?;

        let mut out = Self {
            heap,
            ring: Ring {
                block,
                head: 0,
                tail: 0,
                ends: VecDeque::new(),
            },
            pool: vk::CommandPool::null(),
            timeline: vk::Semaphore::null(),
            clock: vk::QueryPool::null(),
            now: 1,
            done: 0,
            open: None,
            sent: VecDeque::new(),
            idle: Vec::new(),
            freed: Vec::new(),
            touched: FxHashMap::default(),
            lost: None,
            gpu,
        };

        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(out.gpu.family);
        // SAFETY: The structure outlives the call.
        out.pool = unsafe { out.gpu.device.create_command_pool(&info, None) }
            .map_err(failed("command pool"))?;

        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: The structures outlive the call.
        out.timeline =
            unsafe { out.gpu.device.create_semaphore(&info, None) }.map_err(failed("semaphore"))?;

        Ok(out)
    }

    /// Returns the error that stopped the device, if there is one.
    pub fn check(&self) -> Result<()> {
        self.lost.clone().map_or(Ok(()), Err)
    }

    fn fail(&mut self, what: &str, e: vk::Result) -> Error {
        let error = failed(what)(e);
        if e == vk::Result::ERROR_DEVICE_LOST {
            self.lost = Some(error.clone());
        }

        error
    }

    /// Returns the open batch, and starts one if there is none.
    fn batch(&mut self) -> Result<&mut Batch> {
        if self.open.is_none() {
            let commands = self.commands()?;
            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: The command buffer is not in use, and beginning resets it.
            unsafe { self.gpu.device.begin_command_buffer(commands, &info) }
                .map_err(|e| self.fail("record", e))?;
            self.open = Some(Batch {
                commands,
                launches: 0,
                programs: Vec::new(),
                bound: vk::Pipeline::null(),
            });
        }

        Ok(self.open.as_mut().expect("it was just opened"))
    }

    fn commands(&mut self) -> Result<vk::CommandBuffer> {
        if let Some(commands) = self.idle.pop() {
            return Ok(commands);
        }

        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .command_buffer_count(1);
        // SAFETY: The pool belongs to the device.
        let new = unsafe { self.gpu.device.allocate_command_buffers(&info) };

        new.map(|b| b[0])
            .map_err(|e| self.fail("command buffer", e))
    }

    /// Submits the open batch.
    pub fn submit(&mut self) -> Result<()> {
        let Some(batch) = self.open.take() else {
            return Ok(());
        };

        let device = &self.gpu.device;
        let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(batch.commands)];
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.timeline)
            .value(self.now)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let info = [vk::SubmitInfo2::default()
            .command_buffer_infos(&buffers)
            .signal_semaphore_infos(&signals)];

        // SAFETY: The commands were recorded for this queue, which the caller guards. The
        // batch keeps what they use alive until the semaphore says that they ended.
        let sent = unsafe {
            (device.end_command_buffer(batch.commands))
                .and_then(|()| device.queue_submit2(self.gpu.queue, &info, vk::Fence::null()))
        };

        if let Err(e) = sent {
            // Later work relies on this batch, so nothing can go on.
            let error = self.fail("submit", e);
            self.lost = Some(error.clone());

            return Err(error);
        }

        self.ring.ends.push_back((self.now, self.ring.head));
        self.sent.push_back((self.now, batch));
        self.now += 1;

        Ok(())
    }

    /// Reuses what ended batches held.
    fn collect(&mut self) -> Result<()> {
        if self.sent.is_empty() {
            return Ok(());
        }

        // SAFETY: The semaphore belongs to the device.
        let value = unsafe { self.gpu.device.get_semaphore_counter_value(self.timeline) };
        let value = value.map_err(|e| self.fail("wait", e))?;
        self.release(value);

        Ok(())
    }

    fn release(&mut self, done: u64) {
        self.done = self.done.max(done);

        while self.sent.front().is_some_and(|b| b.0 <= done) {
            let (_, batch) = self.sent.pop_front().expect("there is one");
            self.idle.push(batch.commands);
        }

        while self.ring.ends.front().is_some_and(|e| e.0 <= done) {
            (_, self.ring.tail) = self.ring.ends.pop_front().expect("there is one");
        }

        let gpu = &self.gpu;
        let heap = &mut self.heap;
        self.freed.retain(|live| {
            let waits = live.used > done;
            if !waits {
                heap.give(gpu, live);
            }

            waits
        });
    }

    /// Waits for a batch that was submitted.
    fn wait(&mut self, value: u64) -> Result<()> {
        if value <= self.done {
            return Ok(());
        }

        let (semaphores, values) = ([self.timeline], [value]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: The semaphore belongs to the device, and a submitted batch sets it.
        unsafe { self.gpu.device.wait_semaphores(&info, u64::MAX) }
            .map_err(|e| self.fail("wait", e))?;
        self.release(value);

        Ok(())
    }

    /// Submits everything, and waits for it.
    pub fn sync(&mut self) -> Result<()> {
        self.submit()?;

        self.wait(self.now - 1)
    }

    /// Reserves a buffer.
    pub fn alloc(&mut self, bytes: usize) -> Result<Mem> {
        self.check()?;

        match self.heap.alloc(&self.gpu, bytes) {
            // Freed buffers may hold the memory until their launches end.
            Err(_) if !self.freed.is_empty() => {
                self.sync()?;
                self.heap.alloc(&self.gpu, bytes)
            }

            out => out,
        }
    }

    /// Frees a buffer as soon as no batch uses it any more.
    pub fn free(&mut self, mem: Mem) {
        let Some(live) = self.heap.forget(mem) else {
            return;
        };

        if live.used <= self.done {
            self.heap.give(&self.gpu, &live);
        } else {
            self.freed.push(live);
        }
    }

    /// Notes how the next command uses buffers, and separates it from earlier ones if
    /// they depend on each other.
    fn touch(&mut self, uses: &[Use]) -> Result<()> {
        let now = self.now;
        let conflict = uses.iter().any(|u| {
            (self.touched.get(&u.mem.addr)).is_some_and(|&(_, written)| written || u.writes)
        });

        if conflict {
            let stages =
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER;
            let access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
            let barriers = [vk::MemoryBarrier2::default()
                .src_stage_mask(stages)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(stages)
                .dst_access_mask(access)];
            self.barrier(&barriers)?;
            self.touched.clear();
        }

        for u in uses {
            let state = self.touched.entry(u.mem.addr).or_default();
            state.0 |= u.reads;
            state.1 |= u.writes;
            self.heap.find(u.mem)?.used = now;
        }

        Ok(())
    }

    fn barrier(&mut self, barriers: &[vk::MemoryBarrier2<'_>]) -> Result<()> {
        let commands = self.batch()?.commands;
        let info = vk::DependencyInfo::default().memory_barriers(barriers);
        // SAFETY: The command buffer is recording.
        unsafe { self.gpu.device.cmd_pipeline_barrier2(commands, &info) };

        Ok(())
    }

    /// Reserves a part of the ring for the open batch.
    fn reserve(&mut self, bytes: u64) -> Result<u64> {
        assert!(bytes <= CHUNK, "too much for the ring");
        // Every use of it has at most this alignment.
        let bytes = bytes.next_multiple_of(64);
        let mut start = self.ring.head;

        if start % RING + bytes > RING {
            start = start.next_multiple_of(RING);
        }

        let end = start + bytes;
        if end - self.ring.tail > RING {
            self.collect()?;
        }

        while end - self.ring.tail > RING {
            if self.ring.ends.is_empty() {
                self.submit()?;
            }

            let oldest = self.ring.ends.front().expect("something fills the ring").0;
            self.wait(oldest)?;
        }

        self.ring.head = end;

        Ok(start % RING)
    }

    /// Copies bytes to a buffer.
    pub fn write(&mut self, mem: Mem, offset: usize, bytes: &[u8]) -> Result<()> {
        let live = *self.heap.find(mem)?;
        let (block, start) = self.heap.place(&live);
        let (buffer, start) = (block.buffer, start + offset as u64);

        if block.is_mapped() {
            self.collect()?;

            if live.used <= self.done {
                self.heap.place(&live).0.put(start, bytes);
                return Ok(());
            }
        }

        for (k, part) in bytes.chunks(CHUNK as usize).enumerate() {
            if k > 0 {
                self.submit()?;
            }

            let from = self.reserve(part.len() as u64)?;
            self.ring.block.put(from, part);

            let to = start + k as u64 * CHUNK;
            let using = Use {
                mem,
                reads: false,
                writes: true,
            };
            self.touch(&[using])?;
            let staging = self.ring.block.buffer;
            self.copy(staging, from, buffer, to, part.len() as u64)?;
        }

        Ok(())
    }

    /// Copies bytes from a buffer, after everything before.
    pub fn read(&mut self, mem: Mem, offset: usize, out: &mut [u8]) -> Result<()> {
        let live = *self.heap.find(mem)?;
        let (block, start) = self.heap.place(&live);
        let (buffer, start) = (block.buffer, start + offset as u64);

        if self.heap.readable {
            self.sync()?;
            self.heap.place(&live).0.get(start, out);

            return Ok(());
        }

        // One part is copied to the caller while the device copies the next.
        let mut parts = out.chunks_mut(CHUNK as usize).enumerate();
        let mut waiting = VecDeque::new();

        loop {
            let next = parts.next();
            let more = next.is_some();

            if let Some((k, part)) = next {
                let to = self.fetch(mem, buffer, start + k as u64 * CHUNK, part.len() as u64)?;
                waiting.push_back((self.now - 1, to, part));
            }

            if waiting.len() == 2 || !more {
                let Some((batch, from, part)) = waiting.pop_front() else {
                    return Ok(());
                };

                self.wait(batch)?;
                self.ring.block.get(from, part);
            }
        }
    }

    /// Submits a copy from a buffer to the ring, and returns the place there.
    fn fetch(&mut self, mem: Mem, buffer: vk::Buffer, from: u64, bytes: u64) -> Result<u64> {
        let to = self.reserve(bytes)?;
        let using = Use {
            mem,
            reads: true,
            writes: false,
        };
        self.touch(&[using])?;
        self.copy(buffer, from, self.ring.block.buffer, to, bytes)?;

        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        self.barrier(&barriers)?;
        self.submit()?;

        Ok(to)
    }

    fn copy(
        &mut self,
        from: vk::Buffer,
        from_offset: u64,
        to: vk::Buffer,
        to_offset: u64,
        bytes: u64,
    ) -> Result<()> {
        let commands = self.batch()?.commands;
        let regions = [vk::BufferCopy {
            src_offset: from_offset,
            dst_offset: to_offset,
            size: bytes,
        }];
        // SAFETY: Both ranges lie within their buffers, which live until the batch ends,
        // and the command buffer is recording.
        unsafe { (self.gpu.device).cmd_copy_buffer(commands, from, to, &regions) };

        Ok(())
    }

    /// Records a kernel, and submits it unless the device is busy.
    pub fn launch(&mut self, launch: &mut Launch<'_>) -> Result<()> {
        self.record(launch)?;
        let full = self.batch()?.launches >= BATCH;

        if !full {
            self.collect()?;
        }

        if full || self.sent.is_empty() {
            self.submit()?;
        }

        Ok(())
    }

    /// Records a kernel. Several dispatches cover a grid that is too large for one.
    fn record(&mut self, launch: &mut Launch<'_>) -> Result<()> {
        self.touch(&launch.uses)?;
        let device = self.gpu.device.clone();
        let batch = self.batch()?;
        let commands = batch.commands;

        if batch.bound != launch.pipeline {
            let point = vk::PipelineBindPoint::COMPUTE;
            // SAFETY: The pipeline lives as long as the program, which the batch holds.
            unsafe { device.cmd_bind_pipeline(commands, point, launch.pipeline) };
            batch.bound = launch.pipeline;
            batch.programs.push(launch.program.clone());
        }

        let (groups, most) = (launch.groups, launch.most);
        let [x, y, z] = [0, 1, 2].map(|k| groups[k].div_ceil(most[k]));

        for (k, j, i) in (0..z)
            .flat_map(|k| (0..y).map(move |j| (k, j)))
            .flat_map(|(k, j)| (0..x).map(move |i| (k, j, i)))
        {
            let part = [i, j, k];
            let size = [0, 1, 2].map(|d| (groups[d] - part[d] * most[d]).min(most[d]));
            launch.words[3] = i | j << PART_BITS[0] | k << (PART_BITS[0] + PART_BITS[1]);

            let words = &launch.words[..];
            let stage = vk::ShaderStageFlags::COMPUTE;
            let layout = launch.program.layout;

            // SAFETY: The layout lives as long as the program. The words fit its range, and
            // no part exceeds the limits.
            unsafe {
                let bytes = std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words));
                device.cmd_push_constants(commands, layout, stage, 0, bytes);
                device.cmd_dispatch(commands, size[0], size[1], size[2]);
            }
        }

        batch.launches += 1;

        Ok(())
    }

    /// Runs a kernel several times in a row, and returns the seconds that the device
    /// needed for all of them.
    pub fn time(&mut self, launch: &mut Launch<'_>, runs: u32) -> Result<f64> {
        if self.gpu.tick == 0.0 {
            return Err(Error::new("vulkan: the queue has no clock"));
        }

        self.sync()?;

        if self.clock == vk::QueryPool::null() {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2);
            // SAFETY: The structure outlives the call.
            self.clock = unsafe { self.gpu.device.create_query_pool(&info, None) }
                .map_err(|e| self.fail("clock", e))?;
        }

        let device = self.gpu.device.clone();
        let clock = self.clock;
        let stage = vk::PipelineStageFlags2::ALL_COMMANDS;

        let commands = self.batch()?.commands;
        // SAFETY: The command buffer is recording, and earlier batches ended.
        unsafe {
            device.cmd_reset_query_pool(commands, clock, 0, 2);
            device.cmd_write_timestamp2(commands, stage, clock, 0);
        }

        for _ in 0..runs {
            self.record(launch)?;

            if self.batch()?.launches >= BATCH {
                self.submit()?;
            }
        }

        let commands = self.batch()?.commands;
        // SAFETY: As above.
        unsafe { device.cmd_write_timestamp2(commands, stage, clock, 1) };
        self.sync()?;

        let mut ticks = [0_u64; 2];
        let flags = vk::QueryResultFlags::TYPE_64;
        // SAFETY: The batches with both queries ended.
        unsafe { device.get_query_pool_results(clock, 0, &mut ticks, flags) }
            .map_err(|e| self.fail("clock", e))?;

        let ticks = ticks[1].wrapping_sub(ticks[0]) as f64;

        Ok(ticks * f64::from(self.gpu.tick) * 1e-9)
    }

    /// Writes arguments that do not fit into push constants to the ring, and returns
    /// their address.
    pub fn spill(&mut self, args: &[u64]) -> Result<u64> {
        let bytes: Vec<u8> = args.iter().flat_map(|a| a.to_le_bytes()).collect();
        if bytes.len() as u64 > CHUNK {
            return Err(Error::new("vulkan: too many arguments"));
        }

        let at = self.reserve(bytes.len() as u64)?;
        self.ring.block.put(at, &bytes);

        Ok(self.ring.block.addr(at))
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // After an error the driver knows best what still runs.
        if self.sync().is_err() {
            // SAFETY: The device is valid, and no other thread uses its queue.
            let _ = unsafe { self.gpu.device.device_wait_idle() };
        }

        let device = &self.gpu.device;
        // SAFETY: Nothing runs any more. Null handles are ignored.
        unsafe {
            device.destroy_query_pool(self.clock, None);
            device.destroy_semaphore(self.timeline, None);
            device.destroy_command_pool(self.pool, None);
        }

        self.ring.block.destroy(&self.gpu);
        self.heap.destroy(&self.gpu);
    }
}

/// Returns the type of memory for the ring: memory of the host, cached if possible, as
/// it is also read.
fn host_memory(gpu: &Gpu) -> Result<u32> {
    use vk::MemoryPropertyFlags as Flag;

    let types = gpu.memory.memory_types_as_slice();
    let find = |want: Flag, not: Flag| {
        (types.iter())
            .position(|t| t.property_flags.contains(want) && !t.property_flags.intersects(not))
    };
    let visible = Flag::HOST_VISIBLE | Flag::HOST_COHERENT;
    let special = Flag::DEVICE_COHERENT_AMD | Flag::PROTECTED;

    find(visible | Flag::HOST_CACHED, special)
        .or_else(|| find(visible, special))
        .map(|k| k as u32)
        .ok_or_else(|| Error::new("vulkan: the host cannot share memory"))
}
