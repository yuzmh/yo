//! The memory of a device.
//!
//! Drivers permit few reservations, and each takes long, so that the [`Heap`]
//! reserves large blocks and divides them. A block is one buffer, whose address
//! kernels get. What is free in it is a sorted map of ranges, in which neighbors
//! join. Large buffers have a block for themselves.

use std::collections::BTreeMap;

use ash::vk;
use yo_device::{Error, Mem, Result};

use crate::gpu::{Gpu, failed};

/// The size of blocks that are divided.
const BLOCK: u64 = 64 << 20;

/// From this size on, a buffer has its own block.
const LARGE: u64 = 16 << 20;

/// The alignment that the contract of devices asks for.
const ALIGN: u64 = 64;

/// A buffer with its memory.
pub(crate) struct Block {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    addr: u64,
    size: u64,

    /// Where the host sees the memory, if it does.
    map: Option<*mut u8>,

    /// Free ranges: the start, and the size.
    free: BTreeMap<u64, u64>,
}

// SAFETY: The pointer leads to memory of the device that every thread may use. Whoever
// owns the block guards it.
unsafe impl Send for Block {}

impl Block {
    /// Reserves memory of a type.
    pub fn new(gpu: &Gpu, size: u64, kind: u32) -> Result<Self> {
        if size > gpu.max_allocation {
            return Err(Error::new(format!("vulkan: {size} bytes are too many")));
        }

        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        // SAFETY: The structure outlives the call.
        let buffer = unsafe { gpu.device.create_buffer(&info, None) }.map_err(failed("buffer"))?;

        let mut out = Self {
            buffer,
            memory: vk::DeviceMemory::null(),
            addr: 0,
            size,
            map: None,
            free: BTreeMap::from([(0, size)]),
        };

        if let Err(e) = out.back(gpu, kind) {
            out.destroy(gpu);
            return Err(e);
        }

        Ok(out)
    }

    /// Gives the buffer its memory and address.
    fn back(&mut self, gpu: &Gpu, kind: u32) -> Result<()> {
        // SAFETY: The buffer is valid.
        let needs = unsafe { gpu.device.get_buffer_memory_requirements(self.buffer) };

        if needs.memory_type_bits >> kind & 1 == 0 {
            return Err(Error::new("vulkan: buffers cannot use the chosen memory"));
        }

        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind)
            .push_next(&mut flags);
        // SAFETY: The structures outlive the call.
        self.memory =
            unsafe { gpu.device.allocate_memory(&info, None) }.map_err(failed("memory"))?;
        // SAFETY: The buffer has no memory yet, and this one is large enough.
        unsafe { gpu.device.bind_buffer_memory(self.buffer, self.memory, 0) }
            .map_err(failed("memory"))?;

        let info = vk::BufferDeviceAddressInfo::default().buffer(self.buffer);
        // SAFETY: The buffer was created for this use, and has memory.
        self.addr = unsafe { gpu.device.get_buffer_device_address(&info) };

        let flags = gpu.memory.memory_types[kind as usize].property_flags;
        if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            let (whole, none) = (vk::WHOLE_SIZE, vk::MemoryMapFlags::empty());
            // SAFETY: The memory is visible to the host, and not mapped yet.
            let map = unsafe { gpu.device.map_memory(self.memory, 0, whole, none) }
                .map_err(failed("memory"))?;
            self.map = Some(map.cast());
        }

        Ok(())
    }

    /// Returns the address of a place that the device sees.
    pub fn addr(&self, offset: u64) -> u64 {
        self.addr + offset
    }

    /// Returns whether the host sees the memory.
    pub fn is_mapped(&self) -> bool {
        self.map.is_some()
    }

    /// Copies bytes into mapped memory. The device must not use it now.
    pub fn put(&self, offset: u64, bytes: &[u8]) {
        let map = self.map.expect("the memory is mapped");
        assert!(offset + bytes.len() as u64 <= self.size, "out of the block");

        // SAFETY: The range lies in the block, which stays mapped as long as it lives.
        unsafe {
            (map.add(offset as usize)).copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
    }

    /// Copies bytes from mapped memory. The device must not write it now.
    pub fn get(&self, offset: u64, out: &mut [u8]) {
        let map = self.map.expect("the memory is mapped");
        assert!(offset + out.len() as u64 <= self.size, "out of the block");

        // SAFETY: The range lies in the block, which stays mapped as long as it lives.
        unsafe {
            (map.add(offset as usize)).copy_to_nonoverlapping(out.as_mut_ptr(), out.len());
        }
    }

    /// Takes the smallest free range that is large enough.
    fn take(&mut self, size: u64) -> Option<u64> {
        let (&start, &found) = (self.free.iter())
            .filter(|&(_, &n)| n >= size)
            .min_by_key(|&(_, &n)| n)?;

        self.free.remove(&start);

        if found > size {
            self.free.insert(start + size, found - size);
        }

        Some(start)
    }

    /// Gives a range back, and joins it with free neighbors.
    fn give(&mut self, mut start: u64, mut size: u64) {
        if let Some(next) = self.free.remove(&(start + size)) {
            size += next;
        }

        if let Some((&before, &n)) = self.free.range(..start).next_back()
            && before + n == start
        {
            self.free.remove(&before);
            (start, size) = (before, size + n);
        }

        self.free.insert(start, size);
    }

    fn is_empty(&self) -> bool {
        self.free.get(&0) == Some(&self.size)
    }

    pub fn destroy(&self, gpu: &Gpu) {
        // SAFETY: The caller knows that nothing uses the block any more. Freeing memory
        // also ends its mapping, and null handles are ignored.
        unsafe {
            gpu.device.destroy_buffer(self.buffer, None);
            gpu.device.free_memory(self.memory, None);
        }
    }
}

/// A buffer of a user.
#[derive(Clone, Copy)]
pub(crate) struct Live {
    pub mem: Mem,
    block: usize,
    offset: u64,
    size: u64,

    /// The last batch that uses the buffer.
    pub used: u64,
}

/// All memory that users reserve.
pub(crate) struct Heap {
    /// The type of memory.
    kind: u32,

    /// Whether the host reads this memory at full speed.
    pub readable: bool,

    blocks: Vec<Option<Block>>,

    /// Buffers by address.
    live: BTreeMap<u64, Live>,
    serial: u64,
}

impl Heap {
    /// Chooses the type of memory: fast for the device, and visible to the host if
    /// that holds for all of it.
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let types = gpu.memory.memory_types_as_slice();
        let heaps = gpu.memory.memory_heaps_as_slice();
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let visible =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let size = |t: &vk::MemoryType| heaps[t.heap_index as usize].size;

        let most = (types.iter())
            .filter(|t| t.property_flags.contains(local))
            .map(size)
            .max()
            .unwrap_or(0);
        // Without a resizable window, only a small part is visible.
        let shown = types
            .iter()
            .position(|t| t.property_flags.contains(local | visible) && size(t) >= most / 4 * 3);
        let kind = shown
            .or_else(|| {
                (types.iter()).position(|t| t.property_flags.contains(local) && size(t) == most)
            })
            .ok_or_else(|| Error::new("vulkan: the device has no memory"))?;

        let cached = vk::MemoryPropertyFlags::HOST_CACHED;

        Ok(Self {
            kind: kind as u32,
            readable: shown.is_some() && types[kind].property_flags.contains(cached),
            blocks: Vec::new(),
            live: BTreeMap::new(),
            serial: 0,
        })
    }

    pub fn alloc(&mut self, gpu: &Gpu, bytes: usize) -> Result<Mem> {
        let size = (bytes.max(1) as u64)
            .checked_next_multiple_of(ALIGN)
            .ok_or_else(|| Error::new("vulkan: too many bytes"))?;

        let (block, offset) = self.range(gpu, size)?;
        let addr = self.block(block).addr(offset);
        self.serial += 1;

        let mem = Mem {
            addr,
            bytes,
            key: self.serial,
        };

        let live = Live {
            mem,
            block,
            offset,
            size,
            used: 0,
        };

        self.live.insert(addr, live);

        Ok(mem)
    }

    fn range(&mut self, gpu: &Gpu, size: u64) -> Result<(usize, u64)> {
        if size < LARGE {
            for (k, block) in self.blocks.iter_mut().enumerate() {
                let Some(block) = block.as_mut().filter(|b| b.size == BLOCK) else {
                    continue;
                };

                if let Some(offset) = block.take(size) {
                    return Ok((k, offset));
                }
            }
        }

        let whole = if size < LARGE { BLOCK } else { size };
        let mut block = Block::new(gpu, whole, self.kind)?;
        let offset = block.take(size).expect("a new block is free");

        let at = self.blocks.iter().position(Option::is_none);
        let at = at.unwrap_or_else(|| {
            self.blocks.push(None);
            self.blocks.len() - 1
        });

        self.blocks[at] = Some(block);

        Ok((at, offset))
    }

    fn block(&self, at: usize) -> &Block {
        self.blocks[at].as_ref().expect("buffers have a block")
    }

    /// Returns the buffer that an address leads into.
    pub fn at(&mut self, addr: u64) -> Option<&mut Live> {
        let (_, live) = self.live.range_mut(..=addr).next_back()?;

        (addr < live.mem.addr + live.size).then_some(live)
    }

    /// Returns a buffer, unless it was freed.
    pub fn find(&mut self, mem: Mem) -> Result<&mut Live> {
        (self.live.get_mut(&mem.addr))
            .filter(|live| live.mem == mem)
            .ok_or_else(|| Error::new("vulkan: the memory was freed, or is of another device"))
    }

    /// Returns where a buffer lies: the block, and the offset in it.
    pub fn place(&self, live: &Live) -> (&Block, u64) {
        (self.block(live.block), live.offset)
    }

    /// Forgets a buffer. Its memory stays reserved until [`give`](Self::give).
    pub fn forget(&mut self, mem: Mem) -> Option<Live> {
        self.find(mem).ok()?;

        self.live.remove(&mem.addr)
    }

    /// Makes the memory of a forgotten buffer free for others.
    pub fn give(&mut self, gpu: &Gpu, live: &Live) {
        let block = self.blocks[live.block].as_mut().expect("it has a block");
        block.give(live.offset, live.size);

        if !block.is_empty() {
            return;
        }

        // One empty block stays, as the next buffer likely needs it again.
        let spare = (self.blocks.iter().enumerate())
            .any(|(k, b)| k != live.block && b.as_ref().is_some_and(|b| b.is_empty()));
        let block = self.block(live.block);

        if spare || block.size != BLOCK {
            block.destroy(gpu);
            self.blocks[live.block] = None;
        }
    }

    pub fn destroy(&self, gpu: &Gpu) {
        for block in self.blocks.iter().flatten() {
            block.destroy(gpu);
        }
    }
}
