//! The memory of a card.
//!
//! The driver takes long to reserve memory, and waits for the card to give it back. So the
//! [`Heap`] divides blocks that it keeps. What is free in them is a sorted map of ranges, in
//! which neighbors join, and a second one by size finds the smallest that is large enough.
//!
//! Freed memory can be used again at once: the card runs everything in order, so what still
//! uses the old array comes before what uses the new one.
//!
//! This part only counts. The card reserves the blocks.

use std::collections::{BTreeMap, BTreeSet};

use yo_device::{Error, Mem, Result};

/// The alignment of arrays, which is that of the widest access of a card.
const ALIGN: u64 = 256;

/// The size of the blocks that small arrays share.
const BLOCK: u64 = 64 << 20;

/// From this size on, arrays have blocks apart from the small ones, which would leave
/// gaps in them.
const LARGE: u64 = 16 << 20;

/// The driver reserves pages of this size.
const PAGE: u64 = 2 << 20;

/// All arrays and blocks, by their addresses.
#[derive(Default)]
pub(crate) struct Heap {
    blocks: BTreeMap<u64, Block>,

    /// The free ranges for small and for large arrays.
    free: [Free; 2],

    live: BTreeMap<u64, Live>,

    /// The last key.
    last: u64,
}

struct Block {
    size: u64,
    large: bool,
}

/// An array.
struct Live {
    mem: Mem,

    /// The bytes that it takes.
    size: u64,
    large: bool,
}

/// Free ranges: the size of each start, and the same by size.
#[derive(Default)]
struct Free {
    starts: BTreeMap<u64, u64>,
    sizes: BTreeSet<(u64, u64)>,
}

impl Free {
    fn insert(&mut self, start: u64, size: u64) {
        self.starts.insert(start, size);
        self.sizes.insert((size, start));
    }

    fn remove(&mut self, start: u64) -> Option<u64> {
        let size = self.starts.remove(&start)?;
        self.sizes.remove(&(size, start));

        Some(size)
    }

    /// Takes the start of the smallest range that is large enough.
    fn take(&mut self, size: u64) -> Option<u64> {
        let &(found, start) = self.sizes.range((size, 0)..).next()?;
        self.remove(start);

        if found > size {
            self.insert(start + size, found - size);
        }

        Some(start)
    }
}

/// Returns the bytes that an array takes.
fn room(bytes: usize) -> Option<u64> {
    (bytes.max(1) as u64).checked_next_multiple_of(ALIGN)
}

impl Heap {
    /// Returns memory from the blocks, if there is enough in one piece.
    pub fn alloc(&mut self, bytes: usize) -> Option<Mem> {
        let size = room(bytes)?;
        let large = size >= LARGE;
        let addr = self.free[usize::from(large)].take(size)?;

        self.last += 1;
        let mem = Mem {
            addr,
            bytes,
            key: self.last,
        };
        self.live.insert(addr, Live { mem, size, large });

        Some(mem)
    }

    /// Returns the sizes of blocks that make room for an array, from the best to the least.
    pub fn wants(bytes: usize) -> Option<[u64; 2]> {
        let size = room(bytes)?;
        let least = size.checked_next_multiple_of(PAGE)?;

        Some(if size < LARGE {
            [BLOCK, least]
        } else {
            [least, least]
        })
    }

    /// Adds a block that was reserved for an array of `bytes` bytes.
    pub fn add(&mut self, addr: u64, size: u64, bytes: usize) {
        let large = room(bytes).is_some_and(|n| n >= LARGE);

        self.blocks.insert(addr, Block { size, large });
        self.free[usize::from(large)].insert(addr, size);
    }

    /// Makes the memory of an array free. Nothing happens if it is already.
    pub fn free(&mut self, mem: Mem) {
        if self.find(mem).is_err() {
            return;
        }
        let Some(live) = self.live.remove(&mem.addr) else {
            return;
        };

        let free = &mut self.free[usize::from(live.large)];
        let (mut start, mut size) = (mem.addr, live.size);
        let end = start + size;

        // Blocks may follow each other, but are given back one by one.
        if !self.blocks.contains_key(&end)
            && let Some(next) = free.remove(end)
        {
            size += next;
        }

        if !self.blocks.contains_key(&start)
            && let Some((&before, &n)) = free.starts.range(..start).next_back()
            && before + n == start
        {
            free.remove(before);
            (start, size) = (before, size + n);
        }

        free.insert(start, size);
    }

    fn find(&self, mem: Mem) -> Result<&Live> {
        (self.live.get(&mem.addr))
            .filter(|live| live.mem == mem)
            .ok_or_else(|| Error::new("rocm: the memory was freed, or is of another device"))
    }

    /// Returns the address of a part of an array.
    pub fn at(&self, mem: Mem, offset: usize, len: usize) -> Result<u64> {
        self.find(mem)?;

        if offset.checked_add(len).is_none_or(|end| end > mem.bytes) {
            return Err(Error::new(format!(
                "rocm: {len} bytes at {offset} are outside of an array of {} bytes",
                mem.bytes
            )));
        }

        Ok(mem.addr + offset as u64)
    }

    /// Returns whether an address leads into an array, or right behind it, where the parts
    /// without elements are.
    pub fn has(&self, addr: u64) -> bool {
        (self.live.range(..=addr).next_back())
            .is_some_and(|(start, live)| addr - start <= live.mem.bytes as u64)
    }

    /// Returns the bytes that arrays take.
    pub fn used(&self) -> u64 {
        self.live.values().map(|live| live.size).sum()
    }

    /// Forgets the blocks without arrays, and returns their addresses.
    pub fn release(&mut self) -> Vec<u64> {
        let free = &mut self.free;

        (self.blocks)
            .extract_if(.., |&addr, block| {
                let free = &mut free[usize::from(block.large)];
                let empty = free.starts.get(&addr) == Some(&block.size);

                if empty {
                    free.remove(addr);
                }

                empty
            })
            .map(|(addr, _)| addr)
            .collect()
    }

    /// Returns the addresses of all blocks.
    pub fn blocks(&self) -> impl Iterator<Item = u64> {
        self.blocks.keys().copied()
    }
}
