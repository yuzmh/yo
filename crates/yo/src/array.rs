//! Memory of a device, with a type.

use std::sync::{
    Arc, Mutex, MutexGuard, PoisonError, Weak,
    atomic::{AtomicBool, Ordering},
};

use yo_device::{Device, Error, Kind, Mem, Result};
use yo_yl::Scalar;

use crate::{Tensor, tensor::Node};

/// The bytes that elements of less than a byte start at a multiple of, since devices
/// read them through words.
const WORD: usize = 4;

/// The most bytes that go through the host at once.
pub(crate) const CHUNK: usize = 1 << 22;

/// Memory that goes back to its device with its last user.
struct Memory {
    device: Arc<dyn Device>,
    mem: Mem,

    /// The pending tensors that read the memory.
    readers: Mutex<Readers>,

    /// Whether the host can write the memory without the device.
    exposed: AtomicBool,
}

/// Pending tensors, among which some may be computed or gone.
#[derive(Default)]
struct Readers {
    all: Vec<Weak<Node>>,

    /// The number of them that is worth a search for those that are gone.
    many: usize,
}

impl Drop for Memory {
    fn drop(&mut self) {
        self.device.free(self.mem);
    }
}

/// Elements that follow each other in the memory of a device.
///
/// Clones and slices share the memory, which lives as long as one of them.
#[derive(Clone)]
pub struct Array {
    memory: Arc<Memory>,
    /// The distance to the start of the memory in bytes.
    offset: usize,
    elem: Scalar,
    len: usize,
}

impl Array {
    pub(crate) fn new(device: Arc<dyn Device>, elem: Scalar, len: usize) -> Result<Self> {
        let bits = elem.bits() as usize;
        let bytes = (len.checked_mul(bits))
            .map(|n| n.div_ceil(8).next_multiple_of(WORD).max(WORD))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| Error::new(format!("{len} x {elem} is too large")))?;

        let mem = device.alloc(bytes)?;

        Ok(Self {
            memory: Arc::new(Memory {
                device,
                mem,
                readers: Mutex::default(),
                exposed: AtomicBool::new(false),
            }),
            offset: 0,
            elem,
            len,
        })
    }

    /// Returns the type of the elements.
    pub fn elem(&self) -> Scalar {
        self.elem
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns whether there are no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the size in bytes. Bits that no element uses fill the last byte.
    pub fn bytes(&self) -> usize {
        (self.len * self.elem.bits() as usize).div_ceil(8)
    }

    /// Returns the address that kernels see.
    pub fn addr(&self) -> u64 {
        self.memory.mem.addr + self.offset as u64
    }

    /// Returns `len` elements from `start` on, in the same memory.
    ///
    /// Elements of less than a byte have to start at a multiple of 32 bits.
    pub fn slice(&self, start: usize, len: usize) -> Result<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(Error::new(format!(
                "{len} elements from {start} on are not within {}",
                self.len
            )));
        }

        let bits = self.elem.bits() as usize;
        if bits < 8 && !(start * bits).is_multiple_of(8 * WORD) {
            return Err(Error::new(format!(
                "a slice of {} starts at a multiple of {} elements, not at {start}",
                self.elem,
                8 * WORD / bits
            )));
        }

        Ok(Self {
            offset: self.offset + start * bits / 8,
            len,
            ..self.clone()
        })
    }

    /// Returns whether both have a byte in common.
    pub fn overlaps(&self, other: &Self) -> bool {
        let start = self.addr().max(other.addr());
        let end = |x: &Self| x.addr() + x.bytes() as u64;

        Arc::ptr_eq(&self.memory, &other.memory) && start < end(self).min(end(other))
    }

    /// Copies all elements to `out`, after all launches so far.
    pub fn read(&self, out: &mut [u8]) -> Result<()> {
        self.expect(out.len())?;

        self.memory.device.read(self.memory.mem, self.offset, out)
    }

    /// Copies all elements from `from`.
    pub fn write(&self, from: &[u8]) -> Result<()> {
        self.expect(from.len())?;
        self.flush()?;

        self.memory.device.write(self.memory.mem, self.offset, from)
    }

    /// Gives every element the value with the given bits.
    pub fn fill(&self, bits: u64) -> Result<()> {
        self.flush()?;

        // A word holds a whole number of elements of every type.
        let width = self.elem.bits() as usize;
        let bits = bits & self.elem.mask();
        let word = (0..64 / width).fold(0, |out, k| out | bits << (k * width));

        let total = self.bytes();
        let pattern = word.to_le_bytes().repeat(total.min(CHUNK).div_ceil(8));

        for at in (0..total).step_by(CHUNK) {
            let part = &pattern[..CHUNK.min(total - at)];
            (self.memory.device).write(self.memory.mem, self.offset + at, part)?;
        }

        Ok(())
    }

    /// Computes the pending tensors that read the memory, since it is about to change.
    pub(crate) fn flush(&self) -> Result<()> {
        let nodes = self.readers();

        for (k, node) in nodes.iter().enumerate() {
            if let Err(e) = Tensor(node.clone()).eval() {
                self.watch(nodes[k..].iter().map(Arc::downgrade));
                return Err(e);
            }
        }

        Ok(())
    }

    /// Takes the tensors that [`watch`](Self::watch) added and that still exist.
    pub(crate) fn readers(&self) -> Vec<Arc<Node>> {
        let list = std::mem::take(&mut self.lock().all);

        list.iter().filter_map(Weak::upgrade).collect()
    }

    /// Remembers pending tensors that read the memory.
    pub(crate) fn watch(&self, nodes: impl IntoIterator<Item = Weak<Node>>) {
        let mut readers = self.lock();
        readers.all.extend(nodes);

        if readers.all.len() > readers.many {
            readers.all.retain(|node| node.strong_count() > 0);
            readers.many = 2 * readers.all.len() + 8;
        }
    }

    fn lock(&self) -> MutexGuard<'_, Readers> {
        (self.memory.readers.lock()).unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns the address of the elements for the host, if the device is a CPU that
    /// shares its memory. From then on, the host may write the memory at any time.
    pub fn expose(&self) -> Result<Option<*mut u8>> {
        let Some(ptr) = self.host() else {
            return Ok(None);
        };
        self.memory.exposed.store(true, Ordering::Release);
        self.flush()?;

        Ok(Some(ptr))
    }

    /// Returns the address of the elements for the host to read them, if the device is
    /// a CPU that shares its memory. Kernels may change them while the host reads.
    pub fn host(&self) -> Option<*mut u8> {
        let caps = self.memory.device.caps();

        // The addresses of the interpreter lead nowhere.
        (caps.kind == Kind::Cpu && caps.tag != crate::sim::TAG)
            .then(|| std::ptr::with_exposed_provenance_mut(self.addr() as usize))
    }

    /// Returns whether [`expose`](Self::expose) gave the address to the host.
    pub fn is_exposed(&self) -> bool {
        self.memory.exposed.load(Ordering::Acquire)
    }

    /// Returns whether another array uses the same memory.
    pub(crate) fn is_shared(&self) -> bool {
        Arc::strong_count(&self.memory) > 1
    }

    /// Returns whether both use the same memory, wherever their elements are.
    pub(crate) fn is_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.memory, &other.memory)
    }

    /// Returns whether the memory belongs to a device.
    pub(crate) fn is_on(&self, device: &Arc<dyn Device>) -> bool {
        std::ptr::addr_eq(Arc::as_ptr(&self.memory.device), Arc::as_ptr(device))
    }

    fn expect(&self, bytes: usize) -> Result<()> {
        if bytes != self.bytes() {
            return Err(Error::new(format!(
                "the array has {} bytes, not {bytes}",
                self.bytes()
            )));
        }

        Ok(())
    }
}
