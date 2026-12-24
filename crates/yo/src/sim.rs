//! The reference device, which interprets kernels.
//!
//! It is slow, but follows the semantics of Yolang to the letter: accesses out of
//! bounds and undefined results end a launch with an error instead of damage. So it
//! serves to test and debug kernels. Groups run one after another, on one thread.

use std::{
    any::Any,
    collections::BTreeMap,
    sync::{Mutex, MutexGuard, PoisonError},
};

use yo_device::{Caps, Code, Device, Error, Kind, Mem, Result};
use yo_yl::{Arg, Func, Machine, ParamKind};

/// The alignment of memory.
const ALIGN: u64 = 64;

/// What tells this device from all others.
pub(crate) const TAG: &str = "ref";

/// Buffers by address. The addresses are invented, and never used twice.
struct Heap {
    next: u64,
    buffers: BTreeMap<u64, Vec<u8>>,
}

/// A device whose memory is that of the process.
pub(crate) struct Sim {
    caps: Caps,
    heap: Mutex<Heap>,
}

/// A kernel stands for its own code.
struct Program(Func);

impl Code for Program {
    fn text(&self) -> String {
        self.0.to_string()
    }

    fn bytes(&self) -> usize {
        self.text().len()
    }
}

impl Sim {
    pub(crate) fn new() -> Self {
        let caps = Caps {
            name: "reference interpreter".into(),
            kind: Kind::Cpu,
            vector_bits: 256,
            max_threads: 1,
            subgroups: (1, 1),
            shared_bytes: 1 << 20,
            f16: true,
            f64: true,
            small_ints: true,
            i64: true,
            atomic_f32: true,
            native_math: false,
            tag: TAG.into(),
        };

        Self {
            caps,
            heap: Mutex::new(Heap {
                next: ALIGN,
                buffers: BTreeMap::new(),
            }),
        }
    }

    fn heap(&self) -> MutexGuard<'_, Heap> {
        self.heap.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Heap {
    /// Returns bytes of a buffer.
    fn bytes(&mut self, mem: Mem, offset: usize, len: usize) -> Result<&mut [u8]> {
        let buffer = (self.buffers.get_mut(&mem.addr))
            .ok_or_else(|| Error::new("the memory was given back"))?;

        (offset.checked_add(len))
            .and_then(|end| buffer.get_mut(offset..end))
            .ok_or_else(|| Error::new("the copy goes past the end of the memory"))
    }

    /// Returns the start of the buffer that an address leads into.
    fn find(&self, addr: u64) -> Result<u64> {
        let (&start, _) = (self.buffers.range(..=addr).next_back())
            .filter(|(start, bytes)| addr - **start < bytes.len() as u64)
            .ok_or_else(|| Error::new(format!("nothing is at address {addr:#x}")))?;

        Ok(start)
    }
}

impl Device for Sim {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn alloc(&self, bytes: usize) -> Result<Mem> {
        let mut data = Vec::new();
        (data.try_reserve_exact(bytes))
            .map_err(|_| Error::new(format!("no {bytes} bytes left")))?;
        data.resize(bytes, 0xAA);

        let mut heap = self.heap();
        let addr = heap.next;
        // The gap makes sure that the end of one is not the start of another.
        heap.next = (addr + bytes as u64 + 1).next_multiple_of(ALIGN);
        heap.buffers.insert(addr, data);

        Ok(Mem {
            addr,
            bytes,
            key: addr,
        })
    }

    fn free(&self, mem: Mem) {
        self.heap().buffers.remove(&mem.addr);
    }

    fn write(&self, mem: Mem, offset: usize, bytes: &[u8]) -> Result<()> {
        let mut heap = self.heap();
        heap.bytes(mem, offset, bytes.len())?.copy_from_slice(bytes);

        Ok(())
    }

    fn read(&self, mem: Mem, offset: usize, out: &mut [u8]) -> Result<()> {
        let mut heap = self.heap();
        out.copy_from_slice(heap.bytes(mem, offset, out.len())?);

        Ok(())
    }

    fn compile(&self, func: &Func) -> Result<Box<dyn Code>> {
        Ok(Box::new(Program(func.clone())))
    }

    fn launch(&self, code: &dyn Code, grid: [u32; 3], args: &[u64]) -> Result<()> {
        let code: &dyn Any = code;
        let func = &(code.downcast_ref::<Program>())
            .ok_or_else(|| Error::new("the code is for another device"))?
            .0;

        let mut heap = self.heap();
        // The buffers in use. Several arguments may lead into one.
        let mut starts = Vec::new();
        let mut inputs = Vec::with_capacity(args.len());

        for (param, &word) in func.params.iter().zip(args) {
            if let ParamKind::Scalar { .. } = param.kind {
                inputs.push(Arg::Bits(word));
                continue;
            }

            let start = heap.find(word)?;
            let at = (starts.iter().position(|&s| s == start)).unwrap_or_else(|| {
                starts.push(start);
                starts.len() - 1
            });
            inputs.push(Arg::Mem(at, (word - start) as usize));
        }

        // The machine owns the buffers while it runs.
        let mut take = |start| heap.buffers.get_mut(start).map(std::mem::take);
        let mem = starts.iter().filter_map(&mut take).collect();
        let mut machine = Machine::new(mem);
        let result = machine.run(func, grid, &inputs);

        for (start, data) in starts.into_iter().zip(machine.mem) {
            heap.buffers.insert(start, data);
        }

        result.map_err(|trap| Error::new(format!("`{}` stopped: {trap}", func.name)))
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}
