//! One card: its stream, its memory and the copies.
//!
//! One stream runs everything in the order in which it was put in. This gives the order
//! that devices promise, and lets memory be used again before the card is done with it.
//! What must not go away while the card uses it, such as code, waits for a moment at which
//! somebody waited for the card anyway: launches are counted, and `ended` tells how many
//! the card has surely finished.

use std::{
    collections::VecDeque,
    ffi::{CStr, c_int, c_void},
    mem, ptr,
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use yo_device::{Error, Mem, Result};

use crate::{
    heap::Heap,
    hip::{FULL, Function, Hip, Module, Stream, param},
    ring::{AHEAD, Ring},
};

/// An open card.
pub(crate) struct Card {
    pub hip: &'static Hip,
    index: c_int,
    stream: Stream,

    /// The bytes of memory that the card has.
    memory: u64,

    state: Mutex<State>,

    /// The ways to the card and back. Whoever holds one may take the state, but not the
    /// other way round.
    up: Mutex<Ring>,
    down: Mutex<Ring>,
}

// SAFETY: HIP may be called from any thread, and the stream belongs to none.
unsafe impl Send for Card {}
// SAFETY: as above. All that changes is behind locks.
unsafe impl Sync for Card {}

#[derive(Default)]
struct State {
    heap: Heap,

    /// The number of launches.
    begun: u64,

    /// How many of them have ended for sure.
    ended: u64,

    /// Code that nobody needs any more.
    dead: Vec<Loaded>,
}

/// Code on the card, or nothing.
pub(crate) struct Loaded {
    module: Module,
    function: Function,

    /// The file, which HIP may read as long as the module exists.
    pub image: Vec<u8>,

    /// The number of the last launch. It changes under the lock of the state.
    used: AtomicU64,
}

impl Default for Loaded {
    fn default() -> Self {
        Self {
            module: ptr::null_mut(),
            function: ptr::null_mut(),
            image: Vec::new(),
            used: AtomicU64::new(0),
        }
    }
}

// SAFETY: modules belong to no thread.
unsafe impl Send for Loaded {}
// SAFETY: a shared reference only allows to launch the function, which HIP does from any
// thread.
unsafe impl Sync for Loaded {}

/// Makes a card the current one of this thread, as HIP needs for most calls. The old one
/// comes back at the end, since others in this process may use HIP too.
struct Current {
    hip: &'static Hip,
    old: Option<c_int>,
}

impl Drop for Current {
    fn drop(&mut self) {
        if let Some(old) = self.old {
            // SAFETY: the number came from HIP.
            unsafe { (self.hip.fns.hipSetDevice)(old) };
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Makes a card the current one of this thread.
fn enter(hip: &'static Hip, index: c_int) -> Result<Current> {
    let mut out = Current { hip, old: None };

    // With one card, it always is.
    if hip.count == 1 {
        return Ok(out);
    }

    let old = hip.current()?;

    if old != index {
        // SAFETY: the card exists.
        hip.check("cannot choose the card", unsafe {
            (hip.fns.hipSetDevice)(index)
        })?;
        out.old = Some(old);
    }

    Ok(out)
}

impl Card {
    /// Opens a card by its number, which has to exist.
    pub fn open(hip: &'static Hip, index: c_int) -> Result<Self> {
        let _current = enter(hip, index)?;
        let memory = hip.memory(index)?;

        let mut up = Ring::new(hip)?;
        let mut down = Ring::new(hip).inspect_err(|_| up.destroy(hip))?;

        let mut stream = ptr::null_mut();
        // SAFETY: the pointer can be written.
        let done = unsafe { (hip.fns.hipStreamCreateWithFlags)(&mut stream, 0) };

        if let Err(e) = hip.check("cannot create a stream", done) {
            up.destroy(hip);
            down.destroy(hip);
            return Err(e);
        }

        Ok(Self {
            hip,
            index,
            stream,
            memory,
            state: Mutex::default(),
            up: Mutex::new(up),
            down: Mutex::new(down),
        })
    }

    fn enter(&self) -> Result<Current> {
        enter(self.hip, self.index)
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    pub fn alloc(&self, bytes: usize) -> Result<Mem> {
        let mut state = self.state();

        if let Some(mem) = state.heap.alloc(bytes) {
            return Ok(mem);
        }

        let _current = self.enter()?;
        self.grow(&mut state, bytes)?;

        (state.heap.alloc(bytes)).ok_or_else(|| Error::new("rocm: a new block is too small"))
    }

    /// Reserves a block with room for an array.
    fn grow(&self, state: &mut State, bytes: usize) -> Result<()> {
        let sizes = Heap::wants(bytes)
            .filter(|&[_, least]| least <= self.memory)
            .ok_or_else(|| {
                Error::new(format!(
                    "rocm: {bytes} bytes are more than the {} of the card",
                    self.memory
                ))
            })?;

        if self.reserve(state, sizes[0], bytes)? {
            return Ok(());
        }

        // Blocks without arrays may still be in use by what the card runs.
        self.finish()?;
        state.ended = state.begun;

        for loaded in state.dead.drain(..) {
            self.unload(loaded);
        }

        for addr in state.heap.release() {
            // SAFETY: the block came from HIP, no array is in it, and the card is idle. An
            // error only means that there is no more room than before.
            unsafe { (self.hip.fns.hipFree)(addr as *mut c_void) };
        }

        for size in sizes {
            if self.reserve(state, size, bytes)? {
                return Ok(());
            }
        }

        Err(Error::new(format!(
            "rocm: the card has no memory for {bytes} bytes: arrays take {} of its {} bytes, \
             and other programs may use it too",
            state.heap.used(),
            self.memory
        )))
    }

    /// Reserves a block, or returns that the card is full.
    fn reserve(&self, state: &mut State, size: u64, bytes: usize) -> Result<bool> {
        let mut out = ptr::null_mut();
        // SAFETY: the pointer can be written.
        let code = unsafe { (self.hip.fns.hipMalloc)(&mut out, size as usize) };

        if code == FULL {
            return Ok(false);
        }

        self.hip.check("cannot reserve memory", code)?;
        state.heap.add(out as u64, size, bytes);

        Ok(true)
    }

    pub fn free(&self, mem: Mem) {
        self.state().heap.free(mem);
    }

    /// Copies bytes to the card. They are in a [`Ring`] when this returns.
    pub fn write(&self, mem: Mem, offset: usize, bytes: &[u8]) -> Result<()> {
        self.state().heap.at(mem, offset, bytes.len())?;
        let _current = self.enter()?;
        let mut ring = lock(&self.up);

        let mut done = 0;
        while done < bytes.len() {
            let (host, len) = ring.room(self.hip, self.stream, bytes.len() - done)?;
            // SAFETY: the ring has room for `len` bytes, which nobody else uses.
            unsafe { host.copy_from_nonoverlapping(bytes[done..].as_ptr(), len) };

            // The lock keeps the array in place until the copy is in the stream.
            let state = self.state();
            let to = state.heap.at(mem, offset + done, len)?;
            // SAFETY: both sides have `len` bytes, and stay until the card has copied them.
            self.hip.check("cannot copy to the card", unsafe {
                (self.hip.fns.hipMemcpyHtoDAsync)(to as *mut c_void, host.cast(), len, self.stream)
            })?;

            done += len;
        }

        Ok(())
    }

    /// Copies bytes from the card, after all that is in the stream.
    pub fn read(&self, mem: Mem, offset: usize, out: &mut [u8]) -> Result<()> {
        self.state().heap.at(mem, offset, out.len())?;
        if out.is_empty() {
            return Ok(());
        }

        let _current = self.enter()?;
        let mut ring = lock(&self.down);
        let mut begun = 0;

        // Pieces that are under way: the number, the place, and the size.
        let mut way: VecDeque<(usize, *mut u8, usize)> = VecDeque::with_capacity(AHEAD);
        let (mut sent, mut done) = (0, 0);

        while done < out.len() {
            while sent < out.len() && way.len() < AHEAD {
                let (host, len) = ring.room(self.hip, self.stream, out.len() - sent)?;

                let state = self.state();
                let from = state.heap.at(mem, offset + sent, len)?;
                // SAFETY: both sides have `len` bytes, and stay until the card has copied
                // them.
                self.hip.check("cannot copy from the card", unsafe {
                    (self.hip.fns.hipMemcpyDtoHAsync)(
                        host.cast(),
                        from as *mut c_void,
                        len,
                        self.stream,
                    )
                })?;
                begun = state.begun;
                drop(state);

                way.push_back((ring.turn(self.hip, self.stream)?, host, len));
                sent += len;
            }

            let Some((piece, host, len)) = way.pop_front() else {
                break;
            };
            ring.wait(self.hip, piece)?;

            // SAFETY: the card has written `len` bytes, and the ring does not give the piece
            // away while it is locked.
            unsafe { host.copy_to_nonoverlapping(out[done..].as_mut_ptr(), len) };
            done += len;
        }

        drop(ring);

        self.passed(begun)
    }

    /// Notes that launches have ended, and unloads code that waited for it. If one of them
    /// failed, this is the error.
    fn passed(&self, ended: u64) -> Result<()> {
        self.hip.current()?;

        let mut state = self.state();
        state.ended = state.ended.max(ended);

        if state.dead.is_empty() {
            return Ok(());
        }

        let ended = state.ended;
        let dead: Vec<_> = state
            .dead
            .extract_if(.., |x| *x.used.get_mut() <= ended)
            .collect();
        drop(state);

        for loaded in dead {
            self.unload(loaded);
        }

        Ok(())
    }

    /// Waits for all that is in the stream.
    pub fn sync(&self) -> Result<()> {
        let begun = self.state().begun;
        let _current = self.enter()?;
        self.finish()?;

        self.passed(begun)
    }

    fn finish(&self) -> Result<()> {
        // SAFETY: the stream lives as long as the card.
        self.hip.check("a launch failed", unsafe {
            (self.hip.fns.hipStreamSynchronize)(self.stream)
        })
    }

    /// Loads a shared object that has a kernel with a name.
    pub fn load(&self, image: Vec<u8>, name: &CStr) -> Result<Loaded> {
        let _current = self.enter()?;
        let mut out = Loaded {
            image,
            ..Loaded::default()
        };

        // SAFETY: the image is a whole file that outlives the module.
        self.hip.check("cannot load a kernel", unsafe {
            (self.hip.fns.hipModuleLoadData)(&mut out.module, out.image.as_ptr().cast())
        })?;

        // SAFETY: the module is loaded, and the name ends with a zero.
        let found = self.hip.check("cannot find a kernel", unsafe {
            (self.hip.fns.hipModuleGetFunction)(&mut out.function, out.module, name.as_ptr())
        });

        if let Err(e) = found {
            self.unload(out);
            return Err(e);
        }

        Ok(out)
    }

    /// Unloads code that the card does not run.
    fn unload(&self, loaded: Loaded) {
        let Ok(_current) = self.enter() else {
            return;
        };

        // SAFETY: the module is loaded, and nobody uses it after this. An error tells that
        // the card is lost, which the next call reports.
        unsafe { (self.hip.fns.hipModuleUnload)(loaded.module) };
    }

    /// Unloads code as soon as the card does not run it any more.
    pub fn bury(&self, mut loaded: Loaded) {
        let mut state = self.state();

        if *loaded.used.get_mut() > state.ended {
            state.dead.push(loaded);
            return;
        }

        drop(state);
        self.unload(loaded);
    }

    /// Launches `blocks` of `block` threads.
    ///
    /// `pointers` are those of the words that have to lead into arrays.
    ///
    /// # Contract
    ///
    /// The words are the arguments of the function.
    pub fn launch(
        &self,
        loaded: &Loaded,
        blocks: [u32; 3],
        block: [u32; 3],
        words: &mut [u64],
        pointers: &[u32],
    ) -> Result<()> {
        let mut size = size_of_val(words);
        let mut extra = [
            param::BUFFER,
            words.as_mut_ptr().cast(),
            param::SIZE,
            (&raw mut size).cast(),
            param::END,
        ];

        let _current = self.enter()?;
        let mut state = self.state();

        for &k in pointers {
            if !state.heap.has(words[k as usize]) {
                return Err(Error::new(format!(
                    "rocm: the argument {k} leads to {:#x}, where no array is",
                    words[k as usize]
                )));
            }
        }

        // SAFETY: the function is loaded, HIP copies the arguments before it returns, and
        // the pointers among them lead into arrays.
        self.hip.check("cannot launch a kernel", unsafe {
            (self.hip.fns.hipModuleLaunchKernel)(
                loaded.function,
                blocks[0],
                blocks[1],
                blocks[2],
                block[0],
                block[1],
                block[2],
                0,
                self.stream,
                ptr::null_mut(),
                extra.as_mut_ptr(),
            )
        })?;
        state.begun += 1;
        loaded.used.store(state.begun, Ordering::Relaxed);

        Ok(())
    }
}

impl Drop for Card {
    fn drop(&mut self) {
        let Ok(_current) = self.enter() else {
            return;
        };

        // If the card is lost, HIP refuses what follows, and there is nobody to tell.
        let _ = self.finish();

        let state = mem::take(&mut *self.state());
        for loaded in state.dead {
            self.unload(loaded);
        }

        for addr in state.heap.blocks() {
            // SAFETY: the block came from HIP, and the card is idle.
            unsafe { (self.hip.fns.hipFree)(addr as *mut c_void) };
        }

        lock(&self.up).destroy(self.hip);
        lock(&self.down).destroy(self.hip);
        // SAFETY: nobody uses the stream after this.
        unsafe { (self.hip.fns.hipStreamDestroy)(self.stream) };
    }
}
