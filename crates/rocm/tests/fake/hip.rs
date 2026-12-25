//! A HIP without cards, to test what Yo does with it.
//!
//! Copies and launches wait in a queue until somebody waits for them, as late as a real card
//! might do them. A launch does not run the code: it writes its blocks and arguments to where
//! the first argument leads. A call that HIP does not allow ends the process with a message.

#![allow(
    missing_docs,
    non_snake_case,
    clippy::missing_safety_doc,
    clippy::undocumented_unsafe_blocks,
    reason = "the names and contracts are those of HIP"
)]

use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    cell::Cell,
    collections::BTreeMap,
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    slice,
    sync::{Mutex, MutexGuard},
};

const FULL: c_int = 2;
const FAILED: c_int = 719;

struct Kind {
    chip: &'static str,
    subgroup: c_int,
    memory: usize,

    /// Whether launches fail.
    broken: bool,
}

const fn kind(chip: &'static str, subgroup: c_int) -> Kind {
    Kind {
        chip,
        subgroup,
        memory: 1 << 30,
        broken: false,
    }
}

/// The cards, by the numbers that the test uses.
static KINDS: [Kind; 9] = [
    kind("gfx1032", 32),
    kind("gfx90a:sramecc+:xnack-", 64),
    kind("gfx900", 64),
    kind("gfx1201", 32),
    Kind {
        memory: 100 << 20,
        ..kind("gfx1032", 32)
    },
    Kind {
        broken: true,
        ..kind("gfx1100", 32)
    },
    Kind {
        broken: true,
        ..kind("gfx1100", 32)
    },
    kind("cpu", 32),
    kind("gfx1032", 16),
];

enum Step {
    Copy {
        to: usize,
        from: usize,
        len: usize,
    },

    Launch {
        module: usize,
        blocks: [c_uint; 6],
        words: Vec<u64>,
    },

    Event(usize),
}

#[derive(Default)]
struct State {
    /// Memory of cards and of the host: the size, and the card if it has one.
    memory: BTreeMap<usize, (usize, Option<usize>)>,

    /// What each stream still has to do, and its card.
    streams: BTreeMap<usize, (usize, Vec<Step>)>,

    modules: Vec<usize>,
    events: Vec<usize>,
    last: usize,
    failed: [bool; KINDS.len()],
}

static STATE: Mutex<State> = Mutex::new(State {
    memory: BTreeMap::new(),
    streams: BTreeMap::new(),
    modules: Vec::new(),
    events: Vec::new(),
    last: 0,
    failed: [false; KINDS.len()],
});

thread_local! {
    static CARD: Cell<usize> = const { Cell::new(0) };
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap()
}

/// Returns the error of the current card, which most functions return before they start.
fn code(state: &State) -> c_int {
    if state.failed[CARD.get()] { FAILED } else { 0 }
}

impl State {
    /// Returns a number that nothing else has.
    fn name(&mut self) -> usize {
        self.last += 1;

        self.last
    }

    /// Checks that memory exists and has enough bytes.
    fn holds(&self, at: usize, len: usize) {
        let (start, (size, _)) = self.memory.range(..=at).next_back().expect("no memory");

        assert!(at + len <= start + size, "outside of the memory");
    }

    /// Adds a step to a stream of the current card.
    fn push(&mut self, stream: usize, step: Step) {
        let (card, steps) = self.streams.get_mut(&stream).expect("no stream");
        assert_eq!(*card, CARD.get(), "another card is the current one");

        steps.push(step);
    }

    /// Does the first steps of a stream.
    fn run(&mut self, stream: usize, count: usize) {
        let (card, steps) = self.streams.get_mut(&stream).expect("no stream");
        let card = *card;
        let steps: Vec<_> = steps.drain(..count).collect();

        for step in steps {
            match step {
                Step::Copy { to, from, len } => {
                    self.holds(to, len);
                    self.holds(from, len);

                    // SAFETY: both exist, and only this thread uses them now.
                    unsafe { (from as *const u8).copy_to(to as *mut u8, len) };
                }

                Step::Launch {
                    module,
                    blocks,
                    words,
                } => {
                    assert!(self.modules.contains(&module), "the code is gone");
                    self.failed[card] |= KINDS[card].broken;

                    let to = words[0] as usize;
                    self.holds(to, 24 + words.len() * 8);

                    // SAFETY: the memory has room for both, and only this thread uses it.
                    unsafe {
                        (to as *mut [c_uint; 6]).write_unaligned(blocks);
                        (to as *mut u8)
                            .add(24)
                            .copy_from(words.as_ptr().cast(), words.len() * 8);
                    }
                }

                Step::Event(_) => {}
            }
        }
    }

    fn reserve(&mut self, size: usize, card: Option<usize>) -> usize {
        // SAFETY: the size is not zero.
        let at = unsafe { alloc_zeroed(Layout::from_size_align(size, 4096).unwrap()) } as usize;
        self.memory.insert(at, (size, card));

        at
    }

    fn release(&mut self, at: usize) {
        let (size, _) = self.memory.remove(&at).expect("no memory");
        let within = |p: usize| (at..at + size).contains(&p);
        let uses = |step: &Step| match step {
            Step::Copy { to, from, .. } => within(*to) || within(*from),
            Step::Launch { words, .. } => within(words[0] as usize),
            Step::Event(_) => false,
        };

        let mut steps = self.streams.values().flat_map(|(_, steps)| steps);
        assert!(!steps.any(uses), "the memory is still in use");

        // SAFETY: it comes from `reserve`.
        unsafe { dealloc(at as *mut u8, Layout::from_size_align(size, 4096).unwrap()) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn hipInit(_: c_uint) -> c_int {
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn hipGetErrorString(code: c_int) -> *const c_char {
    let text = match code {
        FULL => c"out of memory",
        FAILED => c"unspecified launch failure",
        _ => c"unknown",
    };

    text.as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipGetDeviceCount(out: *mut c_int) -> c_int {
    unsafe { *out = KINDS.len() as c_int };

    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipGetDevice(out: *mut c_int) -> c_int {
    unsafe { *out = CARD.get() as c_int };

    code(&state())
}

#[unsafe(no_mangle)]
pub extern "C" fn hipSetDevice(card: c_int) -> c_int {
    CARD.set(card as usize);

    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipDeviceGetAttribute(out: *mut c_int, what: c_int, card: c_int) -> c_int {
    let value = match what {
        56 => 1024,
        74 => 64 << 10,
        87 => KINDS[card as usize].subgroup,
        _ => panic!("the attribute {what}"),
    };
    unsafe { *out = value };

    0
}

/// Writes a text with a zero at its end.
unsafe fn write(out: *mut c_char, text: &str) {
    unsafe {
        out.copy_from(text.as_ptr().cast(), text.len());
        *out.add(text.len()) = 0;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipDeviceGetName(out: *mut c_char, _: c_int, _: c_int) -> c_int {
    unsafe { write(out, "no card") };

    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipGetDevicePropertiesR0600(out: *mut u64, card: c_int) -> c_int {
    unsafe { write(out.cast::<c_char>().add(1160), KINDS[card as usize].chip) };

    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipDeviceTotalMem(out: *mut usize, card: c_int) -> c_int {
    unsafe { *out = KINDS[card as usize].memory };

    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipMalloc(out: *mut usize, size: usize) -> c_int {
    let mut state = state();
    let card = CARD.get();
    let used: usize = (state.memory.values())
        .filter(|(_, owner)| *owner == Some(card))
        .map(|(size, _)| size)
        .sum();

    if used + size > KINDS[card].memory {
        return FULL;
    }

    unsafe { *out = state.reserve(size, Some(card)) };

    code(&state)
}

#[unsafe(no_mangle)]
pub extern "C" fn hipFree(at: usize) -> c_int {
    state().release(at);

    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipHostMalloc(out: *mut usize, size: usize, _: c_uint) -> c_int {
    unsafe { *out = state().reserve(size, None) };

    0
}

#[unsafe(no_mangle)]
pub extern "C" fn hipHostFree(at: usize) -> c_int {
    state().release(at);

    0
}

#[unsafe(no_mangle)]
pub extern "C" fn hipMemcpyHtoDAsync(to: usize, from: usize, len: usize, stream: usize) -> c_int {
    let mut state = state();
    state.holds(to, len);
    state.holds(from, len);
    state.push(stream, Step::Copy { to, from, len });

    code(&state)
}

#[unsafe(no_mangle)]
pub extern "C" fn hipMemcpyDtoHAsync(to: usize, from: usize, len: usize, stream: usize) -> c_int {
    hipMemcpyHtoDAsync(to, from, len, stream)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipStreamCreateWithFlags(out: *mut usize, _: c_uint) -> c_int {
    let mut state = state();
    let stream = state.name();
    state.streams.insert(stream, (CARD.get(), Vec::new()));
    unsafe { *out = stream };

    0
}

#[unsafe(no_mangle)]
pub extern "C" fn hipStreamDestroy(stream: usize) -> c_int {
    let (_, steps) = state().streams.remove(&stream).expect("no stream");
    assert!(steps.is_empty(), "the stream is not idle");

    0
}

/// As in the real one, a launch that fails now is only an error of the next call.
#[unsafe(no_mangle)]
pub extern "C" fn hipStreamSynchronize(stream: usize) -> c_int {
    let mut state = state();
    let code = code(&state);
    let count = state.streams[&stream].1.len();
    state.run(stream, count);

    code
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipEventCreateWithFlags(out: *mut usize, _: c_uint) -> c_int {
    let mut state = state();
    let event = state.name();
    state.events.push(event);
    unsafe { *out = event };

    0
}

#[unsafe(no_mangle)]
pub extern "C" fn hipEventRecord(event: usize, stream: usize) -> c_int {
    let mut state = state();
    assert!(state.events.contains(&event), "no event");
    state.push(stream, Step::Event(event));

    code(&state)
}

#[unsafe(no_mangle)]
pub extern "C" fn hipEventSynchronize(event: usize) -> c_int {
    let mut state = state();
    let code = code(&state);
    let found = state.streams.iter().find_map(|(&stream, (_, steps))| {
        let last = |step: &Step| matches!(step, Step::Event(e) if *e == event);

        Some((stream, steps.iter().rposition(last)? + 1))
    });

    if let Some((stream, count)) = found {
        state.run(stream, count);
    }

    code
}

#[unsafe(no_mangle)]
pub extern "C" fn hipEventDestroy(event: usize) -> c_int {
    state().events.retain(|&e| e != event);

    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipModuleLoadData(out: *mut usize, image: *const u8) -> c_int {
    // The type of the file is at 16, and 3 for those that are shared.
    let head = unsafe { slice::from_raw_parts(image, 18) };
    assert_eq!((&head[..4], head[16]), (&b"\x7fELF"[..], 3));

    let mut state = state();
    let module = state.name();
    state.modules.push(module);
    unsafe { *out = module };

    code(&state)
}

#[unsafe(no_mangle)]
pub extern "C" fn hipModuleUnload(module: usize) -> c_int {
    let mut state = state();
    let runs = |step: &Step| matches!(step, Step::Launch { module: m, .. } if *m == module);
    assert!(
        !state.streams.values().any(|(_, s)| s.iter().any(runs)),
        "the code still runs"
    );
    state.modules.retain(|&m| m != module);

    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipModuleGetFunction(
    out: *mut usize,
    module: usize,
    name: *const c_char,
) -> c_int {
    assert_eq!(unsafe { CStr::from_ptr(name) }, c"yo_entry");
    unsafe { *out = module };

    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hipModuleLaunchKernel(
    module: usize,
    nx: c_uint,
    ny: c_uint,
    nz: c_uint,
    x: c_uint,
    y: c_uint,
    z: c_uint,
    shared: c_uint,
    stream: usize,
    params: *const c_void,
    extra: *const usize,
) -> c_int {
    let extra = unsafe { slice::from_raw_parts(extra, 5) };
    assert!(params.is_null() && shared == 0);
    assert_eq!((extra[0], extra[2], extra[4]), (1, 2, 3));

    let words = unsafe { *(extra[3] as *const usize) } / 8;
    let words = unsafe { slice::from_raw_parts(extra[1] as *const u64, words) }.to_vec();

    let mut state = state();
    let blocks = [nx, ny, nz, x, y, z];
    state.push(
        stream,
        Step::Launch {
            module,
            blocks,
            words,
        },
    );

    code(&state)
}
