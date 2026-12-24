//! Threads that wait for work.
//!
//! One launch at a time is open. The thread that launches takes chunks like all others,
//! so nothing waits for a worker that has not woken up: a launch closes once no chunk is
//! left, and only the workers that entered it before have to leave.

use std::{
    cell::UnsafeCell,
    collections::BTreeSet,
    fs, hint, mem,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::compile::lock;

/// How long a worker looks for work before it sleeps. Waking it takes about as long, so
/// at worst this doubles the time.
const SPIN: Duration = Duration::from_micros(50);

/// The bit in [`Shared::inside`] that keeps workers out.
const CLOSED: u32 = 1 << 31;

/// Runs one chunk.
type Run<'a> = &'a (dyn Fn(usize) + Sync);

/// The open launch.
struct Job {
    run: Run<'static>,
    chunks: usize,
}

struct Shared {
    job: UnsafeCell<Job>,
    /// The next chunk that nobody has taken.
    next: AtomicUsize,
    /// The number of workers that may look at the job, and [`CLOSED`].
    inside: AtomicU32,
    /// Changes with every launch.
    epoch: AtomicU32,
    asleep: AtomicU32,
    stop: AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
}

// SAFETY: the job changes only while the launch is closed and nobody is inside, and is
// read only from inside. What it refers to is `Sync`.
unsafe impl Sync for Shared {}
// SAFETY: as above.
unsafe impl Send for Shared {}

/// A set of threads.
pub(crate) struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    /// Held during a launch.
    launch: Mutex<()>,
}

impl Pool {
    /// Starts one thread for each core but one, since the caller works as well.
    pub fn new() -> Self {
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(Job {
                run: &|_| {},
                chunks: 0,
            }),
            next: AtomicUsize::new(0),
            inside: AtomicU32::new(CLOSED),
            epoch: AtomicU32::new(0),
            asleep: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        });

        // Fewer threads are slower, but as good otherwise.
        let threads = (1..cores())
            .map_while(|k| {
                let shared = shared.clone();
                let thread = thread::Builder::new().name(format!("yo-{k}"));
                thread.spawn(move || shared.work()).ok()
            })
            .collect();

        Self {
            shared,
            threads,
            launch: Mutex::new(()),
        }
    }

    /// Returns the number of threads that share the work.
    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Runs `run` for each number below `chunks`, on any thread and in any order. Returns
    /// how many of them ran on this thread, and how long that took.
    pub fn run(&self, chunks: usize, run: Run<'_>) -> (usize, Duration) {
        let _guard = lock(&self.launch);
        let shared = &*self.shared;

        // SAFETY: only the lifetime changes. The job is closed before this function
        // returns or unwinds.
        let run = unsafe { mem::transmute::<Run<'_>, Run<'static>>(run) };
        // SAFETY: the launch is closed with nobody inside, and the lock keeps other
        // launches away.
        unsafe { *shared.job.get() = Job { run, chunks } };
        shared.next.store(0, Ordering::Relaxed);
        let open = Open::new(shared);

        let start = Instant::now();
        let count = shared.take(run, chunks);
        let time = start.elapsed();
        drop(open);

        (count, time)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.call();

        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// Lets workers in until it is dropped, and then waits for them.
struct Open<'a>(&'a Shared);

impl<'a> Open<'a> {
    fn new(shared: &'a Shared) -> Self {
        shared.inside.fetch_and(!CLOSED, Ordering::Release);
        shared.call();

        Self(shared)
    }
}

impl Drop for Open<'_> {
    fn drop(&mut self) {
        self.0.inside.fetch_or(CLOSED, Ordering::Relaxed);

        let mut spins = 0u32;
        while self.0.inside.load(Ordering::Acquire) != CLOSED {
            spins += 1;
            if spins.is_multiple_of(1 << 12) {
                // A worker may have lost its core.
                thread::yield_now();
            }
            hint::spin_loop();
        }
    }
}

/// The presence of a worker in a launch.
struct Inside<'a>(&'a Shared);

impl Drop for Inside<'_> {
    fn drop(&mut self) {
        self.0.inside.fetch_sub(1, Ordering::Release);
    }
}

impl Shared {
    /// Tells all workers that something has changed.
    fn call(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        if self.asleep.load(Ordering::SeqCst) > 0 {
            // A worker that has seen the old epoch under the lock now waits.
            drop(lock(&self.lock));
            self.wake.notify_all();
        }
    }

    /// Runs chunks until none is left, and returns how many.
    fn take(&self, run: Run<'_>, chunks: usize) -> usize {
        let mut count = 0;
        loop {
            let k = self.next.fetch_add(1, Ordering::Relaxed);
            if k >= chunks {
                return count;
            }
            run(k);
            count += 1;
        }
    }

    /// The life of a worker.
    fn work(&self) {
        let mut seen = 0;
        loop {
            seen = self.wait(seen);
            if self.stop.load(Ordering::SeqCst) {
                return;
            }

            let state = self.inside.fetch_add(1, Ordering::Acquire);
            let _inside = Inside(self);
            if state & CLOSED == 0 {
                // SAFETY: the launch is open, and stays valid until this thread leaves.
                let job = unsafe { &*self.job.get() };
                self.take(job.run, job.chunks);
            }
        }
    }

    /// Waits until the epoch is another than `seen`, and returns it.
    fn wait(&self, seen: u32) -> u32 {
        let start = Instant::now();
        while start.elapsed() < SPIN {
            for _ in 0..32 {
                let epoch = self.epoch.load(Ordering::SeqCst);
                if epoch != seen {
                    return epoch;
                }
                hint::spin_loop();
            }
        }

        let mut guard = lock(&self.lock);
        self.asleep.fetch_add(1, Ordering::SeqCst);
        let epoch = loop {
            let epoch = self.epoch.load(Ordering::SeqCst);
            if epoch != seen {
                break epoch;
            }
            guard = (self.wake.wait(guard)).unwrap_or_else(|e| e.into_inner());
        };
        self.asleep.fetch_sub(1, Ordering::SeqCst);

        epoch
    }
}

/// Returns the number of cores that this process may use. Two threads on one core share
/// its vector units, which kernels keep busy.
fn cores() -> usize {
    let most = thread::available_parallelism().map_or(1, |n| n.get());
    let siblings: Option<BTreeSet<String>> = (allowed().into_iter())
        .map(|cpu| {
            let dir = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
            fs::read_to_string(dir + "/thread_siblings_list").ok()
        })
        .collect();

    match siblings {
        Some(all) if !all.is_empty() => all.len().min(most),
        _ => most,
    }
}

/// Returns the logical processors that this process may use.
#[cfg(target_os = "linux")]
fn allowed() -> Vec<usize> {
    // SAFETY: the set is plain data, and the call writes at most its size.
    let set = unsafe {
        let mut set: libc::cpu_set_t = mem::zeroed();
        if libc::sched_getaffinity(0, size_of_val(&set), &mut set) != 0 {
            return Vec::new();
        }
        set
    };

    (0..8 * size_of_val(&set))
        // SAFETY: the number is below the size of the set.
        .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
        .collect()
}

#[cfg(not(target_os = "linux"))]
fn allowed() -> Vec<usize> {
    Vec::new()
}
