//! Threads that wait for work.
//!
//! One launch at a time is open. The thread that launches takes chunks like all others,
//! so nothing waits for a worker that has not woken up: a launch closes once no chunk is
//! left, and only the workers that entered it before have to leave.
//!
//! A chunk that panics ends the work of its thread on this launch, but no thread. The
//! launch passes the panic on once it has closed.

use std::{
    any::Any,
    cell::UnsafeCell,
    collections::BTreeSet,
    fs, hint, mem,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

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

    /// The number of workers that have entered, and [`CLOSED`]. Those that enter while the
    /// bit is set leave at once.
    inside: AtomicU32,

    /// What the first chunk that panicked in this launch has thrown.
    panic: Mutex<Option<Box<dyn Any + Send>>>,

    /// Changes with every launch.
    epoch: AtomicU32,

    /// The number of workers that wait for `wake`, which goes with `lock`.
    asleep: AtomicU32,
    lock: Mutex<()>,
    wake: Condvar,

    stop: AtomicBool,
}

// SAFETY: only `job` is not `Sync` by itself. It changes only while the launch is closed
// and no worker that entered an open one is left, and only those read it. What it refers
// to is `Sync`.
unsafe impl Sync for Shared {}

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
            panic: Mutex::default(),
            epoch: AtomicU32::new(0),
            asleep: AtomicU32::new(0),
            lock: Mutex::default(),
            wake: Condvar::new(),
            stop: AtomicBool::new(false),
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
            launch: Mutex::default(),
        }
    }

    /// Returns the number of threads that share the work.
    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Runs `run` for each number below `chunks`, on any thread and in any order. Returns
    /// how many of them ran on this thread, and how long that took. If one panics, so does
    /// this function, after all threads have left.
    ///
    /// `run` must not launch anything on this pool, as that would wait for itself.
    pub fn run(&self, chunks: usize, run: Run<'_>) -> (usize, Duration) {
        let _guard = lock(&self.launch);
        let shared = &*self.shared;

        // SAFETY: only the lifetime changes. Nothing uses the reference after `close`, and
        // nothing before it unwinds, since `take` catches the panics of chunks.
        let run = unsafe { mem::transmute::<Run<'_>, Run<'static>>(run) };
        // SAFETY: the last launch has closed, so no worker reads the job, and the lock
        // keeps other launches away.
        unsafe { *shared.job.get() = Job { run, chunks } };
        shared.next.store(0, Ordering::Relaxed);
        shared.open();

        let start = Instant::now();
        let count = shared.take(run, chunks);
        let time = start.elapsed();

        shared.close();

        if let Some(thrown) = lock(&shared.panic).take() {
            panic::resume_unwind(thrown);
        }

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

impl Shared {
    /// Lets workers in.
    fn open(&self) {
        self.inside.fetch_and(!CLOSED, Ordering::Release);
        self.call();
    }

    /// Lets no more workers in, and waits for the others.
    fn close(&self) {
        self.inside.fetch_or(CLOSED, Ordering::Relaxed);

        let mut spins = 0u32;
        while self.inside.load(Ordering::Acquire) != CLOSED {
            spins += 1;
            if spins.is_multiple_of(1 << 12) {
                // A worker may have lost its core.
                thread::yield_now();
            }
            hint::spin_loop();
        }
    }

    /// Tells all workers that something has changed.
    fn call(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        if self.asleep.load(Ordering::SeqCst) > 0 {
            // A worker that has seen the old epoch under the lock now waits.
            drop(lock(&self.lock));
            self.wake.notify_all();
        }
    }

    /// Runs chunks until none is left or one panics, and returns how many. It never
    /// unwinds, but keeps the panic.
    fn take(&self, run: Run<'_>, chunks: usize) -> usize {
        let mut count = 0;

        let end = panic::catch_unwind(AssertUnwindSafe(|| {
            loop {
                let k = self.next.fetch_add(1, Ordering::Relaxed);
                if k >= chunks {
                    return;
                }

                run(k);
                count += 1;
            }
        }));

        if let Err(thrown) = end {
            lock(&self.panic).get_or_insert(thrown);
        }

        count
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

            if state & CLOSED == 0 {
                // SAFETY: the launch was open, so `close` waits until this thread leaves,
                // and the job stays as it is until then.
                let job = unsafe { &*self.job.get() };
                self.take(job.run, job.chunks);
            }

            self.inside.fetch_sub(1, Ordering::Release);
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
            guard = (self.wake.wait(guard)).unwrap_or_else(PoisonError::into_inner);
        };
        self.asleep.fetch_sub(1, Ordering::SeqCst);

        epoch
    }
}

/// Locks data that is valid after every step, so that a panic elsewhere does not matter.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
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
