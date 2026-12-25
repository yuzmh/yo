//! One thread that does what no launch waits for.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    process,
    sync::{
        Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU32, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    thread,
};

type Job = Box<dyn FnOnce() + Send>;

/// The process that has the thread, or 0. A process that was forked has none.
static OWNER: AtomicU32 = AtomicU32::new(0);

/// The way to the thread, which starts with the first job.
static QUEUE: Mutex<Option<Sender<Job>>> = Mutex::new(None);

/// Whether a job runs, and whether another one may start.
static STATE: Mutex<State> = Mutex::new(State {
    busy: false,
    over: false,
});

/// Tells that a job has ended.
static IDLE: Condvar = Condvar::new();

struct State {
    busy: bool,
    over: bool,
}

/// Runs a job later. Returns false if it never will.
pub(crate) fn later(job: Job) -> bool {
    if ![0, process::id()].contains(&OWNER.load(Ordering::Acquire)) {
        return false;
    }

    let mut queue = lock(&QUEUE);
    let sender = match &*queue {
        Some(sender) => sender,

        None => {
            let (sender, jobs) = channel();
            let thread = thread::Builder::new().name("yo-back".into());
            if thread.spawn(move || work(jobs)).is_err() {
                return false;
            }

            OWNER.store(process::id(), Ordering::Release);
            // SAFETY: the function neither unwinds nor needs anything that ends before.
            unsafe { libc::atexit(finish) };

            queue.insert(sender)
        }
    };

    sender.send(job).is_ok()
}

fn work(jobs: Receiver<Job>) {
    for job in jobs {
        let mut state = lock(&STATE);
        if state.over {
            return;
        }
        state.busy = true;
        drop(state);

        // The next job has nothing to do with a panic in this one.
        let _ = catch_unwind(AssertUnwindSafe(job));

        lock(&STATE).busy = false;
        IDLE.notify_all();
    }
}

/// Waits for the job that runs, and lets no other start. LLVM must not work while the end of
/// the process takes its global data away.
extern "C" fn finish() {
    if OWNER.load(Ordering::Acquire) != process::id() {
        return;
    }

    let mut state = lock(&STATE);
    state.over = true;

    while state.busy {
        state = IDLE.wait(state).unwrap_or_else(PoisonError::into_inner);
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}
