//! The threads of a launch. No kernel can panic, so this drives the pool itself.

#[path = "../src/pool.rs"]
mod pool;

use std::{
    panic::{self, AssertUnwindSafe},
    sync::{
        Barrier,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};

use pool::Pool;

/// Runs one chunk on each thread at the same time, which only ends if all of them live.
fn meet(pool: &Pool) {
    let all = Barrier::new(pool.threads());

    let (count, _) = pool.run(pool.threads(), &|_| {
        all.wait();
    });
    assert_eq!(count, 1);
}

#[test]
fn every_chunk_runs_once() {
    let pool = Pool::new();

    for chunks in [0, 1, 2, 7, 1000] {
        let seen: Vec<AtomicUsize> = (0..chunks).map(|_| AtomicUsize::new(0)).collect();
        pool.run(chunks, &|k| {
            seen[k].fetch_add(1, Ordering::Relaxed);
        });

        assert!(seen.iter().all(|n| n.load(Ordering::Relaxed) == 1));
    }

    meet(&pool);
}

#[test]
fn launches_wait_for_each_other() {
    let pool = Pool::new();
    let open = AtomicUsize::new(0);

    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..500 {
                    let own = AtomicUsize::new(0);
                    pool.run(16, &|_| {
                        if own.fetch_add(1, Ordering::SeqCst) == 0 {
                            assert_eq!(open.fetch_add(1, Ordering::SeqCst), 0);
                        }
                        if own.fetch_add(1 << 16, Ordering::SeqCst) >> 16 == 15 {
                            open.fetch_sub(1, Ordering::SeqCst);
                        }
                    });
                }
            });
        }
    });
}

/// A panic reaches the caller from any thread, and the pool works on after it.
#[test]
fn panics_reach_the_caller() {
    let pool = Pool::new();

    // Each thread has one of the chunks, so exactly one of them panics.
    let all = Barrier::new(pool.threads());
    let caller = thread::current().id();

    for on_caller in [true, false] {
        if !on_caller && pool.threads() == 1 {
            continue;
        }

        let first = AtomicUsize::new(0);
        let out = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.run(pool.threads(), &|_| {
                all.wait();

                let here = thread::current().id() == caller;
                if here == on_caller && first.fetch_add(1, Ordering::SeqCst) == 0 {
                    panic!("chunk");
                }
            })
        }));

        let thrown = out.expect_err("the panic is lost");
        assert_eq!(thrown.downcast_ref::<&str>(), Some(&"chunk"));

        meet(&pool);
    }
}
