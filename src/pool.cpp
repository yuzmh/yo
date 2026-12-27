/* Threads that share the work of a step.
   SPDX-License-Identifier: MIT

   There is one thread for each core, and the caller is one of them.  A thread
   takes the next unit of work from a common counter, so that a slow one gets
   less.  Between steps, threads wait actively for a moment, and then sleep.

   The caller only waits for units, and not for threads: one that is still
   asleep when all units are taken does not matter.  */

#include "pool.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>

#include "host.h"

#include "llvm/Support/thread.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

namespace yo {

namespace {

/* How long a thread looks for new work before it sleeps.  */
constexpr std::chrono::microseconds patience(100);

/* Steps have temporary memory on the stack, for which the threads of some
   systems have too little.  */
constexpr std::optional<unsigned> stacksize = 8 << 20;

/* The threads and their job.  Parts that different threads write are in cache
   lines of their own.  */
struct Pool {
    /* The number of the job in the upper half, and how many of its units nobody
       has taken yet in the lower one.  A thread that takes a unit of a job by
       its number knows that the rest of the job is what it has read: the caller
       changes the job only when no unit is left.  */
    alignas(64) std::atomic<uint64_t> ticket{0};

    /* The number of units that are not done yet.  */
    alignas(64) std::atomic<uint32_t> left{0};

    /* The job.  */
    alignas(64) std::atomic<StepCode *> step{nullptr};
    std::atomic<void *const *> slots{nullptr};
    std::atomic<const int64_t *> numbers{nullptr};
    std::atomic<uint32_t> units{0};

    /* What rarely changes.  */
    alignas(64) std::atomic<int> asleep{0};
    std::mutex caller;
    std::mutex lock;
    std::condition_variable wake;
    unsigned threads;

    Pool();

    uint32_t number() const { return uint32_t(ticket.load() >> 32); }

    void help(uint32_t number);
    void work();
    void run(StepCode *f, void *const *pointers, const int64_t *scalars,
             uint32_t count);
};

/* Tell the processor that this thread only waits.  */
void relax()
{
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(_M_ARM64)
    __yield();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#endif
}

/* Wait actively until DONE returns true, but not for long.  Return whether it
   did.  */
template <class Test>
bool watch(Test done)
{
    auto end = std::chrono::steady_clock::now() + patience;

    do {
        for (int i = 0; i < 64; i++) {
            if (done())
                return true;
            relax();
        }
    } while (std::chrono::steady_clock::now() < end);

    return false;
}

Pool::Pool() : threads(countcores())
{
    /* Nobody waits for the threads at the end of the process.  */
    for (unsigned i = 1; i < threads; i++)
        llvm::thread(stacksize, [this] { work(); }).detach();
}

/* Take units of job NUMBER and run them until none is left.  */
void Pool::help(uint32_t number)
{
    StepCode *f = step.load(std::memory_order_relaxed);
    void *const *pointers = slots.load(std::memory_order_relaxed);
    const int64_t *scalars = numbers.load(std::memory_order_relaxed);
    uint32_t count = units.load(std::memory_order_relaxed);
    uint64_t now = ticket.load(std::memory_order_acquire);

    while (now >> 32 == number && uint32_t(now)) {
        if (!ticket.compare_exchange_weak(now, now - 1,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire))
            continue;

        int64_t unit = count - uint32_t(now);
        f(pointers, scalars, unit, unit + 1);
        left.fetch_sub(1, std::memory_order_release);
        now = ticket.load(std::memory_order_acquire);
    }
}

/* Help with all jobs, forever.  */
void Pool::work()
{
    uint32_t last = 0;
    auto isnew = [&] { return number() != last; };

    for (;;) {
        if (!watch(isnew)) {
            std::unique_lock<std::mutex> hold(lock);
            asleep++;
            wake.wait(hold, isnew);
            asleep--;
        }

        last = number();
        help(last);
    }
}

/* Run a job of COUNT units.  Only one thread may do this at a time.  */
void Pool::run(StepCode *f, void *const *pointers, const int64_t *scalars,
               uint32_t count)
{
    uint32_t next = number() + 1;

    step.store(f, std::memory_order_relaxed);
    slots.store(pointers, std::memory_order_relaxed);
    numbers.store(scalars, std::memory_order_relaxed);
    units.store(count, std::memory_order_relaxed);
    left.store(count, std::memory_order_relaxed);
    ticket.store(uint64_t(next) << 32 | count);

    /* A thread first counts itself as asleep and then looks at the ticket, so
       one of the two sees the other.  The lock makes sure that it already waits
       for the signal.  */
    if (asleep.load()) {
        lock.lock();
        lock.unlock();
        wake.notify_all();
    }

    help(next);

    /* If there are more threads than free cores, the last unit may belong to
       one that does not run.  */
    while (!watch([&] { return !left.load(std::memory_order_acquire); }))
        std::this_thread::yield();
}

} // namespace

void share(StepCode *step, void *const *slots, const int64_t *numbers,
           int64_t units)
{
    /* This is never freed, as the threads use it until the process ends.  */
    static Pool &pool = *new Pool;

    /* If another thread uses the pool, this one does its work alone.  */
    std::unique_lock<std::mutex> hold(pool.caller, std::defer_lock);
    if (units < 2 || units > UINT32_MAX || pool.threads < 2 || !hold.try_lock())
        return step(slots, numbers, 0, units);

    pool.run(step, slots, numbers, uint32_t(units));
}

} // namespace yo
