//===- ThreadPool.cpp - Threads that share a step -------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// There is one thread for each core, and the caller is one of them. A thread
// takes the next unit of work from a common counter, so that a slow one gets
// less. Between steps, threads wait actively for a moment, and then sleep.
//
// The caller only waits for units, and not for threads: one that is still
// asleep when all units are taken does not matter.
//
//===----------------------------------------------------------------------===//

#include "yopi/Runtime/ThreadPool.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include "yopi/Support/Host.h"
#include "llvm/Support/thread.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

namespace yopi {

namespace {

/// How long a thread looks for new work before it sleeps.
constexpr std::chrono::microseconds Patience(100);

/// Steps have temporary memory on the stack, for which the threads of some
/// systems have too little.
constexpr std::optional<unsigned> StackSize = 8 << 20;

/// The threads and their job. Parts that different threads write are in cache
/// lines of their own.
struct ThreadPool {
    /// The number of the job in the upper half, and how many of its units nobody
    /// has taken yet in the lower one. A thread that takes a unit of a job by its
    /// number knows that the rest of the job is what it has read: the caller
    /// changes the job only when no unit is left.
    alignas(64) std::atomic<uint64_t> Ticket{0};

    /// The number of units that are not done yet.
    alignas(64) std::atomic<uint32_t> Left{0};

    /// The job.
    alignas(64) std::atomic<StepFn *> Step{nullptr};
    std::atomic<void *const *> Slots{nullptr};
    std::atomic<const int64_t *> Numbers{nullptr};
    std::atomic<uint32_t> Units{0};

    /// What rarely changes.
    alignas(64) std::atomic<int> Asleep{0};
    std::mutex Caller;
    std::mutex Lock;
    std::condition_variable Wake;
    unsigned Threads;

    ThreadPool();

    uint32_t number() const { return uint32_t(Ticket.load() >> 32); }

    void help(uint32_t Number);
    void work();
    void run(StepFn *F, void *const *Pointers, const int64_t *Scalars,
             uint32_t Count);
};

/// Tell the processor that this thread only waits.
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

/// Wait actively until \p Done returns true, but not for long. Return whether
/// it did.
template <class Test>
bool watch(Test Done)
{
    auto End = std::chrono::steady_clock::now() + Patience;

    do {
        for (int I = 0; I < 64; I++) {
            if (Done())
                return true;
            relax();
        }
    } while (std::chrono::steady_clock::now() < End);

    return false;
}

ThreadPool::ThreadPool() : Threads(getNumCores())
{
    // Nobody waits for the threads at the end of the process.
    for (unsigned I = 1; I < Threads; I++)
        llvm::thread(StackSize, [this] { work(); }).detach();
}

/// Take units of job \p Number and run them until none is left.
void ThreadPool::help(uint32_t Number)
{
    StepFn *F = Step.load(std::memory_order_relaxed);
    void *const *Pointers = Slots.load(std::memory_order_relaxed);
    const int64_t *Scalars = Numbers.load(std::memory_order_relaxed);
    uint32_t Count = Units.load(std::memory_order_relaxed);
    uint64_t Now = Ticket.load(std::memory_order_acquire);

    while (Now >> 32 == Number && uint32_t(Now)) {
        if (!Ticket.compare_exchange_weak(Now, Now - 1,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire))
            continue;

        int64_t Unit = Count - uint32_t(Now);
        F(Pointers, Scalars, Unit, Unit + 1);
        Left.fetch_sub(1, std::memory_order_release);
        Now = Ticket.load(std::memory_order_acquire);
    }
}

/// Help with all jobs, forever.
void ThreadPool::work()
{
    uint32_t Last = 0;
    auto IsNew = [&] { return number() != Last; };

    for (;;) {
        if (!watch(IsNew)) {
            std::unique_lock<std::mutex> Hold(Lock);
            Asleep++;
            Wake.wait(Hold, IsNew);
            Asleep--;
        }

        Last = number();
        help(Last);
    }
}

/// Run a job of \p Count units. Only one thread may do this at a time.
void ThreadPool::run(StepFn *F, void *const *Pointers, const int64_t *Scalars,
               uint32_t Count)
{
    uint32_t Next = number() + 1;

    Step.store(F, std::memory_order_relaxed);
    Slots.store(Pointers, std::memory_order_relaxed);
    Numbers.store(Scalars, std::memory_order_relaxed);
    Units.store(Count, std::memory_order_relaxed);
    Left.store(Count, std::memory_order_relaxed);
    Ticket.store(uint64_t(Next) << 32 | Count);

    // A thread first counts itself as asleep and then looks at the ticket, so one
    // of the two sees the other. The lock makes sure that it already waits for
    // the signal.
    if (Asleep.load()) {
        Lock.lock();
        Lock.unlock();
        Wake.notify_all();
    }

    help(Next);

    // If there are more threads than free cores, the last unit may belong to one
    // that does not run.
    while (!watch([&] { return !Left.load(std::memory_order_acquire); }))
        std::this_thread::yield();
}

} // namespace

void runInParallel(StepFn *Step, void *const *Slots, const int64_t *Numbers,
           int64_t Units)
{
    // This is never freed, as the threads use it until the process ends.
    static ThreadPool &Pool = *new ThreadPool;

    // If another thread uses the pool, this one does its work alone.
    std::unique_lock<std::mutex> Hold(Pool.Caller, std::defer_lock);
    if (Units < 2 || Units > UINT32_MAX || Pool.Threads < 2 || !Hold.try_lock())
        return Step(Slots, Numbers, 0, Units);

    Pool.run(Step, Slots, Numbers, uint32_t(Units));
}

} // namespace yopi
