//===- ThreadPool.cpp - Threads that share a step -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// There is one thread for each core, and the caller is one of them. A thread
// begins with units of its own and then helps the others, so that a slow one
// gets less. Between steps, threads wait actively for a moment, and then sleep.
//
// The caller only waits for units, and not for threads: one that is still
// asleep when all units are taken does not matter.
//
//===----------------------------------------------------------------------===//

#include "yo/Runtime/ThreadPool.h"
#include "yo/Support/Host.h"
#include "llvm/Support/thread.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

namespace yo {

namespace {

/// How many microseconds a thread looks for new work before it sleeps.
constexpr uint64_t Patience = 100;

/// Return a time in ticks, of which TicksPerMicrosecond is about the number in
/// a microsecond. The clocks of some systems take longer to read than a small
/// step runs, so this is the counter of the processor.
#if defined(__x86_64__) || defined(_M_X64)
constexpr uint64_t TicksPerMicrosecond = 3000;
uint64_t getTicks() { return __rdtsc(); }
#else
constexpr uint64_t TicksPerMicrosecond = 1000;
uint64_t getTicks() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}
#endif

/// Steps have temporary memory on the stack, for which the threads of some
/// systems have too little.
constexpr std::optional<unsigned> StackSize = 8 << 20;

/// The most units of a job.
constexpr int64_t MaxUnits = (1 << 20) - 1;

/// The units of one thread that nobody has taken yet, with the number of the
/// job. The thread itself takes them from the front, and others from the back.
struct UnitRange {
  uint64_t Number : 24, First : 20, Last : 20;
};

/// The threads and their job. Each thread begins with units of its own, which
/// are the same whenever a step runs again, so that it finds their memory in
/// its caches. Then it helps the others. Parts that different threads write are
/// in cache lines of their own.
class ThreadPool {
public:
  ThreadPool();

  unsigned getNumThreads() const { return NumThreads; }

  /// Run a job of \p Count units with at most \p Most threads. Only one thread
  /// may do this at a time.
  void run(StepFn *F, void *const *Pointers, const int64_t *Scalars,
           uint32_t Count, unsigned Most);

  std::mutex Caller;

private:
  struct alignas(64) Share {
    std::atomic<UnitRange> Units{UnitRange{0, 0, 0}};
  };

  /// The job, which only changes when no units are left.
  alignas(64) std::atomic<uint32_t> Number{0};
  std::atomic<StepFn *> Step{nullptr};
  std::atomic<void *const *> Slots{nullptr};
  std::atomic<const int64_t *> Numbers{nullptr};

  /// The number of threads that work on the job.
  std::atomic<unsigned> Helpers{0};

  /// The number of units that are not done yet.
  alignas(64) std::atomic<uint32_t> Left{0};

  /// What rarely changes.
  alignas(64) std::atomic<int> Asleep{0};
  unsigned NumThreads;
  std::unique_ptr<Share[]> Shares;
  std::mutex Lock;
  std::condition_variable Wake;

  bool waitForOthers(uint32_t Job) const;
  void help(uint32_t Job, unsigned Me);
  void work(unsigned Me);
};

/// Tell the processor that this thread only waits.
void relax() {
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
template <class Test> bool watch(Test Done) {
  uint64_t Start = getTicks();
  do {
    for (int I = 0; I < 16; ++I) {
      if (Done())
        return true;
      relax();
    }
  } while (getTicks() - Start < Patience * TicksPerMicrosecond);
  return false;
}

ThreadPool::ThreadPool()
    : NumThreads(getNumCores()), Shares(new Share[NumThreads]) {
  // Nobody waits for the threads at the end of the process.
  for (unsigned I = 1; I < NumThreads; ++I)
    llvm::thread(StackSize, [this, I] { work(I); }).detach();
}

/// Wait for about a microsecond, or until all units of \p Job are taken. Return
/// whether they are.
bool ThreadPool::waitForOthers(uint32_t Job) const {
  constexpr int Rounds = 48;
  for (int Round = 0; Round < Rounds; ++Round) {
    bool Some = false;
    for (unsigned I = 0; I < NumThreads && !Some; ++I) {
      UnitRange Now = Shares[I].Units.load(std::memory_order_relaxed);
      Some = Now.Number == Job && Now.First < Now.Last;
    }
    if (!Some)
      return true;
    relax();
  }
  return false;
}

/// Take units of the job \p Job and run them until none is left.
void ThreadPool::help(uint32_t Job, unsigned Me) {
  // These may belong to a later job already. But then the shares have its
  // number, and this thread gets nothing.
  StepFn *F = Step.load(std::memory_order_relaxed);
  void *const *Pointers = Slots.load(std::memory_order_relaxed);
  const int64_t *Scalars = Numbers.load(std::memory_order_relaxed);
  uint32_t Done = 0;

  for (unsigned I = 0; I < NumThreads; ++I) {
    // The others are likely to begin in a moment, and have their memory in
    // their caches.
    if (I == 1 && waitForOthers(Job))
      break;
    std::atomic<UnitRange> &Units = Shares[(Me + I) % NumThreads].Units;
    UnitRange Now = Units.load(std::memory_order_acquire);

    while (Now.Number == Job && Now.First < Now.Last) {
      UnitRange Next = Now;
      int64_t Unit = I ? --Next.Last : Next.First++;
      if (!Units.compare_exchange_weak(Now, Next, std::memory_order_acq_rel,
                                       std::memory_order_acquire))
        continue;
      F(Pointers, Scalars, Unit, Unit + 1);
      ++Done;
      Now = Units.load(std::memory_order_acquire);
    }
  }
  if (Done)
    Left.fetch_sub(Done, std::memory_order_release);
}

/// Help with all jobs, forever.
void ThreadPool::work(unsigned Me) {
  uint32_t Last = 0;
  auto IsNew = [&] { return Number.load() != Last; };

  for (;;) {
    if (!watch(IsNew)) {
      std::unique_lock<std::mutex> Hold(Lock);
      ++Asleep;
      Wake.wait(Hold, IsNew);
      --Asleep;
    }
    Last = Number.load();
    if (Me < Helpers.load(std::memory_order_relaxed))
      help(Last, Me);
  }
}

void ThreadPool::run(StepFn *F, void *const *Pointers, const int64_t *Scalars,
                     uint32_t Count, unsigned Most) {
  uint32_t Job = (Number.load(std::memory_order_relaxed) + 1) & 0xffffff;

  Step.store(F, std::memory_order_relaxed);
  Slots.store(Pointers, std::memory_order_relaxed);
  Numbers.store(Scalars, std::memory_order_relaxed);
  Left.store(Count, std::memory_order_relaxed);
  uint64_t Active = std::min(Most, NumThreads);
  Helpers.store(unsigned(Active), std::memory_order_relaxed);
  for (uint64_t I = 0; I < NumThreads; ++I)
    Shares[I].Units.store(UnitRange{Job, Count * std::min(I, Active) / Active,
                                    Count * std::min(I + 1, Active) / Active},
                          std::memory_order_release);
  Number.store(Job);

  // A thread first counts itself as asleep and then looks at the number, so one
  // of the two sees the other. The lock makes sure that it already waits for
  // the signal.
  if (Asleep.load()) {
    Lock.lock();
    Lock.unlock();
    Wake.notify_all();
  }

  help(Job, 0);

  // If there are more threads than free cores, the last unit may belong to one
  // that does not run.
  while (!watch([&] { return !Left.load(std::memory_order_acquire); }))
    std::this_thread::yield();
}

/// The pool, which is never freed, as the threads use it until the process
/// ends.
ThreadPool &getPool() {
  static ThreadPool &Pool = *new ThreadPool;
  return Pool;
}

/// Return whether it pays to give a step of \p Work nanoseconds to other
/// threads.
bool isWorthThreads(int64_t Work) {
  // Waking them takes about 10 microseconds.
  if (Work >= 10000)
    return true;
  if (Work < 2000)
    return false;

  // Several such steps in a row keep them awake.
  thread_local uint64_t Before = 0;
  thread_local unsigned InRow = 0;
  uint64_t Now = getTicks();
  InRow = Now - Before < Patience / 2 * TicksPerMicrosecond ? InRow + 1 : 0;
  Before = Now;
  return InRow >= 4;
}

} // namespace

void runInParallel(StepFn *Step, void *const *Slots, const int64_t *Numbers,
                   int64_t Units, int64_t Work, unsigned NumThreads) {
  if (NumThreads < 2 || Units < 2 || Units > MaxUnits || !isWorthThreads(Work))
    return Step(Slots, Numbers, 0, Units);

  // If another thread uses the pool, this one does its work alone.
  ThreadPool &Pool = getPool();
  std::unique_lock<std::mutex> Hold(Pool.Caller, std::defer_lock);
  if (Pool.getNumThreads() < 2 || !Hold.try_lock())
    return Step(Slots, Numbers, 0, Units);
  Pool.run(Step, Slots, Numbers, uint32_t(Units), NumThreads);
}

} // namespace yo
