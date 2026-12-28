/* pool.c - Threads that share a step.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT

   Each thread begins with units of its own, which are the same whenever a step
   runs again, so that it finds their memory in its caches.  Then it helps the
   others, so that a thread that the system interrupts gets less.  Between
   steps, threads wait actively for a moment, and then sleep.

   The caller only waits for units, and not for threads: one that is still
   asleep when all units are taken does not matter.  */

#include "core.h"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>

#ifdef __x86_64__
#include <immintrin.h>
#endif

/* How many microseconds a thread looks for new work before it sleeps.  */
#define patience 100

/* The clocks of some systems take longer to read than a small step runs, so
   this is the counter of the processor, with about so many ticks in a
   microsecond.  */
#ifdef __x86_64__
#define ticksperus 3000
#define ticks() __rdtsc ()
#define relax() _mm_pause ()
#else
#define ticksperus 1000

/* Return the time in nanoseconds.  */
static uint64_t
ticks (void)
{
    struct timespec now;

    clock_gettime (CLOCK_MONOTONIC, &now);

    return now.tv_sec * UINT64_C (1000000000) + now.tv_nsec;
}
#ifdef __aarch64__
#define relax() __asm__ volatile ("yield")
#else
#define relax() (void)0
#endif
#endif

/* The units of one thread that nobody has taken yet, with the number of the
   job: 24 bits for that, and 20 each for the first unit and the one after the
   last.  The thread itself takes them from the front, and others from the
   back.  */
#define mostunits ((1 << 20) - 1)
#define range(job, first, last) ((job) << 40 | (first) << 20 | (last))
#define jobof(r) ((r) >> 40)
#define firstof(r) ((r) >> 20 & mostunits)
#define lastof(r) ((r) & mostunits)

/* What different threads write is in cache lines of its own.  */
struct share
{
    _Alignas (64) _Atomic uint64_t units;
};

typedef struct share share_t;

/* The job, which only changes when no units are left.  */
static struct
{
    _Alignas (64) _Atomic uint64_t number;
    _Atomic (yo_step_t) step;
    _Atomic (void *const *) slots;
    _Atomic (const int64_t *) nums;
    _Atomic unsigned helpers;

    _Alignas (64) _Atomic uint32_t left; /* Units that are not done yet.  */

    _Alignas (64) _Atomic int asleep; /* What rarely changes.  */
    unsigned nthreads;
    share_t *shares;
} pool;

static pthread_once_t once = PTHREAD_ONCE_INIT;
static pthread_mutex_t caller = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t wake = PTHREAD_COND_INITIALIZER;

/* Wait for about a microsecond, or until all units of JOB are taken.  Return
   whether they are.  */
static bool
waitforothers (uint64_t job)
{
    for (int round = 0; round < 48; round++)
    {
        bool some = false;

        for (unsigned i = 0; i < pool.nthreads && !some; i++)
        {
            uint64_t now = atomic_load_explicit (&pool.shares[i].units,
                                                 memory_order_relaxed);

            some = jobof (now) == job && firstof (now) < lastof (now);
        }

        if (!some)
            return true;

        relax ();
    }

    return false;
}

/* Take units of JOB and run them until none is left.  */
static void
help (uint64_t job, unsigned me)
{
    /* These may belong to a later job already.  But then the shares have its
       number, and this thread gets nothing.  */
    yo_step_t step = atomic_load_explicit (&pool.step, memory_order_relaxed);

    void *const *slots
        = atomic_load_explicit (&pool.slots, memory_order_relaxed);

    const int64_t *nums
        = atomic_load_explicit (&pool.nums, memory_order_relaxed);

    uint32_t done = 0;

    for (unsigned i = 0; i < pool.nthreads; i++)
    {
        /* The others are likely to begin in a moment, and have their memory in
           their caches.  */
        if (i == 1 && waitforothers (job))
            break;

        _Atomic uint64_t *units = &pool.shares[(me + i) % pool.nthreads].units;
        uint64_t now = atomic_load_explicit (units, memory_order_acquire);

        while (jobof (now) == job && firstof (now) < lastof (now))
        {
            /* One less at the back, or one more at the front.  */
            uint64_t next = i ? now - 1 : now + (1 << 20);

            if (!atomic_compare_exchange_weak_explicit (units, &now, next,
                                                        memory_order_acq_rel,
                                                        memory_order_acquire))
                continue;

            int64_t unit = i ? lastof (next) : firstof (now);

            step (slots, nums, unit, unit + 1);
            done++;
            now = atomic_load_explicit (units, memory_order_acquire);
        }
    }

    if (done)
        atomic_fetch_sub_explicit (&pool.left, done, memory_order_release);
}

/* Return whether there is a job after LAST.  */
static bool
hasjob (uint64_t last)
{
    return atomic_load (&pool.number) != last;
}

/* Return whether all units are done.  The number does not matter.  */
static bool
isdone (uint64_t last)
{
    return !atomic_load_explicit (&pool.left, memory_order_acquire);
}

/* Wait actively for ISTRUE (LAST), but not for long.  Return whether it became
   true.  */
static inline bool
watch (bool (*istrue) (uint64_t last), uint64_t last)
{
    uint64_t start = ticks ();

    do
        for (int i = 0; i < 16; i++)
        {
            if (istrue (last))
                return true;

            relax ();
        }

    while (ticks () - start < patience * ticksperus);

    return false;
}

/* Help with all jobs, forever.  */
static void *
work (void *arg)
{
    share_t *own = arg;
    unsigned me = own - pool.shares;
    uint64_t last = 0;

    for (;;)
    {
        if (!watch (hasjob, last))
        {
            pthread_mutex_lock (&lock);
            atomic_fetch_add (&pool.asleep, 1);

            while (atomic_load (&pool.number) == last)
                pthread_cond_wait (&wake, &lock);

            atomic_fetch_sub (&pool.asleep, 1);
            pthread_mutex_unlock (&lock);
        }

        last = atomic_load (&pool.number);

        if (me < atomic_load_explicit (&pool.helpers, memory_order_relaxed))
            help (last, me);
    }

    return NULL;
}

/* Start the threads, once for the whole process.  Without memory for them,
   the callers work alone.  */
static void
start (void)
{
    unsigned want = yo_numcores (), n = 1;
    pthread_attr_t attr;

    pool.shares = aligned_alloc (64, want * sizeof *pool.shares);

    if (!pool.shares || pthread_attr_init (&attr))
        return;

    for (unsigned i = 0; i < want; i++)
        atomic_init (&pool.shares[i].units, 0);

    /* Steps have temporary memory on the stack.  Nobody waits for the threads
       at the end of the process.  */
    pthread_attr_setstacksize (&attr, 8 << 20);
    pthread_attr_setdetachstate (&attr, PTHREAD_CREATE_DETACHED);
    pool.nthreads = want;

    for (; n < want; n++)
    {
        pthread_t thread;

        if (pthread_create (&thread, &attr, work, &pool.shares[n]))
            break;
    }

    pthread_attr_destroy (&attr);
}

/* Run a job of COUNT units with ACTIVE threads.  */
static void
run (yo_step_t step, void *const *slots, const int64_t *nums, uint64_t count,
     unsigned active)
{
    uint64_t job
        = (atomic_load_explicit (&pool.number, memory_order_relaxed) + 1)
          & 0xffffff;

    atomic_store_explicit (&pool.step, step, memory_order_relaxed);
    atomic_store_explicit (&pool.slots, slots, memory_order_relaxed);
    atomic_store_explicit (&pool.nums, nums, memory_order_relaxed);
    atomic_store_explicit (&pool.left, count, memory_order_relaxed);
    atomic_store_explicit (&pool.helpers, active, memory_order_relaxed);

    for (unsigned i = 0; i < pool.nthreads; i++)
    {
        uint64_t first = count * (i < active ? i : active) / active;
        uint64_t last = count * (i + 1 < active ? i + 1 : active) / active;

        atomic_store_explicit (&pool.shares[i].units, range (job, first, last),
                               memory_order_release);
    }

    atomic_store (&pool.number, job);

    /* A thread first counts itself as asleep and then looks at the number, so
       one of the two sees the other.  The lock makes sure that it already waits
       for the signal.  */
    if (atomic_load (&pool.asleep))
    {
        pthread_mutex_lock (&lock);
        pthread_mutex_unlock (&lock);
        pthread_cond_broadcast (&wake);
    }

    help (job, 0);

    /* If there are more threads than free cores, the last unit may belong to
       one that does not run.  */
    while (!watch (isdone, 0))
        sched_yield ();
}

/* Return whether it pays to give a step of WORK nanoseconds to others.  */
static bool
isworth (int64_t nanoseconds)
{
    /* Waking them takes about 10 microseconds.  */
    if (nanoseconds >= 10000)
        return true;

    if (nanoseconds < 2000)
        return false;

    /* Several such steps in a row keep them awake.  */
    static _Thread_local uint64_t before;
    static _Thread_local unsigned inrow;
    uint64_t now = ticks ();

    inrow = now - before < patience / 2 * ticksperus ? inrow + 1 : 0;
    before = now;

    return inrow >= 4;
}

void
yo_parallel (yo_step_t step, void *const *slots, const int64_t *nums,
             int64_t units, int64_t nanoseconds, unsigned most)
{
    if (most > 1 && units > 1 && units <= mostunits && isworth (nanoseconds))
    {
        pthread_once (&once, start);

        /* If another thread uses the pool, this one does its work alone.  */
        if (pool.nthreads > 1 && !pthread_mutex_trylock (&caller))
        {
            run (step, slots, nums, units,
                 most < pool.nthreads ? most : pool.nthreads);

            pthread_mutex_unlock (&caller);

            return;
        }
    }

    step (slots, nums, 0, units);
}
