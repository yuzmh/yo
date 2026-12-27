//===- ThreadPool.h - Threads that share a step -----------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_RUNTIME_THREADPOOL_H
#define YO_RUNTIME_THREADPOOL_H

#include <cstdint>

namespace yo {

/// A compiled step. It does the units of work from \p First to before \p Last.
using StepFn = void(void *const *Slots, const int64_t *Numbers, int64_t First,
                    int64_t Last);

/// Run all \p Units units of \p Step, and return when they are done. They take
/// about \p Work nanoseconds on one thread, and run on all cores if it pays.
void runInParallel(StepFn *Step, void *const *Slots, const int64_t *Numbers,
                   int64_t Units, int64_t Work, unsigned NumThreads);

} // namespace yo

#endif // YO_RUNTIME_THREADPOOL_H
