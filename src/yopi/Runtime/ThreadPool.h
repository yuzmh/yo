//===- ThreadPool.h - Threads that share a step -----------------*- C++ -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_RUNTIME_THREADPOOL_H
#define YOPI_RUNTIME_THREADPOOL_H

#include <cstdint>

namespace yopi {

/// A compiled step. It does the units of work from \p First to before \p Last.
using StepFn = void(void *const *Slots, const int64_t *Numbers, int64_t First,
                      int64_t Last);

/// Run all \p Units units of \p Step on all cores, and return when they are
/// done.
void runInParallel(StepFn *Step, void *const *Slots, const int64_t *Numbers,
           int64_t Units);

} // namespace yopi

#endif // YOPI_RUNTIME_THREADPOOL_H
