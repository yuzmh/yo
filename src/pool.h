/* Threads that share the work of a step.
   SPDX-License-Identifier: MIT  */

#ifndef YO_POOL_H
#define YO_POOL_H

#include <cstdint>

namespace yo {

/* A compiled step.  It does the units of work from FIRST to before LAST.  */
using StepCode = void(void *const *slots, const int64_t *numbers, int64_t first,
                      int64_t last);

/* Run all UNITS units of STEP on all cores, and return when they are done.  */
void share(StepCode *step, void *const *slots, const int64_t *numbers,
           int64_t units);

} // namespace yo

#endif /* YO_POOL_H */
