/* sort.h - Sorting and scans on a processor.

   Part of the Yo project, under the MIT License.
   SPDX-License-Identifier: MIT.  */

#ifndef YOTHON_SORT_H
#define YOTHON_SORT_H

#include "yo.h"

#ifdef __cplusplus
extern "C"
{
#endif

int sort (yo_type_t type, const void *in, void *out, size_t rows, size_t count,
          int wantplaces, int threads);

void scan (yo_type_t type, yo_binop_t op, const void *in, void *out,
           const int64_t dims[3], int threads);

#ifdef __cplusplus
}
#endif

#endif /* YOTHON_SORT_H */
