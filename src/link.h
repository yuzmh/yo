/* From an object file to a file that HIP loads.
   SPDX-License-Identifier: MIT  */

#ifndef YO_LINK_H
#define YO_LINK_H

#include <string>
#include <vector>

#include "llvm/ADT/ArrayRef.h"

namespace yo {

/* Link OBJECT for CHIP, a name like "gfx1032" or "gfx90a:sramecc+:xnack-", and
   set IMAGE to the result.  Return 0 or -1.  */
int link(llvm::ArrayRef<char> object, const std::string &chip,
         std::vector<char> &image);

} // namespace yo

#endif /* YO_LINK_H */
