/* The cache on disk.
   SPDX-License-Identifier: MIT

   Compiled kernels are plain files in the folder .yopi of the user, or in
   $YOPI_HOME.  The name of a file is the key of its kernel, which has 32
   hexadecimal digits.  YOPI_CACHE=0 turns the cache off.  */

#ifndef YO_CACHE_H
#define YO_CACHE_H

#include <optional>
#include <string>
#include <vector>

#include "llvm/ADT/ArrayRef.h"

namespace yo {

/* Return the bytes that were saved for KEY, if there are any and they are not
   damaged.  */
std::optional<std::vector<char>> loadcache(const std::string &key);

/* Save DATA for KEY.  Problems are not reported, as the kernel works without
   the cache.  */
void savecache(const std::string &key, llvm::ArrayRef<char> data);

} // namespace yo

#endif /* YO_CACHE_H */
