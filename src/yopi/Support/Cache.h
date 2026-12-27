//===- Cache.h - The cache on disk ------------------------------*- C++ -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Compiled kernels are plain files in the folder .yopi of the user, or in
// $YOPI_HOME. The name of a file is the key of its kernel, which has 32
// hexadecimal digits. YOPI_CACHE=0 turns the cache off.
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_SUPPORT_CACHE_H
#define YOPI_SUPPORT_CACHE_H

#include <optional>
#include <string>
#include <vector>
#include "llvm/ADT/ArrayRef.h"

namespace yopi {

/// Return the bytes that were saved for \p Key, if there are any and they are
/// not damaged.
std::optional<std::vector<char>> loadFromCache(const std::string &Key);

/// Save \p Data for \p Key. Problems are not reported, as the kernel works
/// without the cache.
void saveToCache(const std::string &Key, llvm::ArrayRef<char> Data);

} // namespace yopi

#endif // YOPI_SUPPORT_CACHE_H
