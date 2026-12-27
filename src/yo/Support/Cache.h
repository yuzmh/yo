//===- Cache.h - The cache on disk ------------------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Compiled kernels are plain files in the folder .yo of the user, or in
// $YO_HOME. The name of a file is the key of its kernel, which has 32
// hexadecimal digits. YO_CACHE=0 turns the cache off.
//
//===----------------------------------------------------------------------===//

#ifndef YO_SUPPORT_CACHE_H
#define YO_SUPPORT_CACHE_H

#include "llvm/ADT/ArrayRef.h"
#include <optional>
#include <string>
#include <vector>

namespace yo {

/// Return the bytes that were saved for \p Key, if there are any and they are
/// not damaged.
std::optional<std::vector<char>> loadFromCache(const std::string &Key);

/// Save \p Data for \p Key. Problems are not reported, as the kernel works
/// without the cache.
void saveToCache(const std::string &Key, llvm::ArrayRef<char> Data);

} // namespace yo

#endif // YO_SUPPORT_CACHE_H
