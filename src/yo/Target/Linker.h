//===- Linker.h - Objects for HIP -------------------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_TARGET_LINKER_H
#define YO_TARGET_LINKER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/LogicalResult.h"
#include <string>
#include <vector>

namespace yo {

/// Link \p Objects for \p Chip, a name like "gfx1032" or
/// "gfx90a:sramecc+:xnack-", and set \p Image to the result. This can fail.
llvm::LogicalResult linkObjects(llvm::ArrayRef<std::vector<char>> Objects,
                                const std::string &Chip,
                                std::vector<char> &Image);

} // namespace yo

#endif // YO_TARGET_LINKER_H
