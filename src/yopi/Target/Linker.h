//===- Linker.h - Objects for HIP -------------------------------*- C++ -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_TARGET_LINKER_H
#define YOPI_TARGET_LINKER_H

#include <string>
#include <vector>
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/LogicalResult.h"

namespace yopi {

/// Link \p Object for \p Chip, a name like "gfx1032" or
/// "gfx90a:sramecc+:xnack-", and set \p Image to the result. This can fail.
llvm::LogicalResult linkObject(llvm::ArrayRef<char> Object, const std::string &Chip,
         std::vector<char> &Image);

} // namespace yopi

#endif // YOPI_TARGET_LINKER_H
