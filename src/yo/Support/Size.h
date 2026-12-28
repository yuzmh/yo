//===- Size.h - Lengths that only a launch knows ----------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A length is a number. If it is positive, it is known. Numbers around
// DynamicBase + I * DynamicStep stand for the dynamic length I plus a constant,
// so that adding constants to lengths works for both.
//
//===----------------------------------------------------------------------===//

#ifndef YO_SUPPORT_SIZE_H
#define YO_SUPPORT_SIZE_H

#include "yo/Context.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include <cstdint>

namespace yo {

constexpr int64_t DynamicStep = int64_t(1) << 40;
constexpr int64_t DynamicBase = -(int64_t(1) << 62);
constexpr unsigned MaxDynamicSizes = 1 << 16;

/// Return the dynamic length number \p I.
constexpr int64_t getDynamicSize(unsigned I) {
  return DynamicBase + int64_t(I) * DynamicStep;
}

inline bool hasDynamicSize(llvm::ArrayRef<int64_t> Shape) {
  return llvm::any_of(Shape, isDynamicSize);
}

/// Return the number of the dynamic length in \p Size.
constexpr unsigned getDynamicNumber(int64_t Size) {
  return unsigned((Size - DynamicBase + DynamicStep / 2) / DynamicStep);
}

/// Return the constant in \p Size.
constexpr int64_t getDynamicOffset(int64_t Size) {
  return Size - getDynamicSize(getDynamicNumber(Size));
}

/// Return the length that \p Size is if the dynamic lengths are \p Known.
inline int64_t getActualSize(int64_t Size, llvm::ArrayRef<int64_t> Known) {
  return isDynamicSize(Size)
             ? Known[getDynamicNumber(Size)] + getDynamicOffset(Size)
             : Size;
}

} // namespace yo

#endif // YO_SUPPORT_SIZE_H
