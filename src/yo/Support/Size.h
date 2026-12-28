//===- Size.h - Lengths that only a launch knows ----------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A length is a number. If it is positive, it is known. Numbers around
// UnknownBase + I * UnknownStep stand for the unknown length I plus a constant,
// so that adding constants to lengths works for both.
//
//===----------------------------------------------------------------------===//

#ifndef YO_SUPPORT_SIZE_H
#define YO_SUPPORT_SIZE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include <cstdint>

namespace yo {

constexpr int64_t UnknownStep = int64_t(1) << 40;
constexpr int64_t UnknownBase = -(int64_t(1) << 62);
constexpr unsigned MaxUnknownSizes = 1 << 16;

/// Return the unknown length number \p I.
constexpr int64_t getUnknownSize(unsigned I) {
  return UnknownBase + int64_t(I) * UnknownStep;
}

/// Return whether \p Size stands for an unknown length plus a constant.
constexpr bool isUnknownSize(int64_t Size) {
  return Size >= UnknownBase - UnknownStep / 2 &&
         Size < getUnknownSize(MaxUnknownSizes) - UnknownStep / 2;
}

inline bool hasUnknownSize(llvm::ArrayRef<int64_t> Shape) {
  return llvm::any_of(Shape, isUnknownSize);
}

/// Return the number of the unknown length in \p Size.
constexpr unsigned getUnknownNumber(int64_t Size) {
  return unsigned((Size - UnknownBase + UnknownStep / 2) / UnknownStep);
}

/// Return the constant in \p Size.
constexpr int64_t getUnknownOffset(int64_t Size) {
  return Size - getUnknownSize(getUnknownNumber(Size));
}

/// Return the length that \p Size is if the unknown lengths are \p Known.
inline int64_t getActualSize(int64_t Size, llvm::ArrayRef<int64_t> Known) {
  return isUnknownSize(Size)
             ? Known[getUnknownNumber(Size)] + getUnknownOffset(Size)
             : Size;
}

} // namespace yo

#endif // YO_SUPPORT_SIZE_H
