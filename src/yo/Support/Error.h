//===- Error.h - The error of a thread --------------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_SUPPORT_ERROR_H
#define YO_SUPPORT_ERROR_H

#include "llvm/Support/Compiler.h"
#include "llvm/Support/LogicalResult.h"
#include <cstdarg>

namespace yo {

/// Set the text that getLastError returns, and return failure.
llvm::LogicalResult reportError(const char *Format, ...) LLVM_ATTRIBUTE_NOINLINE
    __attribute__((cold, format(printf, 1, 2)));
llvm::LogicalResult reportErrorV(const char *Format, va_list Args);

/// Return whether the environment variable \p Name is set to anything but "0".
bool isFlagSet(const char *Name);

} // namespace yo

#endif // YO_SUPPORT_ERROR_H
