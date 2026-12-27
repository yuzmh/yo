//===- Error.cpp - The error of a thread ----------------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yopi/Support/Error.h"
#include "yopi/Context.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace yopi;

/// Longer texts are cut.
static thread_local char LastError[1024];

llvm::LogicalResult yopi::reportErrorV(const char *Format, va_list Args) {
  // The arguments may point into the old text.
  char Next[sizeof(LastError)];
  vsnprintf(Next, sizeof(Next), Format, Args);
  memcpy(LastError, Next, sizeof(LastError));
  return llvm::failure();
}

llvm::LogicalResult yopi::reportError(const char *Format, ...) {
  va_list Args;
  va_start(Args, Format);
  (void)reportErrorV(Format, Args);
  va_end(Args);
  return llvm::failure();
}

const char *yopi::getLastError() { return LastError; }

bool yopi::isFlagSet(const char *Name) {
  const char *Value = getenv(Name);
  return Value && *Value && strcmp(Value, "0") != 0;
}
