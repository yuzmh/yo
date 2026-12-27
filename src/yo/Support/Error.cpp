//===- Error.cpp - The error of a thread ----------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Support/Error.h"
#include "yo/Context.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace yo;

/// Longer texts are cut.
static thread_local char LastError[1024];

llvm::LogicalResult yo::reportErrorV(const char *Format, va_list Args) {
  // The arguments may point into the old text.
  char Next[sizeof(LastError)];
  vsnprintf(Next, sizeof(Next), Format, Args);
  memcpy(LastError, Next, sizeof(LastError));
  return llvm::failure();
}

llvm::LogicalResult yo::reportError(const char *Format, ...) {
  va_list Args;
  va_start(Args, Format);
  (void)reportErrorV(Format, Args);
  va_end(Args);
  return llvm::failure();
}

const char *yo::getLastError() { return LastError; }

bool yo::isFlagSet(const char *Name) {
  const char *Value = getenv(Name);
  return Value && *Value && strcmp(Value, "0") != 0;
}
