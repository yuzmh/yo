//===- Memory.h - The arguments of the reference loops ----------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_BENCH_MEMORY_H
#define YO_BENCH_MEMORY_H

#include <cstdint>

/// A pointer that becomes one to any type.
struct AnyPointer {
  void *Data;

  template <typename T> operator T *() const { return static_cast<T *>(Data); }
};

/// A loop of Loops.cpp, with the sizes \p N and the arguments \p P.
using LoopFn = void(const int64_t *N, const AnyPointer *P);

#endif // YO_BENCH_MEMORY_H
