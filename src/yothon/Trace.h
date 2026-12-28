//===- Trace.h - The kernel that is being built -----------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOTHON_TRACE_H
#define YOTHON_TRACE_H

#include "Graph.h"
#include <string>

namespace yothon {

/// The kernel that the body of a function adds operations to while Python runs
/// it. Only one is open at a time, as the calls in a body become a part of it.
struct Trace {
  /// The open kernel, or null.
  static inline Trace *Current = nullptr;

  Ref Dev;
  yo::Kernel K;

  /// Arrays that the body uses though they are no arguments. Those that come
  /// too late for an argument have a stand-in, and need another try.
  std::vector<std::pair<NodeRef, Tensor>> Captures;
  bool NeedsRetry = false;

  /// Whether the kernel has variables, after which there are no arguments.
  bool HasVariables = false;

  /// What the parameters of types and lengths stand for.
  std::vector<std::pair<Ref, Ref>> Bindings;

  /// Whether the kernel stores to each argument.
  std::vector<bool> IsWritten;

  /// Whether a condition was left that may still get another case.
  bool HasOpenIf = false;

  Trace(Ref Dev);
  ~Trace() { Current = nullptr; }
  Trace(const Trace &) = delete;
  Trace &operator=(const Trace &) = delete;

  /// Return the kernel, to which something is added.
  yo::Kernel getKernel() {
    if (std::exchange(HasOpenIf, false))
      K.endIf();
    return K;
  }

  /// Return the open kernel, or throw as \p What only works there.
  static Trace &get(const char *What) {
    if (!Current)
      fail(PyExc_RuntimeError, "%s only works in a kernel or a function", What);
    return *Current;
  }

  /// Return \p V as a value of the kernel.
  Tensor toTensor(const Value &V);

  /// Note that \p V is written, or throw if it is no memory.
  void setWritten(const Value &V);
};

} // namespace yothon

#endif // YOTHON_TRACE_H
