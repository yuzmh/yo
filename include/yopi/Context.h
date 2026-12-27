//===- Context.h - Devices, memory and errors -------------------*- C++ -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_CONTEXT_H
#define YOPI_CONTEXT_H

#include "yopi/Compiler.h"
#include "yopi/ElementType.h"
#include "yopi/ListRef.h"
#include <cstddef>
#include <memory>

namespace yopi {

class Function;
class Kernel;

namespace detail {
struct BufferImpl;
struct ContextImpl;
} // namespace detail

/// The most dimensions of a tensor.
inline constexpr unsigned MaxRank = 8;

/// Return the text of the last error of this thread, or "" if there was none.
/// The text is valid until the next error.
///
/// Functions that build values return a null value on errors, and accept one
/// where they take a value. So it is enough to check the result of
/// Kernel::compile, which fails with the first mistake of the kernel.
YOPI_ABI const char *getLastError();

/// Physical memory of a device. This is a handle: the memory belongs to the
/// context until release() or the end of the context.
class YOPI_ABI Buffer {
public:
  Buffer() = default;
  explicit Buffer(detail::BufferImpl *Impl) : Impl(Impl) {}

  explicit operator bool() const { return Impl; }
  bool operator==(Buffer B) const { return Impl == B.Impl; }
  bool operator!=(Buffer B) const { return Impl != B.Impl; }

  /// Copy getSize() bytes from \p Source to the buffer. The source can be
  /// reused after the call. Return true on success.
  bool write(const void *Source);

  /// Wait for the launches so far, and copy getSize() bytes to \p Target.
  /// Return true on success.
  bool read(void *Target) const;

  /// Return the size in bytes.
  size_t getSize() const;

  /// Return the memory, for access without a copy. It is null if the host
  /// cannot access the memory of the device.
  void *getData() const;
  template <typename T> T *getData() const {
    return static_cast<T *>(getData());
  }

  /// Free the memory. Launches that use it still finish. The context keeps the
  /// memory for new buffers of a similar size.
  void release();

  detail::BufferImpl *getImpl() const { return Impl; }

private:
  detail::BufferImpl *Impl = nullptr;
};

/// A device with everything that belongs to it: functions, kernels, buffers and
/// compiled code. Only one thread may use a context at a time.
class YOPI_ABI Context {
public:
  /// Open the device \p Name, which is "cpu", or "rocm" or "rocm:N" for GPU
  /// number N of AMD. Return null if the device cannot be used.
  [[nodiscard]] static std::unique_ptr<Context> create(const char *Name);

  /// Wait for all launches, and free everything.
  ~Context();
  Context(const Context &) = delete;
  Context &operator=(const Context &) = delete;

  /// Begin a new function or kernel.
  Function createFunction();
  Kernel createKernel();

  /// Return new memory on the device, or a null buffer if there is not enough.
  /// Its elements have no certain value. They lie in the order of rows without
  /// gaps, and the memory is aligned to 64 bytes.
  [[nodiscard]] Buffer createBuffer(ElementType Ty, ListRef<int64_t> Shape);

  /// Wait until all launches have finished. Return false if one of them failed.
  bool wait();

  detail::ContextImpl &getImpl() const { return *Impl; }

private:
  explicit Context(std::unique_ptr<detail::ContextImpl> Impl);

  std::unique_ptr<detail::ContextImpl> Impl;
};

} // namespace yopi

#endif // YOPI_CONTEXT_H
