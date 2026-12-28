//===- Context.h - Devices, memory and errors -------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_CONTEXT_H
#define YO_CONTEXT_H

#include "yo/Compiler.h"
#include "yo/ElementType.h"
#include "yo/ListRef.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yo {

class Function;
class Kernel;

namespace detail {
struct BufferImpl;
struct ContextImpl;
} // namespace detail

/// The most dimensions of a tensor.
inline constexpr unsigned MaxRank = 8;

/// Return whether the length \p Size is one of Kernel::createDynamicSize, maybe
/// with a constant added. All others are known.
constexpr bool isDynamicSize(int64_t Size) {
  return Size > INT64_MIN && Size < -(int64_t(1) << 61);
}

/// Return the text of the last error of this thread, or "" if there was none.
/// The text is valid until the next error.
///
/// Functions that build values return a null value on errors, and accept one
/// where they take a value. So it is enough to check the result of
/// Kernel::compile, which fails with the first mistake of the kernel.
YO_ABI const char *getLastError();

/// Physical memory of a device. This is a handle: the memory belongs to the
/// context until release() or the end of the context.
class YO_ABI Buffer {
public:
  Buffer() = default;
  explicit Buffer(detail::BufferImpl *Impl) : Impl(Impl) {}

  explicit operator bool() const { return Impl; }
  bool operator==(Buffer B) const { return Impl == B.Impl; }
  bool operator!=(Buffer B) const { return Impl != B.Impl; }

  /// Copy getSize() bytes from \p Source to the buffer. The source can
  /// be reused after the call. Return true on success.
  bool write(const void *Source);

  /// Copy \p Size bytes from \p Source to the byte \p Offset and those after.
  bool write(const void *Source, size_t Offset, size_t Size);

  /// Wait for the launches so far, and copy getSize() bytes to \p
  /// Target. Return true on success.
  bool read(void *Target) const;

  /// Copy \p Size bytes, starting with the byte \p Offset, to \p Target.
  bool read(void *Target, size_t Offset, size_t Size) const;

  /// Copy all of \p Source, which has the same size and context, to this
  /// buffer. The host does not see the data.
  bool copy(Buffer Source);

  /// Copy \p Size bytes from the byte \p SourceOffset of \p Source to the byte
  /// \p Offset of this buffer. The two parts must not overlap.
  bool copy(Buffer Source, size_t SourceOffset, size_t Offset, size_t Size);

  /// Set all bytes to \p Byte.
  bool fill(uint8_t Byte);

  /// Return the elements \p First to \p First + \p Count - 1 of the first
  /// dimension as a buffer that shares the memory. The part has to begin at a
  /// multiple of 64 bytes. It must not be used after this buffer is released.
  [[nodiscard]] Buffer slice(int64_t First, int64_t Count) const;

  /// Return the type, the number of dimensions and the length of dimension \p
  /// I. They are invalid, -1 and -1 if there is none.
  ElementType getType() const;
  int getRank() const;
  int64_t getDim(int I) const;

  /// Return the lengths of all dimensions. The list lives as long as the
  /// buffer.
  ListRef<int64_t> getShape() const;

  /// Return the number of elements, or 0 for a null buffer.
  int64_t getNumElements() const;

  /// Return the size in bytes.
  size_t getSize() const;

  /// Return the memory, for access without a copy. It is null if the host
  /// cannot access the memory of the device.
  void *getData() const;
  template <typename T> T *getData() const {
    return static_cast<T *>(getData());
  }

  /// Return the address of the memory for the device, to use it with other
  /// libraries. On a GPU, the host cannot follow it.
  void *getDevicePointer() const;

  /// Free the memory. Launches that use it still finish. The context keeps the
  /// memory for new buffers of a similar size.
  void release();

  detail::BufferImpl *getImpl() const { return Impl; }

private:
  detail::BufferImpl *Impl = nullptr;
};

/// What a context may use.
struct ContextOptions {
  /// The most threads that run kernels on a processor, or 0 for no limit. There
  /// is one for each core, or as many as the variable YO_THREADS says.
  unsigned NumThreads = 0;

  /// Whether compiled kernels are kept on disk for later processes.
  bool UseDiskCache = true;
};

/// What is known about a device. Unknown numbers are 0.
struct DeviceInfo {
  /// The name of the product, and the one that compilers use, as "gfx1032".
  std::string Name;
  std::string Chip;

  bool IsGPU = false;

  /// The cores that run a kernel, which are the compute units of a GPU.
  unsigned NumCores = 0;

  /// The bits of a vector, or those of all work items that a GPU runs in step.
  unsigned VectorBits = 0;

  /// The bytes of the caches, and of all memory.
  size_t L1Bytes = 0;
  size_t L2Bytes = 0;
  size_t L3Bytes = 0;
  size_t MemoryBytes = 0;
};

/// Return how many devices of the kind \p Kind there are, "cpu" or "rocm".
YO_ABI unsigned getNumDevices(const char *Kind);

/// A device with everything that belongs to it: functions, kernels, buffers and
/// compiled code. Only one thread may use a context at a time.
class YO_ABI Context {
public:
  /// Open the device \p Name, which is "cpu", or "rocm" or "rocm:N" for GPU
  /// number N of AMD. Return null if the device cannot be used.
  [[nodiscard]] static std::unique_ptr<Context>
  create(const char *Name, const ContextOptions &Options = {});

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

  /// Use the memory \p Memory of the caller as a buffer, without a copy. It has
  /// to be aligned to 64 bytes, has to outlive the buffer, and is not freed.
  /// For a GPU, it is an address of the device.
  [[nodiscard]] Buffer wrapMemory(ElementType Ty, ListRef<int64_t> Shape,
                                  void *Memory);

  /// Return the kernel that Kernel::save wrote to \p Bytes, which is ready to
  /// run. This fails for another kind of device or version of Yo. The bytes
  /// contain code, so they must come from a source that you trust.
  Kernel loadKernel(ListRef<char> Bytes);

  /// Wait until all launches have finished. Return false if one of them failed.
  bool wait();

  /// Return whether all launches have finished, without waiting.
  bool isIdle() const;

  /// Give memory that is kept for new buffers and launches back to the system.
  void trim();

  /// Return what is known about the device.
  DeviceInfo getDevice() const;

  /// Return whether the device can compute with elements of type \p Ty, or
  /// convert them if they are small floats. All devices store all types.
  bool supports(ElementType Ty) const;

  /// Return the hipStream_t that all work of a GPU goes through, to add work of
  /// other libraries in between. It is null on a processor.
  void *getNativeQueue() const;

  detail::ContextImpl &getImpl() const { return *Impl; }

private:
  explicit Context(std::unique_ptr<detail::ContextImpl> Impl);

  std::unique_ptr<detail::ContextImpl> Impl;
};

} // namespace yo

#endif // YO_CONTEXT_H
