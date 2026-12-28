//===- Device.h - Memory and launches of steps ------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#ifndef YO_RUNTIME_DEVICE_H
#define YO_RUNTIME_DEVICE_H

#include "yo/Context.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yo {

/// The work items of a group on a GPU. Only the last group has less.
constexpr int64_t GroupSize = 256;

/// What the compiler has to know about a device.
struct TargetInfo {
  bool IsGPU = false;

  std::string Triple;
  std::string CPU;
  std::string Features;

  /// The width of a vector in bits, and the number of vector registers.
  unsigned VectorBits = 0;
  unsigned NumRegisters = 0;

  /// Whether kernels can call the functions of libmvec, which are those of the
  /// C library for vectors.
  bool HasVectorMath = false;

  /// The bytes of the first two caches of a core.
  size_t L1Bytes = 0;
  size_t L2Bytes = 0;

  /// The bytes of the last cache, or 0 if it is not known.
  size_t L3Bytes = 0;

  /// The cores that share the work of a step.
  unsigned NumCores = 1;
};

/// The shape of a launch. A step has Units units of work, and unit Units - 1
/// may be smaller than the others. Work is about how many nanoseconds all of
/// them take on one thread.
struct StepExtent {
  int64_t Units;
  int64_t Work;
};

/// Loaded machine code.
struct LoadedCode {
  virtual ~LoadedCode() = default;
};

struct Device {
  TargetInfo Target;

  virtual ~Device() = default;

  /// Return \p Size bytes of memory, aligned to 64 bytes, or null.
  virtual void *allocate(size_t Size) = 0;
  virtual void release(void *Memory, size_t Size) = 0;

  /// Copy between the host and the device, or within the device. Copies and
  /// launches take effect in their order. This can fail.
  virtual llvm::LogicalResult write(void *To, const void *From,
                                    size_t Size) = 0;
  virtual llvm::LogicalResult read(void *To, const void *From, size_t Size) = 0;
  virtual llvm::LogicalResult copy(void *To, const void *From, size_t Size) = 0;

  /// Set \p Size bytes to \p Byte. This can fail.
  virtual llvm::LogicalResult fill(void *To, uint8_t Byte, size_t Size) = 0;

  /// Wait for all work. This fails if some of it failed.
  virtual llvm::LogicalResult wait() = 0;

  /// Return whether there is no work left.
  virtual bool isIdle() = 0;

  /// Give the memory that is kept for later back to the system.
  virtual void trim() = 0;

  /// Return what users can know about the device.
  virtual DeviceInfo getInfo() = 0;

  /// Return the queue of the driver, or null.
  virtual void *getNativeQueue() { return nullptr; }

  /// Load the files \p Objects with the functions \p Names. Return null on
  /// errors.
  virtual std::unique_ptr<LoadedCode>
  load(llvm::ArrayRef<std::vector<char>> Objects,
       llvm::ArrayRef<std::string> Names) = 0;

  /// Run function number \p Step of \p Code with the pointers and numbers.
  virtual llvm::LogicalResult run(LoadedCode &Code, unsigned Step,
                                  llvm::ArrayRef<void *> Pointers,
                                  llvm::ArrayRef<int64_t> Scalars,
                                  StepExtent Extent) = 0;
};

/// Open the processor with \p NumThreads threads, or one on each core for 0.
std::unique_ptr<Device> openCPU(unsigned NumThreads);

/// Open the GPU number \p Idx. Return null on errors.
std::unique_ptr<Device> openROCm(int Idx);

/// Return the number of GPUs, which is 0 without a driver.
unsigned countROCm();

} // namespace yo

#endif // YO_RUNTIME_DEVICE_H
