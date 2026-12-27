//===- HIP.h - The runtime of ROCm ------------------------------*- C++ -*-===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// They are declared by hand, and looked up when the first GPU is opened. So
// neither headers nor libraries of ROCm are needed to build Yo. The values
// are the same from HIP 6 on.
//
//===----------------------------------------------------------------------===//

#ifndef YO_RUNTIME_HIP_H
#define YO_RUNTIME_HIP_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/LogicalResult.h"
#include <cstddef>
#include <string>

namespace yo {

/// A queue of launches and copies, which run in order.
using HIPStream = struct HIPStreamRaw *;

/// A place in a stream that can be waited for.
using HIPEvent = struct HIPEventRaw *;

/// Loaded code, and a kernel of it.
using HIPModule = struct HIPModuleRaw *;
using HIPFunction = struct HIPFunctionRaw *;

/// Properties of a device that are numbers.
enum HIPAttribute : int {
  HIPSecondCache = 19, // The bytes of the second cache.
  HIPMostItems = 56,   // The most work items of a group.
  HIPNumUnits = 63,    // The compute units.
  HIPWaveSize = 87     // The work items that run in step.
};

/// An event that does not measure time.
constexpr unsigned HIPPlainEvent = 2;

/// HIP, ready to be called. The members have the names of the functions,
/// without the prefix. All functions return 0, or the code of an error.
struct HIPRuntime {
  int (*Init)(unsigned Flags);
  int (*GetDeviceCount)(int *Count);
  int (*GetDevice)(int *Idx);
  int (*SetDevice)(int Idx);
  int (*GetAttribute)(int *Val, int Attr, int Idx);
  int (*GetProperties)(void *Properties, int Idx);
  int (*GetMemorySize)(size_t *Bytes, int Idx);

  int (*Malloc)(void **Memory, size_t Size);
  int (*Free)(void *Memory);
  int (*HostMalloc)(void **Memory, size_t Size, unsigned Flags);
  int (*HostFree)(void *Memory);

  int (*Upload)(void *To, const void *From, size_t Size, HIPStream S);
  int (*Download)(void *To, void *From, size_t Size, HIPStream S);
  int (*Copy)(void *To, void *From, size_t Size, HIPStream S);
  int (*Fill)(void *To, int Byte, size_t Size, HIPStream S);

  int (*NewStream)(HIPStream *S, unsigned Flags);
  int (*FreeStream)(HIPStream S);
  int (*WaitStream)(HIPStream S);
  int (*AskStream)(HIPStream S);

  int (*NewEvent)(HIPEvent *E, unsigned Flags);
  int (*FreeEvent)(HIPEvent E);
  int (*Record)(HIPEvent E, HIPStream S);
  int (*WaitEvent)(HIPEvent E);

  int (*LoadModule)(HIPModule *M, const void *Image);
  int (*FreeModule)(HIPModule M);
  int (*GetFunction)(HIPFunction *F, HIPModule M, const char *Name);
  int (*Launch)(HIPFunction F, unsigned GroupsX, unsigned GroupsY,
                unsigned GroupsZ, unsigned ItemsX, unsigned ItemsY,
                unsigned ItemsZ, unsigned Shared, HIPStream S, void **Args,
                void **Extra);

  const char *(*GetErrorText)(int Code);

  /// The number of devices.
  int Count;

  /// Return 0 if \p Code is 0. Otherwise, set the error that HIP cannot do \p
  /// What, and return -1.
  llvm::LogicalResult check(int Code, const char *What) const;

  /// Set \p Name to the name of the chip of device \p Idx with its settings,
  /// such as "gfx1032" or "gfx90a:sramecc+:xnack-". This can fail.
  llvm::LogicalResult getChipName(int Idx, std::string &Name) const;

  /// Return the name of the product, or an empty text.
  std::string getProductName(int Idx) const;
};

/// Return HIP, which is opened once, or NULL on errors.
const HIPRuntime *openHIP();

/// A library of ROCm, which stays open until the process ends.
class ROCmLibrary {
public:
  /// Open the first one of \p Names that exists.
  explicit ROCmLibrary(llvm::ArrayRef<const char *> Names);

  /// Set \p Fn to the function \p Name.
  template <typename FnTy> void find(FnTy &Fn, const char *Name) {
    Fn = reinterpret_cast<FnTy>(address(Name));
  }

  /// The first error, or an empty text.
  std::string Error;

private:
  llvm::sys::DynamicLibrary Library;

  bool open(const std::string &Path);
  void *address(const char *Name);
};

} // namespace yo

#endif // YO_RUNTIME_HIP_H
