//===- HIP.cpp - The runtime of ROCm --------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Runtime/HIP.h"
#include "yo/Support/Error.h"
#include <cstdlib>
#include <cstring>

using namespace llvm;

namespace yo {

namespace {

/// The code for a computer without a GPU.
constexpr int HIPNoDevice = 100;

/// HIP, or the reason why there is none.
struct OpenedRuntime {
  HIPRuntime HIP = {};
  std::string Error;

  OpenedRuntime();

  void find(ROCmLibrary &L);
  bool start(int Code);
};

/// Look up all functions in \p L.
void OpenedRuntime::find(ROCmLibrary &L) {
  L.find(HIP.Init, "hipInit");
  L.find(HIP.GetDeviceCount, "hipGetDeviceCount");
  L.find(HIP.GetDevice, "hipGetDevice");
  L.find(HIP.SetDevice, "hipSetDevice");
  L.find(HIP.GetAttribute, "hipDeviceGetAttribute");
  L.find(HIP.GetProperties, "hipGetDevicePropertiesR0600");
  L.find(HIP.GetMemorySize, "hipDeviceTotalMem");

  L.find(HIP.Malloc, "hipMalloc");
  L.find(HIP.Free, "hipFree");
  L.find(HIP.HostMalloc, "hipHostMalloc");
  L.find(HIP.HostFree, "hipHostFree");

  L.find(HIP.Upload, "hipMemcpyHtoDAsync");
  L.find(HIP.Download, "hipMemcpyDtoHAsync");
  L.find(HIP.Copy, "hipMemcpyDtoDAsync");
  L.find(HIP.Fill, "hipMemsetAsync");

  L.find(HIP.NewStream, "hipStreamCreateWithFlags");
  L.find(HIP.FreeStream, "hipStreamDestroy");
  L.find(HIP.WaitStream, "hipStreamSynchronize");
  L.find(HIP.AskStream, "hipStreamQuery");

  L.find(HIP.NewEvent, "hipEventCreateWithFlags");
  L.find(HIP.FreeEvent, "hipEventDestroy");
  L.find(HIP.Record, "hipEventRecord");
  L.find(HIP.WaitEvent, "hipEventSynchronize");

  L.find(HIP.LoadModule, "hipModuleLoadData");
  L.find(HIP.FreeModule, "hipModuleUnload");
  L.find(HIP.GetFunction, "hipModuleGetFunction");
  L.find(HIP.Launch, "hipModuleLaunchKernel");
  L.find(HIP.GetErrorText, "hipGetErrorString");
}

/// Return whether \p Code is not an error.
bool OpenedRuntime::start(int Code) {
  if (!Code)
    return true;

  const char *Text = HIP.GetErrorText(Code);
  Error = std::string("HIP does not start: ") + (Text ? Text : "?");
  if (Code == HIPNoDevice)
    Error += "; is there a GPU, and may this user open /dev/kfd?";

  return false;
}

OpenedRuntime::OpenedRuntime() {
  ROCmLibrary Library({
#ifdef _WIN32
      "amdhip64_7.dll", "amdhip64_6.dll"
#else
      "libamdhip64.so.7", "libamdhip64.so.6"
#endif
  });

  if (Library.Error.empty())
    find(Library);

  if (!Library.Error.empty()) {
    Error = "cannot open HIP, the runtime of ROCm: " + Library.Error;
    return;
  }

  if (start(HIP.Init(0)))
    start(HIP.GetDeviceCount(&HIP.Count));
}

} // namespace

ROCmLibrary::ROCmLibrary(ArrayRef<const char *> Names) {
#ifdef __APPLE__
  Error = "ROCm does not exist for macOS";
  return;
#endif

  // The folder that the user wants comes first. Then come the places of the
  // system, where a library that this process has already is found again.
  if (const char *Root = getenv("ROCM_PATH")) {
    for (const char *Name : Names) {
      if (open(std::string(Root) + "/lib/" + Name) ||
          open(std::string(Root) + "/bin/" + Name))
        return;
    }
  }

  // What follows tells more than a wrong folder.
  Error.clear();

  for (const char *Name : Names) {
    if (open(Name))
      return;
  }

  for (const char *Name : Names) {
    if (open(std::string("/opt/rocm/lib/") + Name))
      return;
  }
}

/// Open the library \p Path. Return whether it worked.
bool ROCmLibrary::open(const std::string &Path) {
  std::string Text;

  Library = sys::DynamicLibrary::getLibrary(Path.c_str(), &Text);

  if (Library.isValid())
    Error.clear();
  else if (Error.empty())
    Error = Text;

  return Library.isValid();
}

/// Return the address of the function \p Name.
void *ROCmLibrary::address(const char *Name) {
  void *Found = Library.getAddressOfSymbol(Name);

  if (!Found && Error.empty())
    Error = std::string("this version of ROCm has no ") + Name;

  return Found;
}

LogicalResult HIPRuntime::check(int Code, const char *What) const {
  if (!Code)
    return success();

  const char *Text = GetErrorText(Code);

  return reportError("HIP cannot %s: %s", What, Text ? Text : "unknown error");
}

LogicalResult HIPRuntime::getChipName(int Idx, std::string &Name) const {
  // The structure hipDeviceProp_tR0600 has 1472 bytes, and the name is at byte
  // 1160. A new layout would get a new name.
  constexpr size_t At = 1160, Most = 256;
  alignas(16) char Bytes[8192] = {};

  if (failed(
          check(GetProperties(Bytes, Idx), "read the properties of the GPU")))
    return failure();

  Name.assign(Bytes + At, strnlen(Bytes + At, Most));

  return success();
}

std::string HIPRuntime::getProductName(int Idx) const {
  // The name is at the start of the structure above.
  constexpr size_t Most = 256;
  alignas(16) char Bytes[8192] = {};
  if (GetProperties(Bytes, Idx))
    return "";
  return std::string(Bytes, strnlen(Bytes, Most));
}

const HIPRuntime *openHIP() {
  static const OpenedRuntime Opened;

  if (Opened.Error.empty())
    return &Opened.HIP;

  (void)reportError("%s", Opened.Error.c_str());

  return nullptr;
}

} // namespace yo
