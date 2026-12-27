//===- CPUDevice.cpp - The processor as a device --------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Runtime/Device.h"
#include "yo/Runtime/ThreadPool.h"
#include "yo/Support/Error.h"
#include "yo/Support/Host.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Host.h"
#include <cstring>

using namespace llvm;

namespace yo {

namespace {

using llvm::orc::LLJIT;

/// Report \p Error as the last error.
void reportLLVMError(Error Error) {
  (void)reportError("LLVM cannot load a kernel: %s",
                    toString(std::move(Error)).c_str());
}

struct CPUCode : LoadedCode {
  std::vector<StepFn *> Steps;
};

/// The bytes that a thread copies at once.
constexpr size_t CopyUnit = 256 << 10;

/// Copy as a step does, from the second pointer to the first.
void copyUnits(void *const *Pointers, const int64_t *Size, int64_t First,
               int64_t Last) {
  size_t Begin = size_t(First) * CopyUnit;
  size_t End = std::min(size_t(Last) * CopyUnit, size_t(*Size));
  memcpy(static_cast<char *>(Pointers[0]) + Begin,
         static_cast<const char *>(Pointers[1]) + Begin, End - Begin);
}

/// Set the bytes of the first pointer, in the same units, to the second number.
void fillUnits(void *const *Pointers, const int64_t *Numbers, int64_t First,
               int64_t Last) {
  size_t Begin = size_t(First) * CopyUnit;
  size_t End = std::min(size_t(Last) * CopyUnit, size_t(Numbers[0]));
  memset(static_cast<char *>(Pointers[0]) + Begin, int(Numbers[1]),
         End - Begin);
}

struct CPUDevice : Device {
  Heap TheHeap;
  std::unique_ptr<LLJIT> Loader;
  unsigned Loaded = 0;

  explicit CPUDevice(unsigned NumThreads);

  void *allocate(size_t Size) final { return TheHeap.allocate(Size); }

  void release(void *Memory, size_t Size) final {
    TheHeap.release(Memory, Size);
  }

  LogicalResult write(void *To, const void *From, size_t Size) final {
    return copy(To, From, Size);
  }

  LogicalResult read(void *To, const void *From, size_t Size) final {
    return copy(To, From, Size);
  }

  LogicalResult copy(void *To, const void *From, size_t Size) final {
    // One thread cannot use all of the memory's speed.
    if (Size < 4 * CopyUnit) {
      memcpy(To, From, Size);
      return success();
    }

    void *Pointers[] = {To, const_cast<void *>(From)};
    int64_t Bytes = int64_t(Size);
    runInParallel(copyUnits, Pointers, &Bytes,
                  int64_t(divideCeil(Size, CopyUnit)), Bytes / 10,
                  Target.NumCores);
    return success();
  }

  LogicalResult fill(void *To, uint8_t Byte, size_t Size) final {
    int64_t Numbers[] = {int64_t(Size), Byte};
    runInParallel(fillUnits, &To, Numbers, int64_t(divideCeil(Size, CopyUnit)),
                  Numbers[0] / 20, Target.NumCores);
    return success();
  }

  LogicalResult wait() final { return success(); }
  bool isIdle() final { return true; }
  void trim() final { TheHeap.clear(); }
  DeviceInfo getInfo() final;

  std::unique_ptr<LoadedCode> load(ArrayRef<std::vector<char>> Objects,
                                   ArrayRef<std::string> Names) final;

  LogicalResult run(LoadedCode &Code, unsigned Step, ArrayRef<void *> Pointers,
                    ArrayRef<int64_t> Scalars, StepExtent Extent) final {
    runInParallel(static_cast<CPUCode &>(Code).Steps[Step], Pointers.data(),
                  Scalars.data(), Extent.Units, Extent.Work, Target.NumCores);
    return success();
  }
};

/// Load the functions of the C library for vectors, so that kernels find them.
/// Return whether there are all that LLVM may call.
bool loadVectorMath() {
#ifdef __GLIBC__
  using sys::DynamicLibrary;

  DynamicLibrary::getPermanentLibrary("libm.so.6");
  auto Library = DynamicLibrary::getPermanentLibrary("libmvec.so.1");

  // These belong to the last ones that were added.
#ifdef __aarch64__
  const char *Name = "_ZGVnN4vv_powf";
#else
  const char *Name = "_ZGVbN4v_tanf";
#endif

  return Library.isValid() && Library.getAddressOfSymbol(Name);
#else
  return false;
#endif
}

CPUDevice::CPUDevice(unsigned NumThreads) {
  StringMap<bool> All = sys::getHostCPUFeatures();
  std::vector<std::string> List;

  for (auto &Entry : All)
    List.push_back((Entry.second ? "+" : "-") + Entry.first().str());
  sort(List);

  Target.IsGPU = false;
  Target.Triple = sys::getProcessTriple();
  Target.CPU = sys::getHostCPUName().str();
  Target.Features = join(List, ",");

  bool Wide = All.lookup("avx512f");
  Target.VectorBits = Wide ? 512 : All.lookup("avx2") ? 256 : 128;
  Target.NumRegisters = Wide || !Triple(Target.Triple).isX86() ? 32 : 16;
  Target.HasVectorMath = loadVectorMath();

  size_t L1Bytes = getCacheSize(1), L2Bytes = getCacheSize(2);
  Target.L1Bytes = L1Bytes ? L1Bytes : 32 << 10;
  Target.L2Bytes = L2Bytes ? L2Bytes : 512 << 10;
  Target.L3Bytes = getCacheSize(3);
  Target.NumCores = getNumCores();
  if (NumThreads)
    Target.NumCores = std::min(Target.NumCores, NumThreads);
}

DeviceInfo CPUDevice::getInfo() {
  DeviceInfo Info;
  Info.Name = Info.Chip = Target.CPU;
  Info.NumCores = Target.NumCores;
  Info.VectorBits = Target.VectorBits;
  Info.L1Bytes = Target.L1Bytes;
  Info.L2Bytes = Target.L2Bytes;
  Info.L3Bytes = Target.L3Bytes;
  Info.MemoryBytes = getMemorySize();
  return Info;
}

std::unique_ptr<LoadedCode> CPUDevice::load(ArrayRef<std::vector<char>> Objects,
                                            ArrayRef<std::string> Names) {
  if (!Loader) {
    InitializeNativeTarget();
    InitializeNativeTargetAsmPrinter();
    auto Made = orc::LLJITBuilder().create();
    if (!Made)
      return reportLLVMError(Made.takeError()), nullptr;
    Loader = std::move(*Made);
  }

  auto Library = Loader->createJITDylib("kernel" + std::to_string(Loaded++));
  if (!Library)
    return reportLLVMError(Library.takeError()), nullptr;

  // Kernels may call the C library.
  auto Process = orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
      Loader->getDataLayout().getGlobalPrefix());
  if (!Process)
    return reportLLVMError(Process.takeError()), nullptr;
  Library->addGenerator(std::move(*Process));

  for (const std::vector<char> &Object : Objects) {
    auto Bytes =
        MemoryBuffer::getMemBufferCopy(StringRef(Object.data(), Object.size()));
    if (auto Error = Loader->addObjectFile(*Library, std::move(Bytes)))
      return reportLLVMError(std::move(Error)), nullptr;
  }

  auto Code = std::make_unique<CPUCode>();
  for (const std::string &Name : Names) {
    auto Found = Loader->lookup(*Library, Name);
    if (!Found)
      return reportLLVMError(Found.takeError()), nullptr;
    Code->Steps.push_back(Found->toPtr<StepFn *>());
  }

  return Code;
}

} // namespace

std::unique_ptr<Device> openCPU(unsigned NumThreads) {
  return std::make_unique<CPUDevice>(NumThreads);
}

} // namespace yo
