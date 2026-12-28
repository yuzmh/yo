//===- ROCmDevice.cpp - GPUs of AMD ---------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// One stream runs all copies and launches in their order. So freed memory can
// be used again at once: what still uses the old buffer comes before what uses
// the new one.
//
//===----------------------------------------------------------------------===//

#include "yo/Runtime/Device.h"
#include "yo/Runtime/HIP.h"
#include "yo/Support/Error.h"
#include "yo/Target/Linker.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cstring>
#include <map>

using namespace llvm;

namespace yo {

namespace {

/// The most work items of a group. Kernels count on it.
constexpr int64_t GroupSize = 256;

/// Makes a GPU the current one of this thread, as HIP needs for most calls. The
/// old one comes back at the end, since other parts of the process may use HIP
/// too.
class CurrentDevice {
public:
  CurrentDevice(const HIPRuntime &HIP, int Idx) : HIP(HIP) {
    // A single GPU always is.
    if (HIP.Count == 1)
      return;

    if (HIP.GetDevice(&Old) || Old == Idx)
      Old = -1;
    HIP.SetDevice(Idx);
  }

  ~CurrentDevice() {
    if (Old >= 0)
      HIP.SetDevice(Old);
  }

  CurrentDevice(const CurrentDevice &) = delete;
  CurrentDevice &operator=(const CurrentDevice &) = delete;

private:
  const HIPRuntime &HIP;
  int Old = -1;
};

/// Memory of the GPU. The driver takes long to reserve memory, and waits for
/// the GPU to give it back. So this keeps what is freed, sorted by size.
class GPUHeap {
public:
  void *allocate(const HIPRuntime &HIP, HIPStream Stream, size_t Size);
  void release(void *Memory, size_t Size);

  /// Give all memory that is not in use back to the driver.
  void clear(const HIPRuntime &HIP);

private:
  std::map<size_t, std::vector<void *>> Unused;

  static size_t round(size_t Size);
};

/// Return the size of the memory for \p Size bytes. There are eight sizes from
/// one power of two to the next, so that little is wasted.
size_t GPUHeap::round(size_t Size) {
  constexpr size_t Least = 256;

  if (Size <= Least)
    return Least;

  return alignTo(Size, std::max(bit_floor(Size) / 8, Least));
}

void *GPUHeap::allocate(const HIPRuntime &HIP, HIPStream Stream, size_t Size) {
  // No GPU has more, and sizes below do not overflow.
  if (Size >> 48)
    return nullptr;

  Size = round(Size);
  std::vector<void *> &Same = Unused[Size];

  if (!Same.empty()) {
    void *Memory = Same.back();
    Same.pop_back();
    return Memory;
  }

  void *Memory = nullptr;
  if (!HIP.Malloc(&Memory, Size))
    return Memory;

  // The GPU may still work with memory that is not in use any more.
  HIP.WaitStream(Stream);
  clear(HIP);

  return HIP.Malloc(&Memory, Size) ? nullptr : Memory;
}

void GPUHeap::release(void *Memory, size_t Size) {
  if (Memory)
    Unused[round(Size)].push_back(Memory);
}

void GPUHeap::clear(const HIPRuntime &HIP) {
  for (auto &Entry : Unused) {
    for (void *Memory : Entry.second)
      HIP.Free(Memory);
  }

  Unused.clear();
}

/// Memory of the host that copies in one direction go through, since the GPU is
/// slow with memory that the system may move. It is a row of pieces that are
/// used in turns: while the GPU copies some, the host works with another.
class StagingRing {
public:
  static constexpr size_t Count = 4;
  static constexpr size_t Length = 2 << 20;

  /// Reserve the memory. This can fail.
  LogicalResult open(const HIPRuntime &HIP);
  void close(const HIPRuntime &HIP);

  /// Return the memory of piece \p I.
  char *piece(size_t I) const { return Memory + I * Length; }

  /// Note that the work in \p Stream so far uses piece \p I. This can fail.
  LogicalResult mark(const HIPRuntime &HIP, HIPStream Stream, size_t I);

  /// Wait until the GPU does not use piece \p I any more. This can fail.
  LogicalResult finish(const HIPRuntime &HIP, size_t I);

private:
  char *Memory = nullptr;
  HIPEvent Events[Count] = {};
  bool Busy[Count] = {};
};

LogicalResult StagingRing::open(const HIPRuntime &HIP) {
  void *All = nullptr;

  if (failed(HIP.check(HIP.HostMalloc(&All, Count * Length, 0),
                       "reserve memory for copies")))
    return failure();
  Memory = static_cast<char *>(All);

  for (HIPEvent &Event : Events) {
    if (failed(
            HIP.check(HIP.NewEvent(&Event, HIPPlainEvent), "create an event")))
      return failure();
  }

  return success();
}

void StagingRing::close(const HIPRuntime &HIP) {
  for (HIPEvent Event : Events) {
    if (Event)
      HIP.FreeEvent(Event);
  }

  if (Memory)
    HIP.HostFree(Memory);
}

LogicalResult StagingRing::mark(const HIPRuntime &HIP, HIPStream Stream,
                                size_t I) {
  if (failed(HIP.check(HIP.Record(Events[I], Stream), "mark a copy")))
    return failure();
  Busy[I] = true;

  return success();
}

LogicalResult StagingRing::finish(const HIPRuntime &HIP, size_t I) {
  if (!Busy[I])
    return success();

  if (failed(HIP.check(HIP.WaitEvent(Events[I]), "finish earlier work")))
    return failure();
  Busy[I] = false;

  return success();
}

struct ROCmDevice : Device {
  const HIPRuntime &HIP;
  const int Idx;

  /// The name of the chip with its settings.
  std::string Chip;

  HIPStream Stream = nullptr;
  GPUHeap TheHeap;

  /// The ways to the GPU and back.
  StagingRing Up, Down;

  /// The piece of Up that is filled now, and how much of it is taken.
  size_t Now = 0;
  size_t Taken = 0;

  ROCmDevice(const HIPRuntime &HIP, int Idx) : HIP(HIP), Idx(Idx) {}
  ~ROCmDevice() override;

  /// Prepare everything. This can fail.
  LogicalResult open();
  LogicalResult describeTarget();

  void *allocate(size_t Size) final {
    CurrentDevice Current(HIP, Idx);

    return TheHeap.allocate(HIP, Stream, Size);
  }

  void release(void *Memory, size_t Size) final {
    TheHeap.release(Memory, Size);
  }

  LogicalResult write(void *To, const void *From, size_t Size) final;
  LogicalResult read(void *To, const void *From, size_t Size) final;
  LogicalResult copy(void *To, const void *From, size_t Size) final;
  LogicalResult fill(void *To, uint8_t Byte, size_t Size) final;
  LogicalResult wait() final;
  bool isIdle() final;
  void trim() final;
  DeviceInfo getInfo() final;
  void *getNativeQueue() final { return Stream; }

  std::unique_ptr<LoadedCode> load(ArrayRef<std::vector<char>> Objects,
                                   ArrayRef<std::string> Names) final;

  LogicalResult run(LoadedCode &Code, unsigned Step, ArrayRef<void *> Pointers,
                    ArrayRef<int64_t> Scalars, StepExtent Extent) final;
};

struct ROCmCode : LoadedCode {
  ROCmDevice &Dev;

  /// The file, which HIP may read as long as the module exists.
  std::vector<char> Image;

  HIPModule Mod = nullptr;
  std::vector<HIPFunction> Steps;

  explicit ROCmCode(ROCmDevice &Dev) : Dev(Dev) {}

  ~ROCmCode() override {
    if (!Mod)
      return;

    // The GPU may still run a step.
    CurrentDevice Current(Dev.HIP, Dev.Idx);
    Dev.HIP.WaitStream(Dev.Stream);
    Dev.HIP.FreeModule(Mod);
  }
};

/// Errors have no meaning here: the GPU is lost then, and so is its memory.
ROCmDevice::~ROCmDevice() {
  CurrentDevice Current(HIP, Idx);

  if (Stream)
    HIP.WaitStream(Stream);

  TheHeap.clear(HIP);
  Up.close(HIP);
  Down.close(HIP);

  if (Stream)
    HIP.FreeStream(Stream);
}

LogicalResult ROCmDevice::open() {
  CurrentDevice Current(HIP, Idx);

  if (failed(describeTarget()) || failed(Up.open(HIP)) ||
      failed(Down.open(HIP)))
    return failure();

  return HIP.check(HIP.NewStream(&Stream, 0), "create a stream");
}

/// Find out what the compiler has to know.
LogicalResult ROCmDevice::describeTarget() {
  int Wave = 0, Items = 0, Cache = 0, Units = 0;

  if (failed(HIP.getChipName(Idx, Chip)) ||
      failed(HIP.check(HIP.GetAttribute(&Wave, HIPWaveSize, Idx),
                       "read the wave size")) ||
      failed(HIP.check(HIP.GetAttribute(&Items, HIPMostItems, Idx),
                       "read the group size")) ||
      failed(HIP.check(HIP.GetAttribute(&Cache, HIPSecondCache, Idx),
                       "read the cache size")) ||
      failed(HIP.check(HIP.GetAttribute(&Units, HIPNumUnits, Idx),
                       "read the number of compute units")))
    return failure();

  if (!StringRef(Chip).starts_with("gfx") || (Wave != 32 && Wave != 64) ||
      Items < GroupSize)
    return reportError("Yo does not know the GPU \"%s\" with waves of %d "
                       "work items",
                       Chip.c_str(), Wave);

  // A setting like "xnack-" is the feature "-xnack".
  SmallVector<StringRef, 4> Parts;
  StringRef(Chip).split(Parts, ':');
  Target.Features = "+wavefrontsize" + std::to_string(Wave);
  for (StringRef X : drop_begin(Parts))
    Target.Features += "," + X.take_back().str() + X.drop_back().str();

  Target.IsGPU = true;
  Target.Triple = "amdgcn-amd-amdhsa";
  Target.CPU = Parts[0].str();

  // Each work item has registers of one number. HIP does not tell the size of
  // the first cache, and no chip has less than this.
  Target.VectorBits = 32;
  Target.NumRegisters = 256;
  Target.HasVectorMath = false;
  Target.L1Bytes = 16 << 10;
  Target.L2Bytes = Cache > 0 ? size_t(Cache) : 2 << 20;
  Target.NumCores = Units > 0 ? unsigned(Units) : 1;

  return success();
}

LogicalResult ROCmDevice::write(void *To, const void *From, size_t Size) {
  CurrentDevice Current(HIP, Idx);
  char *Next = static_cast<char *>(To);
  const char *Source = static_cast<const char *>(From);

  while (Size) {
    if (Taken == StagingRing::Length) {
      if (failed(Up.mark(HIP, Stream, Now)))
        return failure();
      Now = (Now + 1) % StagingRing::Count;
      Taken = 0;
    }

    if (failed(Up.finish(HIP, Now)))
      return failure();

    char *Room = Up.piece(Now) + Taken;
    size_t Part = std::min(Size, StagingRing::Length - Taken);
    Taken += alignTo(Part, 64);

    memcpy(Room, Source, Part);
    if (failed(
            HIP.check(HIP.Upload(Next, Room, Part, Stream), "copy to the GPU")))
      return failure();

    Next += Part;
    Source += Part;
    Size -= Part;
  }

  return success();
}

LogicalResult ROCmDevice::read(void *To, const void *From, size_t Size) {
  CurrentDevice Current(HIP, Idx);
  char *Next = static_cast<char *>(To);
  char *Source = static_cast<char *>(const_cast<void *>(From));
  size_t Parts = divideCeil(Size, StagingRing::Length);
  size_t Sent = 0;

  auto Length = [&](size_t I) {
    return std::min(Size - I * StagingRing::Length, StagingRing::Length);
  };

  for (size_t Done = 0; Done < Parts; Done++) {
    // Keep the GPU busy with all pieces.
    for (; Sent < std::min(Parts, Done + StagingRing::Count); Sent++) {
      size_t I = Sent % StagingRing::Count;
      if (failed(HIP.check(HIP.Download(Down.piece(I),
                                        Source + Sent * StagingRing::Length,
                                        Length(Sent), Stream),
                           "copy from the GPU")) ||
          failed(Down.mark(HIP, Stream, I)))
        return failure();
    }

    size_t I = Done % StagingRing::Count;
    if (failed(Down.finish(HIP, I)))
      return failure();
    memcpy(Next + Done * StagingRing::Length, Down.piece(I), Length(Done));
  }

  // This tells whether a launch failed.
  return wait();
}

LogicalResult ROCmDevice::copy(void *To, const void *From, size_t Size) {
  CurrentDevice Current(HIP, Idx);

  if (!Size)
    return success();

  return HIP.check(HIP.Copy(To, const_cast<void *>(From), Size, Stream),
                   "copy on the GPU");
}

LogicalResult ROCmDevice::fill(void *To, uint8_t Byte, size_t Size) {
  CurrentDevice Current(HIP, Idx);
  return HIP.check(HIP.Fill(To, Byte, Size, Stream), "fill memory of the GPU");
}

bool ROCmDevice::isIdle() {
  CurrentDevice Current(HIP, Idx);
  return !HIP.AskStream(Stream);
}

void ROCmDevice::trim() {
  CurrentDevice Current(HIP, Idx);
  // The GPU may still work with memory that is not in use any more.
  HIP.WaitStream(Stream);
  TheHeap.clear(HIP);
}

DeviceInfo ROCmDevice::getInfo() {
  CurrentDevice Current(HIP, Idx);
  int Wave = 0, Cache = 0;
  DeviceInfo Info;
  Info.Name = HIP.getProductName(Idx);
  Info.Chip = Chip;
  Info.IsGPU = true;
  Info.NumCores = Target.NumCores;
  if (!HIP.GetAttribute(&Wave, HIPWaveSize, Idx) && Wave > 0)
    Info.VectorBits = unsigned(Wave) * 32;
  if (!HIP.GetAttribute(&Cache, HIPSecondCache, Idx) && Cache > 0)
    Info.L2Bytes = size_t(Cache);
  if (HIP.GetMemorySize(&Info.MemoryBytes, Idx))
    Info.MemoryBytes = 0;
  return Info;
}

LogicalResult ROCmDevice::wait() {
  CurrentDevice Current(HIP, Idx);
  int Now;

  if (failed(HIP.check(HIP.WaitStream(Stream), "finish a launch")))
    return failure();

  // The function above does not tell when a kernel has failed, but all others
  // do.
  return HIP.check(HIP.GetDevice(&Now), "finish a launch");
}

std::unique_ptr<LoadedCode>
ROCmDevice::load(ArrayRef<std::vector<char>> Objects,
                 ArrayRef<std::string> Names) {
  CurrentDevice Current(HIP, Idx);
  auto Code = std::make_unique<ROCmCode>(*this);

  if (failed(linkObjects(Objects, Chip, Code->Image)) ||
      failed(HIP.check(HIP.LoadModule(&Code->Mod, Code->Image.data()),
                       "load a kernel")))
    return nullptr;

  for (const std::string &Name : Names) {
    HIPFunction Step;
    if (failed(HIP.check(HIP.GetFunction(&Step, Code->Mod, Name.c_str()),
                         "find a step of a kernel")))
      return nullptr;
    Code->Steps.push_back(Step);
  }

  return Code;
}

LogicalResult ROCmDevice::run(LoadedCode &Code, unsigned Step,
                              ArrayRef<void *> Pointers,
                              ArrayRef<int64_t> Scalars, StepExtent Extent) {
  if (Extent.Units < 1)
    return success();
  if (Extent.Units > int64_t(UINT32_MAX) + 1 - GroupSize)
    return reportError("a step has %lld units, which are too many for the GPU",
                       (long long)Extent.Units);

  // Kernels take the pointers and then the numbers, with 8 bytes each. HIP
  // copies them.
  SmallVector<uint64_t, 32> Args;
  for (void *Pointer : Pointers)
    Args.push_back(reinterpret_cast<uintptr_t>(Pointer));
  for (int64_t Scalar : Scalars)
    Args.push_back(uint64_t(Scalar));

  // Pairs of a name and a value: 1 is the buffer with the arguments, 2 is its
  // size, and 3 is the end.
  size_t Size = Args.size() * sizeof(uint64_t);
  auto Name = [](uintptr_t X) { return reinterpret_cast<void *>(X); };
  void *Extra[] = {Name(1), Args.data(), Name(2), &Size, Name(3)};

  unsigned Groups = unsigned(divideCeil(Extent.Units, GroupSize));
  unsigned Items = unsigned(std::min(Extent.Units, GroupSize));
  HIPFunction F = static_cast<ROCmCode &>(Code).Steps[Step];

  CurrentDevice Current(HIP, Idx);

  return HIP.check(
      HIP.Launch(F, Groups, 1, 1, Items, 1, 1, 0, Stream, nullptr, Extra),
      "launch a kernel");
}

} // namespace

unsigned countROCm() {
  const HIPRuntime *HIP = openHIP();
  return HIP ? unsigned(HIP->Count) : 0;
}

std::unique_ptr<Device> openROCm(int Idx) {
  const HIPRuntime *HIP = openHIP();
  if (!HIP)
    return nullptr;

  if (Idx < 0 || Idx >= HIP->Count) {
    (void)reportError(
        "there is no GPU number %d; this computer has %d, counted "
        "from 0",
        Idx, HIP->Count);
    return nullptr;
  }

  auto Dev = std::make_unique<ROCmDevice>(*HIP, Idx);
  if (failed(Dev->open()))
    return nullptr;

  return Dev;
}

} // namespace yo
