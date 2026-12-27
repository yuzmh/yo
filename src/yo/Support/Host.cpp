//===- Host.cpp - What the operating system gives -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yo/Support/Host.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Threading.h"
#include <algorithm>
#include <cstdlib>
#include <new>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(__linux__)
#include <sys/mman.h>
#elif defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#endif

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace yo {

namespace {

/// Blocks from this size on are kept, and have large pages. The C library is
/// fast enough for smaller ones.
constexpr size_t Large = size_t(1) << 20;

/// The size of a large page.
constexpr size_t HugePage = size_t(2) << 20;

/// The most bytes that a heap keeps.
constexpr size_t MaxKeptBytes = size_t(512) << 20;

/// Return the size of the block for \p Size bytes, or 0 if it is too large.
/// There are four sizes between two powers of two, so that a block fits buffers
/// of similar sizes. The system only gives the pages that are used, so the rest
/// costs nothing.
size_t getBlockSize(size_t Size) {
  if (Size > SIZE_MAX / 2)
    return 0;
  if (Size < Large)
    return llvm::alignTo(std::max<size_t>(Size, 1), 64);

  return llvm::alignTo(Size, llvm::bit_floor(Size) / 4);
}

/// Return the alignment of a block of \p Size bytes.
std::align_val_t alignment(size_t Size) {
  return std::align_val_t(Size < Large ? 64 : HugePage);
}

} // namespace

unsigned getNumCores() {
  constexpr int Most = 256;
  const char *Want = getenv("YO_THREADS");
  int Count = 0;
  if (!Want || llvm::StringRef(Want).getAsInteger(10, Count))
    Count = 0;

  if (Count < 1)
    Count = llvm::get_physical_cores();

  // LLVM does not know the cores of all systems.
  if (Count < 1)
    Count = int(llvm::hardware_concurrency().compute_thread_count());

  return unsigned(std::clamp(Count, 1, Most));
}

size_t getCacheSize(int Level) {
#if defined(_WIN32)
  SYSTEM_LOGICAL_PROCESSOR_INFORMATION All[512];
  DWORD Bytes = sizeof(All);
  if (!GetLogicalProcessorInformation(All, &Bytes))
    return 0;
  for (size_t I = 0; I < Bytes / sizeof(All[0]); ++I) {
    if (All[I].Relationship == RelationCache && All[I].Cache.Level == Level &&
        All[I].Cache.Type != CacheInstruction)
      return All[I].Cache.Size;
  }
  return 0;
#elif defined(__APPLE__)
  // The first names are those of the fast cores, if there are two kinds.
  const char *Names[3][2] = {{"hw.perflevel0.l1dcachesize", "hw.l1dcachesize"},
                             {"hw.perflevel0.l2cachesize", "hw.l2cachesize"},
                             {"hw.perflevel0.l3cachesize", "hw.l3cachesize"}};
  for (const char *Name : Names[Level - 1]) {
    int64_t Value = 0;
    size_t Size = sizeof(Value);
    if (!sysctlbyname(Name, &Value, &Size, nullptr, 0) && Value > 0)
      return size_t(Value);
  }
  return 0;
#elif defined(_SC_LEVEL1_DCACHE_SIZE)
  constexpr int Names[] = {_SC_LEVEL1_DCACHE_SIZE, _SC_LEVEL2_CACHE_SIZE,
                           _SC_LEVEL3_CACHE_SIZE};
  long Size = sysconf(Names[Level - 1]);
  return Size > 0 ? size_t(Size) : 0;
#elif defined(__i386__) || defined(__x86_64__)
  // The systems of the BSD family do not tell, but the processor does. Leaf 4
  // is that of Intel, and leaf 0x8000001d the same for AMD.
  for (unsigned Leaf : {4u, 0x8000001du}) {
    for (unsigned I = 0; I < 8; ++I) {
      unsigned A, B, C, D;
      if (!__get_cpuid_count(Leaf, I, &A, &B, &C, &D) || !(A & 31))
        break;
      // Type 2 has only instructions.
      if (int(A >> 5 & 7) == Level && (A & 31) != 2)
        return size_t((B >> 22) + 1) * ((B >> 12 & 1023) + 1) *
               ((B & 4095) + 1) * (size_t(C) + 1);
    }
  }
  return 0;
#else
  (void)Level;
  return 0;
#endif
}

size_t getMemorySize() {
#if defined(_WIN32)
  MEMORYSTATUSEX Status;
  Status.dwLength = sizeof(Status);
  return GlobalMemoryStatusEx(&Status) ? size_t(Status.ullTotalPhys) : 0;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
  long Pages = sysconf(_SC_PHYS_PAGES), Size = sysconf(_SC_PAGESIZE);
  return Pages > 0 && Size > 0 ? size_t(Pages) * size_t(Size) : 0;
#else
  return 0;
#endif
}

bool isPrivate(const std::filesystem::path &Path) {
#ifdef _WIN32
  // Folders of a user are private there, and there are no such bits.
  std::error_code Bad;

  return std::filesystem::is_directory(Path, Bad);
#else
  struct stat Info;

  return !stat(Path.c_str(), &Info) && S_ISDIR(Info.st_mode) &&
         Info.st_uid == geteuid() && !(Info.st_mode & (S_IWGRP | S_IWOTH));
#endif
}

Heap::~Heap() { shrink(0); }

void *Heap::allocate(size_t Size) {
  Size = getBlockSize(Size);
  if (!Size)
    return nullptr;

  // The block that was used last may still be in a cache.
  for (size_t I = Spare.size(); I-- > 0;) {
    if (Spare[I].Size == Size) {
      void *Memory = Spare[I].Memory;

      Spare.erase(Spare.begin() + ptrdiff_t(I));
      Kept -= Size;
      return Memory;
    }
  }

  void *Memory = ::operator new(Size, alignment(Size), std::nothrow);
  if (!Memory && Kept) {
    shrink(0);
    Memory = ::operator new(Size, alignment(Size), std::nothrow);
  }

#ifdef MADV_HUGEPAGE
  if (Memory && Size >= Large)
    madvise(Memory, Size, MADV_HUGEPAGE);
#endif

  return Memory;
}

void Heap::release(void *Memory, size_t Size) {
  Size = getBlockSize(Size);

  if (!Memory || Size < Large || Size > MaxKeptBytes) {
    ::operator delete(Memory, alignment(Size));
    return;
  }

  shrink(MaxKeptBytes - Size);
  Spare.push_back({Memory, Size});
  Kept += Size;
}

void Heap::shrink(size_t Bytes) {
  size_t Count = 0;

  for (; Kept > Bytes; Count++) {
    ::operator delete(Spare[Count].Memory, alignment(Spare[Count].Size));
    Kept -= Spare[Count].Size;
  }

  Spare.erase(Spare.begin(), Spare.begin() + ptrdiff_t(Count));
}

} // namespace yo
