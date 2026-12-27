//===- Host.cpp - What the operating system gives -------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yopi/Support/Host.h"
#include <algorithm>
#include <cstdlib>
#include <new>
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Threading.h"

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
#endif

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace yopi {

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
size_t getBlockSize(size_t Size)
{
    if (Size > SIZE_MAX / 2)
        return 0;
    if (Size < Large)
        return llvm::alignTo(std::max<size_t>(Size, 1), 64);

    return llvm::alignTo(Size, llvm::bit_floor(Size) / 4);
}

/// Return the alignment of a block of \p Size bytes.
std::align_val_t alignment(size_t Size)
{
    return std::align_val_t(Size < Large ? 64 : HugePage);
}

} // namespace

unsigned getNumCores()
{
    constexpr int Most = 256;
    const char *Want = getenv("YOPI_THREADS");
    int Count = Want ? atoi(Want) : 0;

    if (Count < 1)
        Count = llvm::get_physical_cores();

    // LLVM does not know the cores of all systems.
    if (Count < 1)
        Count = int(llvm::hardware_concurrency().compute_thread_count());

    return unsigned(std::clamp(Count, 1, Most));
}

#if defined(_WIN32)

size_t cachesize(int level)
{
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION all[512];
    DWORD bytes = sizeof all;

    if (!GetLogicalProcessorInformation(all, &bytes))
        return 0;

    for (size_t i = 0; i < bytes / sizeof *all; i++) {
        if (all[i].Relationship == RelationCache &&
            all[i].Cache.Level == level &&
            all[i].Cache.Type != CacheInstruction)
            return all[i].Cache.Size;
    }

    return 0;
}

#elif defined(__APPLE__)

size_t cachesize(int level)
{
    // The first names are those of the fast cores, if there are two kinds.
    const char *names[2][2] = {
        {"hw.perflevel0.l1dcachesize", "hw.l1dcachesize"},
        {"hw.perflevel0.l2cachesize", "hw.l2cachesize"}};

    for (const char *name : names[level - 1]) {
        int64_t value = 0;
        size_t size = sizeof value;

        if (!sysctlbyname(name, &value, &size, nullptr, 0) && value > 0)
            return size_t(value);
    }

    return 0;
}

#else

size_t getCacheSize(int Level)
{
#ifdef _SC_LEVEL1_DCACHE_SIZE
    long Size =
        sysconf(Level == 1 ? _SC_LEVEL1_DCACHE_SIZE : _SC_LEVEL2_CACHE_SIZE);

    return Size > 0 ? size_t(Size) : 0;
#else
    return 0;
#endif
}

#endif

bool isPrivate(const std::filesystem::path &Path)
{
#ifdef _WIN32
    // Folders of a user are private there, and there are no such bits.
    std::error_code bad;

    return std::filesystem::is_directory(path, bad);
#else
    struct stat Info;

    return !stat(Path.c_str(), &Info) && S_ISDIR(Info.st_mode) &&
           Info.st_uid == geteuid() && !(Info.st_mode & (S_IWGRP | S_IWOTH));
#endif
}

Heap::~Heap()
{
    shrink(0);
}

void *Heap::allocate(size_t Size)
{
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

void Heap::release(void *Memory, size_t Size)
{
    Size = getBlockSize(Size);

    if (!Memory || Size < Large || Size > MaxKeptBytes) {
        ::operator delete(Memory, alignment(Size));
        return;
    }

    shrink(MaxKeptBytes - Size);
    Spare.push_back({Memory, Size});
    Kept += Size;
}

void Heap::shrink(size_t Bytes)
{
    size_t Count = 0;

    for (; Kept > Bytes; Count++) {
        ::operator delete(Spare[Count].Memory, alignment(Spare[Count].Size));
        Kept -= Spare[Count].Size;
    }

    Spare.erase(Spare.begin(), Spare.begin() + ptrdiff_t(Count));
}

} // namespace yopi
