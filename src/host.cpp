/* What the operating system knows and gives.
   SPDX-License-Identifier: MIT  */

#include "host.h"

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

namespace yo {

namespace {

/* Blocks from this size on are kept, and have large pages.  The C library is
   fast enough for smaller ones.  */
constexpr size_t large = size_t(1) << 20;

/* The size of a large page.  */
constexpr size_t hugepage = size_t(2) << 20;

/* The most bytes that a heap keeps.  */
constexpr size_t mostkept = size_t(512) << 20;

/* Return the size of the block for SIZE bytes, or 0 if it is too large.  There
   are four sizes between two powers of two, so that a block fits buffers of
   similar sizes.  The system only gives the pages that are used, so the rest
   costs nothing.  */
size_t blocksize(size_t size)
{
    if (size > SIZE_MAX / 2)
        return 0;
    if (size < large)
        return llvm::alignTo(std::max<size_t>(size, 1), 64);

    return llvm::alignTo(size, llvm::bit_floor(size) / 4);
}

/* Return the alignment of a block of SIZE bytes.  */
std::align_val_t alignment(size_t size)
{
    return std::align_val_t(size < large ? 64 : hugepage);
}

} // namespace

unsigned countcores()
{
    constexpr int most = 256;
    const char *want = getenv("YOPI_THREADS");
    int count = want ? atoi(want) : 0;

    if (count < 1)
        count = llvm::get_physical_cores();

    /* LLVM does not know the cores of all systems.  */
    if (count < 1)
        count = int(llvm::hardware_concurrency().compute_thread_count());

    return unsigned(std::clamp(count, 1, most));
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
    /* The first names are those of the fast cores, if there are two kinds.  */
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

size_t cachesize(int level)
{
#ifdef _SC_LEVEL1_DCACHE_SIZE
    long size =
        sysconf(level == 1 ? _SC_LEVEL1_DCACHE_SIZE : _SC_LEVEL2_CACHE_SIZE);

    return size > 0 ? size_t(size) : 0;
#else
    return 0;
#endif
}

#endif

bool isprivate(const std::filesystem::path &path)
{
#ifdef _WIN32
    /* Folders of a user are private there, and there are no such bits.  */
    std::error_code bad;

    return std::filesystem::is_directory(path, bad);
#else
    struct stat info;

    return !stat(path.c_str(), &info) && S_ISDIR(info.st_mode) &&
           info.st_uid == geteuid() && !(info.st_mode & (S_IWGRP | S_IWOTH));
#endif
}

Heap::~Heap()
{
    shrink(0);
}

void *Heap::allocate(size_t size)
{
    size = blocksize(size);
    if (!size)
        return nullptr;

    /* The block that was used last may still be in a cache.  */
    for (size_t i = spare.size(); i-- > 0;) {
        if (spare[i].size == size) {
            void *memory = spare[i].memory;

            spare.erase(spare.begin() + ptrdiff_t(i));
            kept -= size;
            return memory;
        }
    }

    void *memory = ::operator new(size, alignment(size), std::nothrow);
    if (!memory && kept) {
        shrink(0);
        memory = ::operator new(size, alignment(size), std::nothrow);
    }

#ifdef MADV_HUGEPAGE
    if (memory && size >= large)
        madvise(memory, size, MADV_HUGEPAGE);
#endif

    return memory;
}

void Heap::release(void *memory, size_t size)
{
    size = blocksize(size);

    if (!memory || size < large || size > mostkept) {
        ::operator delete(memory, alignment(size));
        return;
    }

    shrink(mostkept - size);
    spare.push_back({memory, size});
    kept += size;
}

void Heap::shrink(size_t bytes)
{
    size_t count = 0;

    for (; kept > bytes; count++) {
        ::operator delete(spare[count].memory, alignment(spare[count].size));
        kept -= spare[count].size;
    }

    spare.erase(spare.begin(), spare.begin() + ptrdiff_t(count));
}

} // namespace yo
