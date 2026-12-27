//===- Host.h - What the operating system gives -----------------*- C++ -*-===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// Only Host.cpp             calls the system directly. All other files use the standard
// library and LLVM, which work everywhere.
//
//===----------------------------------------------------------------------===//

#ifndef YOPI_SUPPORT_HOST_H
#define YOPI_SUPPORT_HOST_H

#include <cstddef>
#include <filesystem>
#include <vector>

namespace yopi {

/// Return the number of cores that this process may use, or what YOPI_THREADS
/// says.
unsigned getNumCores();

/// Return the bytes of the data cache of a core at \p Level 1 or 2, or 0 if the
/// system does not tell.
size_t getCacheSize(int Level);

/// Return whether the folder \p Path belongs to the user, and nobody else can
/// write to it.
bool isPrivate(const std::filesystem::path &Path);

/// Memory for buffers. The system clears each page at its first use, which
/// takes longer than most kernels. So large blocks are kept after their
/// release, and given to buffers of a similar size. Only one thread may use a
/// heap at a time.
class Heap {
public:
    Heap() = default;
    Heap(const Heap &) = delete;
    Heap &operator=(const Heap &) = delete;
    ~Heap();

    /// Return \p Size bytes, aligned to 64 bytes, or NULL.
    void *allocate(size_t Size);

    /// Take back the block \p Memory, which was allocated with \p Size bytes.
    void release(void *Memory, size_t Size);

private:
    struct MemoryBlock {
        void *Memory;
        size_t Size;
    };

    /// Give the oldest blocks back until at most \p Bytes are kept.
    void shrink(size_t Bytes);

    /// The blocks that nobody uses, the oldest first, and their bytes.
    std::vector<MemoryBlock> Spare;
    size_t Kept = 0;
};

} // namespace yopi

#endif // YOPI_SUPPORT_HOST_H
