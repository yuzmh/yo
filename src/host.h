/* What the operating system knows and gives.
   SPDX-License-Identifier: MIT

   Only host.cpp calls the system directly.  All other files use the standard
   library and LLVM, which work everywhere.  */

#ifndef YO_HOST_H
#define YO_HOST_H

#include <cstddef>
#include <filesystem>
#include <vector>

namespace yo {

/* Return the number of cores that this process may use, or what YOPI_THREADS
   says.  */
unsigned countcores();

/* Return the bytes of the data cache of a core at LEVEL 1 or 2, or 0 if the
   system does not tell.  */
size_t cachesize(int level);

/* Return whether the folder PATH belongs to the user, and nobody else can write
   to it.  */
bool isprivate(const std::filesystem::path &path);

/* Memory for buffers.  The system clears each page at its first use, which
   takes longer than most kernels.  So large blocks are kept after their
   release, and given to buffers of a similar size.  Only one thread may use a
   heap at a time.  */
class Heap {
public:
    Heap() = default;
    Heap(const Heap &) = delete;
    Heap &operator=(const Heap &) = delete;
    ~Heap();

    /* Return SIZE bytes, aligned to 64 bytes, or NULL.  */
    void *allocate(size_t size);

    /* Take back the block MEMORY, which was allocated with SIZE bytes.  */
    void release(void *memory, size_t size);

private:
    struct Block {
        void *memory;
        size_t size;
    };

    /* Give the oldest blocks back until at most BYTES are kept.  */
    void shrink(size_t bytes);

    /* The blocks that nobody uses, the oldest first, and their bytes.  */
    std::vector<Block> spare;
    size_t kept = 0;
};

} // namespace yo

#endif /* YO_HOST_H */
