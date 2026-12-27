/* GPUs of AMD as devices.
   SPDX-License-Identifier: MIT

   One stream runs all copies and launches in their order.  So freed memory can
   be used again at once: what still uses the old buffer comes before what uses
   the new one.  */

#include "dev.h"

#include <algorithm>
#include <cstring>
#include <map>

#include "err.h"
#include "hip.h"
#include "link.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MathExtras.h"

namespace yo {

namespace {

/* The most work items of a group.  Kernels count on it.  */
constexpr int64_t groupsize = 256;

/* Makes a GPU the current one of this thread, as HIP needs for most calls.
   The old one comes back at the end, since other parts of the process may use
   HIP too.  */
class Current {
public:
    Current(const Hip &hip, int index) : hip(hip)
    {
        /* A single GPU always is.  */
        if (hip.count == 1)
            return;

        if (hip.getdevice(&old) || old == index)
            old = -1;
        hip.setdevice(index);
    }

    ~Current()
    {
        if (old >= 0)
            hip.setdevice(old);
    }

    Current(const Current &) = delete;
    Current &operator=(const Current &) = delete;

private:
    const Hip &hip;
    int old = -1;
};

/* Memory of the GPU.  The driver takes long to reserve memory, and waits for
   the GPU to give it back.  So this keeps what is freed, sorted by size.  */
class GpuHeap {
public:
    void *allocate(const Hip &hip, HipStream stream, size_t size);
    void release(void *memory, size_t size);

    /* Give all memory that is not in use back to the driver.  */
    void clear(const Hip &hip);

private:
    std::map<size_t, std::vector<void *>> unused;

    static size_t round(size_t size);
};

/* Return the size of the memory for SIZE bytes.  There are eight sizes from one
   power of two to the next, so that little is wasted.  */
size_t GpuHeap::round(size_t size)
{
    constexpr size_t least = 256;

    if (size <= least)
        return least;

    return llvm::alignTo(size,
                         std::max(llvm::bit_floor(size) / 8, least));
}

void *GpuHeap::allocate(const Hip &hip, HipStream stream, size_t size)
{
    /* No GPU has more, and sizes below do not overflow.  */
    if (size >> 48)
        return nullptr;

    size = round(size);
    std::vector<void *> &same = unused[size];

    if (!same.empty()) {
        void *memory = same.back();
        same.pop_back();
        return memory;
    }

    void *memory = nullptr;
    if (!hip.malloc(&memory, size))
        return memory;

    /* The GPU may still work with memory that is not in use any more.  */
    hip.waitstream(stream);
    clear(hip);

    return hip.malloc(&memory, size) ? nullptr : memory;
}

void GpuHeap::release(void *memory, size_t size)
{
    if (memory)
        unused[round(size)].push_back(memory);
}

void GpuHeap::clear(const Hip &hip)
{
    for (auto &entry : unused) {
        for (void *memory : entry.second)
            hip.free(memory);
    }

    unused.clear();
}

/* Memory of the host that copies in one direction go through, since the GPU is
   slow with memory that the system may move.  It is a row of pieces that are
   used in turns: while the GPU copies some, the host works with another.  */
class Ring {
public:
    static constexpr size_t count = 4;
    static constexpr size_t length = 2 << 20;

    /* Reserve the memory.  Return 0 or -1.  */
    int open(const Hip &hip);
    void close(const Hip &hip);

    /* Return the memory of piece I.  */
    char *piece(size_t i) const { return memory + i * length; }

    /* Note that the work in STREAM so far uses piece I.  Return 0 or -1.  */
    int mark(const Hip &hip, HipStream stream, size_t i);

    /* Wait until the GPU does not use piece I any more.  Return 0 or -1.  */
    int finish(const Hip &hip, size_t i);

private:
    char *memory = nullptr;
    HipEvent events[count] = {};
    bool busy[count] = {};
};

int Ring::open(const Hip &hip)
{
    void *all = nullptr;

    if (hip.check(hip.hostmalloc(&all, count * length, 0),
                  "reserve memory for copies"))
        return -1;
    memory = static_cast<char *>(all);

    for (HipEvent &event : events) {
        if (hip.check(hip.newevent(&event, hipplain), "create an event"))
            return -1;
    }

    return 0;
}

void Ring::close(const Hip &hip)
{
    for (HipEvent event : events) {
        if (event)
            hip.freeevent(event);
    }

    if (memory)
        hip.hostfree(memory);
}

int Ring::mark(const Hip &hip, HipStream stream, size_t i)
{
    if (hip.check(hip.record(events[i], stream), "mark a copy"))
        return -1;
    busy[i] = true;

    return 0;
}

int Ring::finish(const Hip &hip, size_t i)
{
    if (!busy[i])
        return 0;

    if (hip.check(hip.waitevent(events[i]), "finish earlier work"))
        return -1;
    busy[i] = false;

    return 0;
}

struct Rocm : Device {
    const Hip &hip;
    const int index;

    /* The name of the chip with its settings.  */
    std::string chip;

    HipStream stream = nullptr;
    GpuHeap heap;

    /* The ways to the GPU and back.  */
    Ring up, down;

    /* The piece of UP that is filled now, and how much of it is taken.  */
    size_t now = 0;
    size_t taken = 0;

    Rocm(const Hip &hip, int index) : hip(hip), index(index) {}
    ~Rocm() override;

    /* Prepare everything.  Return 0 or -1.  */
    int open();
    int describe();

    void *allocate(size_t size) final
    {
        Current current(hip, index);

        return heap.allocate(hip, stream, size);
    }

    void release(void *memory, size_t size) final
    {
        heap.release(memory, size);
    }

    int write(void *to, const void *from, size_t size) final;
    int read(void *to, const void *from, size_t size) final;
    int copy(void *to, const void *from, size_t size) final;
    int wait() final;

    std::unique_ptr<Code> load(llvm::ArrayRef<char> object,
                               llvm::ArrayRef<std::string> names) final;

    int run(Code &code, unsigned step, llvm::ArrayRef<void *> pointers,
            llvm::ArrayRef<int64_t> scalars, Extent extent) final;
};

struct RocmCode : Code {
    Rocm &device;

    /* The file, which HIP may read as long as the module exists.  */
    std::vector<char> image;

    HipModule module = nullptr;
    std::vector<HipFunction> steps;

    explicit RocmCode(Rocm &device) : device(device) {}

    ~RocmCode() override
    {
        if (!module)
            return;

        /* The GPU may still run a step.  */
        Current current(device.hip, device.index);
        device.hip.waitstream(device.stream);
        device.hip.freemodule(module);
    }
};

/* Errors have no meaning here: the GPU is lost then, and so is its memory.  */
Rocm::~Rocm()
{
    Current current(hip, index);

    if (stream)
        hip.waitstream(stream);

    heap.clear(hip);
    up.close(hip);
    down.close(hip);

    if (stream)
        hip.freestream(stream);
}

int Rocm::open()
{
    Current current(hip, index);

    if (describe() || up.open(hip) || down.open(hip))
        return -1;

    return hip.check(hip.newstream(&stream, 0), "create a stream");
}

/* Find out what the compiler has to know.  */
int Rocm::describe()
{
    int wave = 0, items = 0, cache = 0;

    if (hip.chipname(index, chip) ||
        hip.check(hip.getattribute(&wave, HipWaveSize, index),
                  "read the wave size") ||
        hip.check(hip.getattribute(&items, HipMostItems, index),
                  "read the group size") ||
        hip.check(hip.getattribute(&cache, HipSecondCache, index),
                  "read the cache size"))
        return -1;

    if (!llvm::StringRef(chip).starts_with("gfx") ||
        (wave != 32 && wave != 64) || items < groupsize)
        return yo_fail("YoPi does not know the GPU \"%s\" with waves of %d "
                       "work items", chip.c_str(), wave);

    /* A setting like "xnack-" is the feature "-xnack".  */
    llvm::SmallVector<llvm::StringRef, 4> parts;
    llvm::StringRef(chip).split(parts, ':');
    target.features = "+wavefrontsize" + std::to_string(wave);
    for (llvm::StringRef x : llvm::drop_begin(parts))
        target.features += "," + x.take_back().str() + x.drop_back().str();

    target.isgpu = true;
    target.triple = "amdgcn-amd-amdhsa";
    target.cpu = parts[0].str();

    /* Each work item has registers of one number.  HIP does not tell the size
       of the first cache, and no chip has less than this.  */
    target.vectorbits = 32;
    target.registers = 256;
    target.vectormath = false;
    target.cache1 = 16 << 10;
    target.cache2 = cache > 0 ? size_t(cache) : 2 << 20;

    return 0;
}

int Rocm::write(void *to, const void *from, size_t size)
{
    Current current(hip, index);
    char *next = static_cast<char *>(to);
    const char *source = static_cast<const char *>(from);

    while (size) {
        if (taken == Ring::length) {
            if (up.mark(hip, stream, now))
                return -1;
            now = (now + 1) % Ring::count;
            taken = 0;
        }

        if (up.finish(hip, now))
            return -1;

        char *room = up.piece(now) + taken;
        size_t part = std::min(size, Ring::length - taken);
        taken += llvm::alignTo(part, 64);

        memcpy(room, source, part);
        if (hip.check(hip.upload(next, room, part, stream), "copy to the GPU"))
            return -1;

        next += part;
        source += part;
        size -= part;
    }

    return 0;
}

int Rocm::read(void *to, const void *from, size_t size)
{
    Current current(hip, index);
    char *next = static_cast<char *>(to);
    char *source = static_cast<char *>(const_cast<void *>(from));
    size_t parts = llvm::divideCeil(size, Ring::length);
    size_t sent = 0;

    auto length = [&](size_t i) {
        return std::min(size - i * Ring::length, Ring::length);
    };

    for (size_t done = 0; done < parts; done++) {
        /* Keep the GPU busy with all pieces.  */
        for (; sent < std::min(parts, done + Ring::count); sent++) {
            size_t i = sent % Ring::count;
            if (hip.check(hip.download(down.piece(i),
                                       source + sent * Ring::length,
                                       length(sent), stream),
                          "copy from the GPU") ||
                down.mark(hip, stream, i))
                return -1;
        }

        size_t i = done % Ring::count;
        if (down.finish(hip, i))
            return -1;
        memcpy(next + done * Ring::length, down.piece(i), length(done));
    }

    /* This tells whether a launch failed.  */
    return wait();
}

int Rocm::copy(void *to, const void *from, size_t size)
{
    Current current(hip, index);

    if (!size)
        return 0;

    return hip.check(hip.copy(to, const_cast<void *>(from), size, stream),
                     "copy on the GPU");
}

int Rocm::wait()
{
    Current current(hip, index);
    int now;

    if (hip.check(hip.waitstream(stream), "finish a launch"))
        return -1;

    /* The function above does not tell when a kernel has failed, but all others
       do.  */
    return hip.check(hip.getdevice(&now), "finish a launch");
}

std::unique_ptr<Code> Rocm::load(llvm::ArrayRef<char> object,
                                 llvm::ArrayRef<std::string> names)
{
    Current current(hip, index);
    auto code = std::make_unique<RocmCode>(*this);

    if (link(object, chip, code->image) ||
        hip.check(hip.loadmodule(&code->module, code->image.data()),
                  "load a kernel"))
        return nullptr;

    for (const std::string &name : names) {
        HipFunction step;
        if (hip.check(hip.getfunction(&step, code->module, name.c_str()),
                      "find a step of a kernel"))
            return nullptr;
        code->steps.push_back(step);
    }

    return code;
}

int Rocm::run(Code &code, unsigned step, llvm::ArrayRef<void *> pointers,
              llvm::ArrayRef<int64_t> scalars, Extent extent)
{
    if (extent.units < 1)
        return 0;
    if (extent.units > int64_t(UINT32_MAX) + 1 - groupsize)
        return yo_fail("a step has %lld units, which are too many for the GPU",
                       (long long)extent.units);

    /* Kernels take the pointers and then the numbers, with 8 bytes each.  HIP
       copies them.  */
    llvm::SmallVector<uint64_t, 32> args;
    for (void *pointer : pointers)
        args.push_back(reinterpret_cast<uintptr_t>(pointer));
    for (int64_t scalar : scalars)
        args.push_back(uint64_t(scalar));

    /* Pairs of a name and a value: 1 is the buffer with the arguments, 2 is its
       size, and 3 is the end.  */
    size_t size = args.size() * sizeof(uint64_t);
    auto name = [](uintptr_t x) { return reinterpret_cast<void *>(x); };
    void *extra[] = {name(1), args.data(), name(2), &size, name(3)};

    unsigned groups = unsigned(llvm::divideCeil(extent.units, groupsize));
    unsigned items = unsigned(std::min(extent.units, groupsize));
    HipFunction f = static_cast<RocmCode &>(code).steps[step];

    Current current(hip, index);

    return hip.check(hip.launch(f, groups, 1, 1, items, 1, 1, 0, stream,
                                nullptr, extra),
                     "launch a kernel");
}

} // namespace

std::unique_ptr<Device> openrocm(int index)
{
    const Hip *hip = openhip();
    if (!hip)
        return nullptr;

    if (index < 0 || index >= hip->count) {
        yo_fail("there is no GPU number %d; this computer has %d, counted "
                "from 0", index, hip->count);
        return nullptr;
    }

    auto device = std::make_unique<Rocm>(*hip, index);
    if (device->open())
        return nullptr;

    return device;
}

} // namespace yo
