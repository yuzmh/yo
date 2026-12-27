/* The processor as a device.
   SPDX-License-Identifier: MIT  */

#include "dev.h"

#include <cstring>

#include "err.h"
#include "host.h"
#include "pool.h"

#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Host.h"

namespace yo {

namespace {

using llvm::orc::LLJIT;

/* Report ERROR with yo_error.  */
void report(llvm::Error error)
{
    yo_fail("LLVM cannot load a kernel: %s",
            llvm::toString(std::move(error)).c_str());
}

struct CpuCode : Code {
    std::vector<StepCode *> steps;
};

struct Cpu : Device {
    Heap heap;
    std::unique_ptr<LLJIT> loader;
    unsigned loaded = 0;

    Cpu();

    void *allocate(size_t size) final { return heap.allocate(size); }

    void release(void *memory, size_t size) final
    {
        heap.release(memory, size);
    }

    int write(void *to, const void *from, size_t size) final
    {
        return copy(to, from, size);
    }

    int read(void *to, const void *from, size_t size) final
    {
        return copy(to, from, size);
    }

    int copy(void *to, const void *from, size_t size) final
    {
        memcpy(to, from, size);
        return 0;
    }

    int wait() final { return 0; }

    std::unique_ptr<Code> load(llvm::ArrayRef<char> object,
                               llvm::ArrayRef<std::string> names) final;

    int run(Code &code, unsigned step, llvm::ArrayRef<void *> pointers,
            llvm::ArrayRef<int64_t> scalars, Extent extent) final
    {
        /* Waking the other threads takes longer than such a step.  */
        constexpr int64_t small = 10000;
        StepCode *f = static_cast<CpuCode &>(code).steps[step];

        if (extent.work < small)
            f(pointers.data(), scalars.data(), 0, extent.units);
        else
            share(f, pointers.data(), scalars.data(), extent.units);

        return 0;
    }
};

/* Load the functions of the C library for vectors, so that kernels find them.
   Return whether there are all that LLVM may call.  */
bool loadvectormath()
{
#ifdef __GLIBC__
    using llvm::sys::DynamicLibrary;

    DynamicLibrary::getPermanentLibrary("libm.so.6");
    auto library = DynamicLibrary::getPermanentLibrary("libmvec.so.1");

    /* These belong to the last ones that were added.  */
#ifdef __aarch64__
    const char *name = "_ZGVnN4vv_powf";
#else
    const char *name = "_ZGVbN4v_tanf";
#endif

    return library.isValid() && library.getAddressOfSymbol(name);
#else
    return false;
#endif
}

Cpu::Cpu()
{
    llvm::StringMap<bool> all = llvm::sys::getHostCPUFeatures();
    std::vector<std::string> list;

    for (auto &entry : all)
        list.push_back((entry.second ? "+" : "-") + entry.first().str());
    llvm::sort(list);

    target.isgpu = false;
    target.triple = llvm::sys::getProcessTriple();
    target.cpu = llvm::sys::getHostCPUName().str();
    target.features = llvm::join(list, ",");

    bool wide = all.lookup("avx512f");
    target.vectorbits = wide ? 512 : all.lookup("avx2") ? 256 : 128;
    target.registers = wide || !llvm::Triple(target.triple).isX86() ? 32 : 16;
    target.vectormath = loadvectormath();

    size_t cache1 = cachesize(1), cache2 = cachesize(2);
    target.cache1 = cache1 ? cache1 : 32 << 10;
    target.cache2 = cache2 ? cache2 : 512 << 10;
    target.cores = unsigned(countcores());
}

std::unique_ptr<Code> Cpu::load(llvm::ArrayRef<char> object,
                                llvm::ArrayRef<std::string> names)
{
    if (!loader) {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        auto made = llvm::orc::LLJITBuilder().create();
        if (!made)
            return report(made.takeError()), nullptr;
        loader = std::move(*made);
    }

    auto library = loader->createJITDylib("kernel" + std::to_string(loaded++));
    if (!library)
        return report(library.takeError()), nullptr;

    /* Kernels may call the C library.  */
    auto process =
        llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
            loader->getDataLayout().getGlobalPrefix());
    if (!process)
        return report(process.takeError()), nullptr;
    library->addGenerator(std::move(*process));

    auto bytes = llvm::MemoryBuffer::getMemBufferCopy(
        llvm::StringRef(object.data(), object.size()));
    if (auto error = loader->addObjectFile(*library, std::move(bytes)))
        return report(std::move(error)), nullptr;

    auto code = std::make_unique<CpuCode>();
    for (const std::string &name : names) {
        auto found = loader->lookup(*library, name);
        if (!found)
            return report(found.takeError()), nullptr;
        code->steps.push_back(found->toPtr<StepCode *>());
    }

    return code;
}

} // namespace

std::unique_ptr<Device> opencpu()
{
    return std::make_unique<Cpu>();
}

} // namespace yo
